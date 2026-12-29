# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

"""Vectorised belief propagation step for deep predictive coding networks."""

from __future__ import annotations

import dataclasses
from typing import Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from pyhgf.coupling import Coupling
from pyhgf.typing.vectorised import (
    VOLATILITY_STATE_FIELDS as _VOL_STATE_FIELDS,
)
from pyhgf.typing.vectorised import (
    Layer,
    LayerStack,
    VectorisedNetwork,
)
from pyhgf.updates.vectorised.binary import (
    vectorised_binary_prediction,
    vectorised_binary_prediction_error,
)
from pyhgf.updates.vectorised.categorical import (
    vectorised_categorical_prediction,
    vectorised_categorical_prediction_error,
)
from pyhgf.updates.vectorised.continuous import (
    ValueChild,
    VolatilityChild,
    vectorised_continuous_noise_prediction_error,
    vectorised_continuous_posterior_update,
    vectorised_continuous_prediction,
    vectorised_continuous_prediction_error,
)
from pyhgf.updates.vectorised.elements import (
    _child_view,
    _integrates_other_parents,
    _map_stack_slices,
    _stack_slice,
    _sweeps_reach_top,
    _volatile_coupling_moments,
    _weights_variance,
)

# The weight-learning steps the sweeps below dispatch to.
from pyhgf.updates.vectorised.learning.backprop import (
    BACKPROP_KIND,
    vectorised_backprop_gradient,
)
from pyhgf.updates.vectorised.learning.covariance import (
    covariance_variational_vectors,
    covariance_weight_vectors,
)
from pyhgf.updates.vectorised.learning.factors import (
    _contract_factors,
    _gradient_matrix,
    _weight_quantities,
)
from pyhgf.updates.vectorised.learning.kalman import (
    KalmanSettings,
    kalman_increment_vectors,
    vectorised_kalman_update,
)
from pyhgf.updates.vectorised.learning.kronecker import (
    KroneckerSettings,
    kronecker_increment_vectors,
    vectorised_kronecker_update,
)
from pyhgf.updates.vectorised.learning.optimiser import _apply_weight_updates
from pyhgf.updates.vectorised.learning.synaptic_uncertainty import (
    SynapticUncertaintySettings,
    _apply_synaptic_uncertainty_updates,
    synaptic_uncertainty_precision_gradients,
    synaptic_uncertainty_vectors,
)
from pyhgf.updates.vectorised.learning.variational import (
    VARIATIONAL_KIND,
    factorised_posterior_precisions,
    variational_gradient_vectors,
    vectorised_variational_gradient,
)
from pyhgf.updates.vectorised.volatile import (
    vectorised_layer_posterior_update,
    vectorised_layer_prediction,
    vectorised_layer_prediction_error,
    vectorised_posterior_update_precision_value_level,
    vectorised_root_prediction,
)
from pyhgf.updates.vectorised.volatile.covariance import (
    covariance_posterior_update,
    message_from_child,
    message_to_parent,
)
from pyhgf.updates.vectorised.volatile.posterior import _value_messages

#: The settings of a weight belief that takes the weight step in place of an optimiser:
#: the weight-belief rule of ``"synaptic_uncertainty"`` or the Kronecker-factored
#: weight belief of ``"kronecker"``.
BeliefSettings = Union[SynapticUncertaintySettings, KroneckerSettings, KalmanSettings]

# ---------------------------------------------------------------------------
# Top-down prediction
# ---------------------------------------------------------------------------


def _predict_layer_from_parent(
    child: Layer,
    parent_state,
    parent_weights,
    parent_coupling_fn,
    parent_has_constant: bool,
    *,
    time_step: float,
    precision_clipping_value: float,
    predict_precision: bool = True,
    feedforward_uncertainty: bool = False,
    coupling_moments: str = "taylor",
    layer_covariance: bool = False,
    parent_weights_variance=None,
):
    """Predict a single ``Layer`` child from a parent view.

    ``parent_weights_variance`` holds the variances of ``parent_weights`` under a weight
    belief, which a volatile child adds to its predicted variance. A binary or a
    categorical child is predicted from the means of the weights alone.
    """
    if child.kind == "binary":
        new_state = vectorised_binary_prediction(
            child_state=child.state,
            parent_state=parent_state,
            weights=parent_weights,
            coupling_fn=parent_coupling_fn,
            parent_has_constant=parent_has_constant,
            precision_clipping_value=precision_clipping_value,
            coupling_moments=coupling_moments,
        )
    elif child.kind == "categorical":
        new_state = vectorised_categorical_prediction(
            child_state=child.state,
            parent_state=parent_state,
            weights=parent_weights,
            coupling_fn=parent_coupling_fn,
            parent_has_constant=parent_has_constant,
            coupling_moments=coupling_moments,
        )
    else:
        new_state = vectorised_layer_prediction(
            child_state=child.state,
            parent_state=parent_state,
            weights=parent_weights,
            params=child.params,
            time_step=time_step,
            coupling_fn=parent_coupling_fn,
            parent_has_constant=parent_has_constant,
            has_volatility_parent=child.has_volatility_parent,
            is_input_layer=child.is_input_layer,
            predict_precision=predict_precision,
            feedforward_uncertainty=feedforward_uncertainty,
            coupling_moments=coupling_moments,
            layer_covariance=layer_covariance,
            weights_variance=parent_weights_variance,
        )
    return dataclasses.replace(child, state=new_state)


def _predict_stack_from_parent(
    stack: LayerStack,
    parent_state,
    parent_weights,
    parent_coupling_fn,
    parent_has_constant: bool,
    *,
    time_step: float,
    predict_precision: bool = True,
    feedforward_uncertainty: bool = False,
    coupling_moments: str = "taylor",
    layer_covariance: bool = False,
    parent_weights_variance=None,
):
    """Top-down sweep over a ``LayerStack``.

    Boundary step: predict the topmost slice from the external parent, using the
    parent's coupling function, weights, and bias — a ``Layer`` parent's own, or,
    for a ``LayerStack`` parent, those of its bottommost slice.

    Scan step: predict slice ``k`` from slice ``k+1`` for ``k = N-2 ... 0`` using
    ``stack.weights_mean[k+1]`` and the stack's own coupling function and bias.
    The scan runs in reverse so the carry threads top-to-bottom through the stack.

    Under a weight belief, every slice adds the variance of the weights that predict
    it to its predicted variance: ``parent_weights_variance`` for the topmost slice,
    and the variances of the stack's own weights for the slices below.
    """
    top_slice_state, top_slice_params, _ = _stack_slice(stack, -1)
    new_top_state = vectorised_layer_prediction(
        child_state=top_slice_state,
        parent_state=parent_state,
        weights=parent_weights,
        params=top_slice_params,
        time_step=time_step,
        coupling_fn=parent_coupling_fn,
        parent_has_constant=parent_has_constant,
        has_volatility_parent=stack.has_volatility_parent,
        is_input_layer=False,
        predict_precision=predict_precision,
        feedforward_uncertainty=feedforward_uncertainty,
        coupling_moments=coupling_moments,
        layer_covariance=layer_covariance,
        weights_variance=parent_weights_variance,
    )

    # xs: per-iteration data for predicting slices N-2 ... 0 from the slice above.
    # At step k, body(parent_state, xs[k]) → predict slice k. The "parent's
    # weights" used to predict slice k come from slice k+1 — i.e. stack.weights_mean[k+1].
    # A single-slice stack yields zero-length xs: the scan runs no steps and the
    # concatenation below just wraps the top state.
    n = stack.n_layers
    xs_child_state = jax.tree_util.tree_map(lambda x: x[: n - 1], stack.state)
    xs_child_params = jax.tree_util.tree_map(lambda x: x[: n - 1], stack.params)
    xs_parent_weights = stack.weights_mean[1:]  # shape (n-1, ...)
    # Variances of those weights under a weight belief; ``None`` is an empty pytree,
    # which the scan passes through unchanged.
    stack_variance = _weights_variance(stack)
    xs_parent_variance = None if stack_variance is None else stack_variance[1:]

    def body(parent_state_carry, k_data):
        child_state, child_params, parent_weights_k, parent_variance_k = k_data
        new_child_state = vectorised_layer_prediction(
            child_state=child_state,
            parent_state=parent_state_carry,
            weights=parent_weights_k,
            params=child_params,
            time_step=time_step,
            coupling_fn=stack.coupling_fn,
            parent_has_constant=stack.add_constant_input,
            has_volatility_parent=stack.has_volatility_parent,
            is_input_layer=False,
            predict_precision=predict_precision,
            feedforward_uncertainty=feedforward_uncertainty,
            coupling_moments=coupling_moments,
            layer_covariance=layer_covariance,
            weights_variance=parent_variance_k,
        )
        return new_child_state, new_child_state

    _, new_states_below = jax.lax.scan(
        body,
        init=new_top_state,
        xs=(xs_child_state, xs_child_params, xs_parent_weights, xs_parent_variance),
        reverse=True,
    )

    # new_states_below has shape (n-1, ...) for slices 0..n-2;
    # new_top_state is for slice n-1. Concatenate along axis 0.
    new_full_state = jax.tree_util.tree_map(
        lambda below, top: jnp.concatenate([below, top[None, ...]], axis=0),
        new_states_below,
        new_top_state,
    )
    return dataclasses.replace(stack, state=new_full_state)


def _topdown_predict(
    parent_elem,
    child_elem,
    *,
    time_step: float,
    precision_clipping_value: float,
    predict_precision: bool = True,
    feedforward_uncertainty: bool = False,
    coupling_moments: str = "taylor",
    layer_covariance: bool = False,
):
    """Predict ``child_elem`` from ``parent_elem``.

    Either element can be a ``Layer`` or a ``LayerStack``.
    """
    # A LayerStack predicts the child below through its bottommost slice.
    # The variances of the weights that predict the child, under a weight belief.
    parent_variance = _weights_variance(parent_elem)
    if isinstance(parent_elem, LayerStack):
        parent_state, _, parent_weights = _stack_slice(parent_elem, 0)
        if parent_variance is not None:
            parent_variance = parent_variance[0]
    else:
        parent_state, parent_weights = parent_elem.state, parent_elem.weights_mean
    parent_coupling_fn = parent_elem.coupling_fn
    parent_has_const = parent_elem.add_constant_input
    if isinstance(child_elem, LayerStack):
        # LayerStacks are continuous/volatile only — the binary clip never applies.
        return _predict_stack_from_parent(
            child_elem,
            parent_state,
            parent_weights,
            parent_coupling_fn,
            parent_has_const,
            time_step=time_step,
            predict_precision=predict_precision,
            feedforward_uncertainty=feedforward_uncertainty,
            coupling_moments=coupling_moments,
            layer_covariance=layer_covariance,
            parent_weights_variance=parent_variance,
        )
    return _predict_layer_from_parent(
        child_elem,
        parent_state,
        parent_weights,
        parent_coupling_fn,
        parent_has_const,
        time_step=time_step,
        precision_clipping_value=precision_clipping_value,
        predict_precision=predict_precision,
        feedforward_uncertainty=feedforward_uncertainty,
        coupling_moments=coupling_moments,
        layer_covariance=layer_covariance,
        parent_weights_variance=parent_variance,
    )


# ---------------------------------------------------------------------------
# Leaf prediction error (bottom element of the network)
# ---------------------------------------------------------------------------


def _leaf_pe(
    layer: Layer,
    *,
    volatility_updates: str,
    max_posterior_precision: float,
    time_step: float = 1.0,
    feedforward_uncertainty: bool = False,
):
    """Compute the prediction error of the bottom layer (never a stack)."""
    if layer.kind == "binary":
        new_state = vectorised_binary_prediction_error(layer=layer.state)
    elif layer.kind == "categorical":
        new_state = vectorised_categorical_prediction_error(layer=layer.state)
    else:
        new_state = vectorised_layer_prediction_error(
            layer=layer.state,
            params=layer.params,
            volatility_updates=volatility_updates,
            time_step=time_step,
            has_volatility_parent=layer.has_volatility_parent,
            max_posterior_precision=max_posterior_precision,
            feedforward_uncertainty=feedforward_uncertainty,
        )
    return dataclasses.replace(layer, state=new_state)


# ---------------------------------------------------------------------------
# Bottom-up posterior update + prediction error
# ---------------------------------------------------------------------------


def _posterior_pe_layer(
    parent: Layer,
    child_state,
    child_is_input_layer: bool,
    *,
    volatility_updates: str,
    max_posterior_precision: float,
    time_step: float = 1.0,
    mean_field_updates: bool = False,
    coupling_moments: str = "taylor",
    feedforward_uncertainty: bool = False,
    integrate_other_parents: bool = False,
    message: Optional[tuple] = None,
):
    """Single-layer posterior update + prediction error.

    ``feedforward_uncertainty`` is the network's flag, which the layer's own volatility
    update reads. ``integrate_other_parents`` is :func:`_integrates_other_parents` for
    the child.

    ``message`` is what the child sends in a network with ``layer_covariance``, and
    ``None`` in the others, where the layer reads the state of the child. Returns the
    updated layer and the message it sends to the layer above, or ``None``.
    """
    if message is not None:
        new_state, received = covariance_posterior_update(
            layer=parent.state,
            weights=parent.weights_mean,
            coupling_fn=parent.coupling_fn,
            message=message,
            coupling_moments=coupling_moments,
            max_posterior_precision=max_posterior_precision,
        )
    else:
        new_state = vectorised_layer_posterior_update(
            layer=parent.state,
            child=child_state,
            weights=parent.weights_mean,
            coupling_fn=parent.coupling_fn,
            parent_has_constant=parent.add_constant_input,
            max_posterior_precision=max_posterior_precision,
            child_is_input_layer=child_is_input_layer,
            mean_field_updates=mean_field_updates,
            coupling_moments=coupling_moments,
            integrate_other_parents=integrate_other_parents,
        )
    if parent.kind == "binary":
        new_state = vectorised_binary_prediction_error(layer=new_state)
    else:
        new_state = vectorised_layer_prediction_error(
            layer=new_state,
            params=parent.params,
            volatility_updates=volatility_updates,
            time_step=time_step,
            has_volatility_parent=parent.has_volatility_parent,
            max_posterior_precision=max_posterior_precision,
            feedforward_uncertainty=feedforward_uncertainty,
        )
    if message is not None:
        new_state, message = message_to_parent(
            new_state, received, max_posterior_precision
        )
    return dataclasses.replace(parent, state=new_state), message


def _top_precision_only(
    parent: Layer,
    child_state,
    child_is_input_layer: bool,
    *,
    max_posterior_precision: float,
    mean_field_updates: bool = False,
    coupling_moments: str = "taylor",
    integrate_other_parents: bool = False,
):
    r"""Update the top layer's precision from the layer below, leaving its mean clamped.

    The top layer holds the predictors, and its mean is read back by the weight update
    (:func:`~pyhgf.updates.vectorised.learning.factors.learning_weights_vectorised`
    forms the parent-side factor from ``coupling_fn(parent.mean)``). Those weights must
    be learned against the predictors that were actually supplied, so the mean stays
    pinned to ``x`` and only its precision moves.

    Two things follow from the clamp, and both are deliberate:

    * The value prediction error is identically zero. A layer whose mean never leaves
      its prediction has no residual, so the field is written as zero rather than left
      holding a stale value.
    * The volatility level is *not* updated. Its prediction error would reduce to
      :math:`\hat{\pi} / \pi - 1`, which the clamp makes non-positive at every step,
      so the layer would conclude "no volatility" and keep concluding it. That drives
      :math:`\Omega \to 0`, and without diffusion :math:`\hat{\pi} \to \pi`, so
      each step's evidence would add to the last and the precision would grow without
      bound. Leaving the volatility level at its tonic value instead keeps
      :math:`\Omega` constant, and the precision settles at
      :math:`1/\Omega + \text{evidence}` — still tracking how well the layer below
      accounts for the predictors, but bounded.
    """
    # Only called for a top element that has a layer below it, so it carries an
    # incoming matrix.
    assert parent.weights_mean is not None
    weights = parent.weights_mean
    if parent.add_constant_input:
        weights = weights[:, :-1]

    precision = jnp.clip(
        vectorised_posterior_update_precision_value_level(
            layer=parent.state,
            child=child_state,
            weights=weights,
            coupling_fn=parent.coupling_fn,
            child_is_input_layer=child_is_input_layer,
            mean_field_updates=mean_field_updates,
            coupling_moments=coupling_moments,
            integrate_other_parents=integrate_other_parents,
        ),
        parent.state.expected_precision,
        max_posterior_precision,
    )
    new_state = dataclasses.replace(
        parent.state,
        precision=precision,
        value_prediction_error=jnp.zeros_like(precision),
    )
    return dataclasses.replace(parent, state=new_state)


def _match_child_vol_structure(child_state, has_volatility_parent):
    """Align a child state's volatility fields to a consumer's volatility structure.

    A layer without a volatility parent stores its six volatility fields as
    ``None`` rather than arrays. Where such a child meets a ``LayerStack`` with a
    different volatility structure — a ``scan`` carry seeded by the child, or a
    concatenation of the child onto the stack — the two pytrees must match.

    Reconciling them here is value-neutral: cross-layer coupling is value-only,
    so a parent update never reads its child's volatility level (that level is
    internal to each layer). Materialising zero volatility fields when the
    consumer has them, or dropping to ``None`` when it does not, only fixes the
    structure; no volatility quantity of the child is ever consumed.
    """
    if has_volatility_parent:
        n = child_state.mean.shape[-1]
        repl = {
            f: (
                jnp.zeros(n)
                if getattr(child_state, f) is None
                else getattr(child_state, f)
            )
            for f in _VOL_STATE_FIELDS
        }
    else:
        repl = {f: None for f in _VOL_STATE_FIELDS}
    return dataclasses.replace(child_state, **repl)


def _posterior_pe_stack(
    stack: LayerStack,
    child_state_init,
    child_is_input_layer: bool,
    *,
    volatility_updates: str,
    max_posterior_precision: float,
    time_step: float = 1.0,
    mean_field_updates: bool = False,
    coupling_moments: str = "taylor",
    feedforward_uncertainty: bool = False,
    predict_precision: bool = True,
    integrate_other_parents: bool = False,
    message: Optional[tuple] = None,
):
    r"""Bottom-up sweep over a ``LayerStack``.

    Posterior update and prediction error for every slice, from slice 0 (bottommost)
    to slice N-1 (topmost). The carry is the child state below the current slice,
    already carrying its prediction error.

    Slice 0 is the boundary and runs outside the scan: its child is the external
    element below the stack, which may be the clamped observation leaf (volatile,
    binary, or categorical), so it receives the real *child_is_input_layer* flag.
    A leaf never moves its posterior precision, so its evidence
    :math:`\pi_y = \pi_a - \hat{\pi}_a` is identically zero and the interior
    (harmonic) form of the posterior-step relaxation would silently zero out the whole
    message; the flag switches to the canonical factor instead. This mirrors
    :func:`_predict_stack_from_parent`, which peels the *topmost* slice to meet
    the external parent. Every scanned slice has a stack slice as its child,
    interior by construction, so the scan runs with ``child_is_input_layer=False``.

    ``feedforward_uncertainty`` is the network's flag, which the volatility updates of
    the stack's slices read. ``integrate_other_parents`` is
    :func:`_integrates_other_parents` for the external child of slice 0; the scanned
    slices have a stack slice as their child, and use the stack's kind with
    ``feedforward_uncertainty`` and ``predict_precision``.

    ``message`` is the message of the external child in a network with
    ``layer_covariance`` (see :func:`_posterior_pe_layer`). It joins the carry of the
    scan, and the message of the topmost slice is returned with the stack. Every slice
    receives as many rows as slice 0, since a stack is as wide as the layer below it.
    """
    # The scan carry becomes a stack slice each step, so seed it with the
    # child's state coerced to the stack's volatility structure.
    child_state_init = _match_child_vol_structure(
        child_state_init, stack.has_volatility_parent
    )

    def slice_posterior_pe(
        slice_state,
        slice_params,
        slice_weights,
        child_state,
        message,
        is_leaf_child,
        integrate_slice_parents,
    ):
        if message is not None:
            new_state, received = covariance_posterior_update(
                layer=slice_state,
                weights=slice_weights,
                coupling_fn=stack.coupling_fn,
                message=message,
                coupling_moments=coupling_moments,
                max_posterior_precision=max_posterior_precision,
            )
        else:
            new_state = vectorised_layer_posterior_update(
                layer=slice_state,
                child=child_state,
                weights=slice_weights,
                coupling_fn=stack.coupling_fn,
                parent_has_constant=stack.add_constant_input,
                max_posterior_precision=max_posterior_precision,
                child_is_input_layer=is_leaf_child,
                mean_field_updates=mean_field_updates,
                coupling_moments=coupling_moments,
                integrate_other_parents=integrate_slice_parents,
            )
        new_state = vectorised_layer_prediction_error(
            layer=new_state,
            params=slice_params,
            volatility_updates=volatility_updates,
            time_step=time_step,
            has_volatility_parent=stack.has_volatility_parent,
            max_posterior_precision=max_posterior_precision,
            feedforward_uncertainty=feedforward_uncertainty,
        )
        if message is not None:
            new_state, message = message_to_parent(
                new_state, received, max_posterior_precision
            )
        return new_state, message

    # Boundary: slice 0 from the external child.
    slice0_state, slice0_params, slice0_weights = _stack_slice(stack, 0)
    new_slice0, message = slice_posterior_pe(
        slice0_state,
        slice0_params,
        slice0_weights,
        child_state_init,
        message,
        child_is_input_layer,
        integrate_other_parents,
    )
    integrate_stack_parents = _integrates_other_parents(
        stack.kind, feedforward_uncertainty, predict_precision
    )

    def body(carry, slice_data):
        child_carry_state, child_message = carry
        slice_state, slice_params, slice_weights = slice_data
        new_state, new_message = slice_posterior_pe(
            slice_state,
            slice_params,
            slice_weights,
            child_carry_state,
            child_message,
            False,
            integrate_stack_parents,
        )
        return (new_state, new_message), new_state

    # Slices 1 .. N-1, each from the freshly updated slice below. A single-slice
    # stack yields zero-length xs: the scan runs no steps and the concatenation
    # below just wraps slice 0.
    (_, message), new_states_above = jax.lax.scan(
        body,
        init=(new_slice0, message),
        xs=(
            jax.tree_util.tree_map(lambda x: x[1:], stack.state),
            jax.tree_util.tree_map(lambda x: x[1:], stack.params),
            stack.weights_mean[1:],
        ),
    )
    new_full_state = jax.tree_util.tree_map(
        lambda first, above: jnp.concatenate([first[None, ...], above], axis=0),
        new_slice0,
        new_states_above,
    )
    return dataclasses.replace(stack, state=new_full_state), message


def _bottomup_posterior_pe(
    parent_elem,
    child_elem,
    *,
    volatility_updates: str,
    max_posterior_precision: float,
    time_step: float = 1.0,
    mean_field_updates: bool = False,
    coupling_moments: str = "taylor",
    feedforward_uncertainty: bool = False,
    predict_precision: bool = True,
    message: Optional[tuple] = None,
):
    """Posterior update + prediction error for ``parent_elem`` from ``child_elem``.

    Returns the updated element and the message it sends to the element above, which is
    ``None`` without ``layer_covariance`` (see :func:`_posterior_pe_layer`).
    """
    child_state, child_kind, child_is_input_layer = _child_view(child_elem)
    integrate_other_parents = _integrates_other_parents(
        child_kind, feedforward_uncertainty, predict_precision
    )
    if isinstance(parent_elem, LayerStack):
        return _posterior_pe_stack(
            parent_elem,
            child_state,
            child_is_input_layer,
            volatility_updates=volatility_updates,
            max_posterior_precision=max_posterior_precision,
            time_step=time_step,
            mean_field_updates=mean_field_updates,
            coupling_moments=coupling_moments,
            feedforward_uncertainty=feedforward_uncertainty,
            predict_precision=predict_precision,
            integrate_other_parents=integrate_other_parents,
            message=message,
        )
    return _posterior_pe_layer(
        parent_elem,
        child_state,
        child_is_input_layer,
        volatility_updates=volatility_updates,
        max_posterior_precision=max_posterior_precision,
        time_step=time_step,
        mean_field_updates=mean_field_updates,
        coupling_moments=coupling_moments,
        feedforward_uncertainty=feedforward_uncertainty,
        integrate_other_parents=integrate_other_parents,
        message=message,
    )


# ---------------------------------------------------------------------------
# Element-level state writeback (for clamping x/y at the boundaries)
# ---------------------------------------------------------------------------


def _set_top_predictors(elem, x):
    """Clamp ``expected_mean`` and ``mean`` of the top element to the predictors ``x``.

    The top element must be a ``Layer``.
    """
    if isinstance(elem, LayerStack):
        raise NotImplementedError("Top of network must be a Layer, not a LayerStack.")
    new_state = dataclasses.replace(elem.state, expected_mean=x, mean=x)
    return dataclasses.replace(elem, state=new_state)


def _predict_top_precisions(
    elem,
    *,
    time_step: float,
    predict_precision: bool = True,
):
    """Predict the top element's precisions, which no parent above it can supply.

    The element's ``expected_mean`` stays clamped to the predictors; what this adds is
    the predicted precision of both levels, so the precision the bottom-up sweep wrote
    into ``precision`` on the previous step is carried forward (damped by the volatility
    level) instead of being ignored.

    ``predict_precision`` is threaded through: the network-level switch has to reach the
    top element as well, or it would keep diffusing while every layer below it froze.
    """
    new_state = vectorised_root_prediction(
        layer_state=elem.state,
        params=elem.params,
        time_step=time_step,
        has_volatility_parent=elem.has_volatility_parent,
        predict_precision=predict_precision,
    )
    return dataclasses.replace(elem, state=new_state)


def _set_bottom_observations(elem, y):
    """Clamp ``mean`` of the bottom element to the observations ``y``.

    The bottom element must be a ``Layer``.
    """
    if isinstance(elem, LayerStack):
        raise NotImplementedError(
            "Bottom of network must be a Layer, not a LayerStack."
        )
    new_state = dataclasses.replace(elem.state, mean=y)
    return dataclasses.replace(elem, state=new_state)


# ---------------------------------------------------------------------------
# Top-level propagation step
# ---------------------------------------------------------------------------


def propagation_step(
    network: VectorisedNetwork,
    opt_state: optax.OptState,
    inputs: tuple,
    *,
    optimiser: Optional[optax.GradientTransformation],
    time_step: float = 1.0,
    learning_kind: str = "precision_weighted",
    weight_update: bool = True,
    belief_settings: Optional[BeliefSettings] = None,
) -> tuple[tuple[VectorisedNetwork, optax.OptState], jnp.ndarray]:
    """Single propagation step through the network.

    Belief-propagation sweep — top-down prediction, leaf prediction error, then the
    interleaved posterior update + prediction error bottom-up — followed by an
    optional weight-learning phase. Each step dispatches per element:

    * ``Layer``: standard per-layer kernel call (unrolled).
    * ``LayerStack``: ``jax.lax.scan`` over the stack's slices.

    Top and bottom elements must be ``Layer``s. A ``LayerStack``'s child below (and
    parent above) can themselves be ``Layer`` or ``LayerStack``; the stack-stack case
    requires the boundary widths to match.

    Parameters
    ----------
    network :
        The current vectorised network state.
    opt_state :
        The current optax optimiser state.
    inputs :
        A tuple ``(x, y)`` with the predictors set on the top element and the
        observations clamped on the bottom element.
    optimiser :
        The optax optimiser used for the weight-learning phase.
    time_step :
        The time elapsed since the previous step.
    learning_kind :
        The weight-gradient mode passed to
        :py:func:`pyhgf.updates.vectorised.learning.factors.learning_weights_vectorised`.
    weight_update :
        Whether to apply the weight-learning phase after belief propagation.
    belief_settings :
        When given, the weight belief these settings describe runs in place of
        ``optimiser`` (see :func:`_learn_sweep`).

    Returns
    -------
    carry :
        A tuple ``((network, opt_state), output_pred)`` where ``network`` and
        ``opt_state`` are updated and ``output_pred`` is the bottom element's
        ``expected_mean`` — the prediction of the observations for this step.
    """
    x, y = inputs

    # Belief propagation: top-down prediction (clamping x on top) then the
    # bottom-up prediction-error + posterior sweep (clamping y at the bottom).
    swept = _update_sweep(
        _prediction_sweep(network, x, time_step=time_step), y, time_step=time_step
    )

    # Optional weight-learning phase.
    if weight_update:
        precision_gradients = None
        if (
            isinstance(belief_settings, SynapticUncertaintySettings)
            and belief_settings.precision_gradient
        ):
            # The predicted precision of the observations as a function of the
            # weights: the prediction sweep of this sample, from the network that the
            # step started from.
            precision_gradients = synaptic_uncertainty_precision_gradients(
                swept,
                lambda weights: _prediction_sweep(
                    dataclasses.replace(
                        network,
                        layers=(network.layers[0],)
                        + tuple(
                            dataclasses.replace(elem, weights_mean=matrix)
                            for elem, matrix in zip(network.layers[1:], weights)
                        ),
                    ),
                    x,
                    time_step=time_step,
                ),
            )
        new_network, new_opt_state = _learn_sweep(
            swept,
            opt_state,
            optimiser,
            learning_kind,
            belief_settings,
            precision_gradients,
        )
    else:
        new_network, new_opt_state = swept, opt_state

    output_pred = new_network.layers[0].state.expected_mean
    return (new_network, new_opt_state), output_pred


# ---------------------------------------------------------------------------
# Scan driver + prediction-only sweep
# ---------------------------------------------------------------------------


@eqx.filter_jit
def run_scan(
    init_carry: tuple,
    inputs: tuple,
    optimiser: Optional[optax.GradientTransformation],
    learning_kind: str,
    weight_update: bool,
    record: tuple,
    time_step: float = 1.0,
    update_precisions: bool = True,
    belief_settings: Optional[BeliefSettings] = None,
) -> tuple:
    r"""Run ``jax.lax.scan`` over the belief-propagation step.

    Decorated with ``eqx.filter_jit``: arrays in ``init_carry`` / ``inputs``
    are dynamic; ``optimiser`` / ``learning_kind`` / ``weight_update`` /
    ``record`` / ``time_step`` are static and form the JIT cache key.

    Parameters
    ----------
    init_carry :
        The initial scan carry, a tuple ``(network, opt_state)``.
    inputs :
        The per-step inputs scanned over, a tuple of predictor/observation arrays
        with a leading time axis.
    optimiser :
        The optax optimiser used for the weight-learning phase.
    learning_kind :
        The weight-gradient mode passed to
        :py:func:`pyhgf.updates.vectorised.learning.factors.learning_weights_vectorised`.
    weight_update :
        Whether to apply the weight-learning phase at every step.
    record :
        Tuple of ``LayerState`` field names to record at every time step (e.g.
        ``("expected_mean", "precision")``). An empty tuple disables recording and the
        scan output is the per-step ``output_pred`` alone. With a non-empty tuple, the
        per-step output is ``(traj_step, output_pred)`` where ``traj_step`` is
        ``dict[field_name, tuple[Array, ...]]`` (one per-element array per field, with
        ``LayerStack`` elements contributing arrays of shape ``(N, n_nodes)``). After
        ``scan`` stacks across time, each leaf carries a leading ``(T,)`` axis.
    time_step :
        Uniform inference time step :math:`\\Delta t` passed to every
        ``propagation_step`` call. Defaults to ``1.0``.
    belief_settings :
        The settings of a weight belief that runs in place of ``optimiser`` (see
        :func:`_learn_sweep`), or ``None``.

    Returns
    -------
    ``((final_network, final_opt_state), step_output)`` where ``step_output`` is either
    the stacked predictions alone (``record == ()``) or a
    ``(stacked_traj, stacked_predictions)`` tuple.
    """
    template = init_carry[0]

    def _scan_body(carry, xs):
        network, opt_state = carry
        (new_network, new_opt_state), pred = propagation_step(
            network,
            opt_state,
            xs,
            optimiser=optimiser,
            time_step=time_step,
            learning_kind=learning_kind,
            weight_update=weight_update,
            belief_settings=belief_settings,
        )
        if not update_precisions:
            # Static-cascade mode: precisions are parameters, not filter state. Note
            # that recorded carried fields then show the template values, since the
            # restore runs before recording.
            new_network = _restore_precisions(new_network, template)
        if record:
            traj_step = {
                field: tuple(getattr(elem.state, field) for elem in new_network.layers)
                for field in record
            }
        if update_precisions:
            # Recorded above as the posterior; carried into the next sample here.
            new_network = carry_precisions(new_network)
        if record:
            return (new_network, new_opt_state), (traj_step, pred)
        return (new_network, new_opt_state), pred

    return jax.lax.scan(_scan_body, init_carry, inputs)


def _prediction_sweep(
    network: VectorisedNetwork, x: jnp.ndarray, *, time_step: float = 1.0
) -> VectorisedNetwork:
    """Top-down prediction sweep, returning the updated network.

    Clamps the predictors on the top element and predicts every element from the one
    above. No prediction errors, posterior updates, or weight learning are performed.

    With ``network.update_input_layer``, the top element also gets its own precision
    prediction (:func:`_predict_top_precisions`) — the only part of it a parent could
    have supplied, had there been one.

    With ``network.layer_covariance``, every element is predicted from the covariance of
    the element above rather than from one variance per node, and the hidden layers store
    the square root of their predicted covariance for the update sweep (see
    :func:`pyhgf.updates.vectorised.volatile.vectorised_layer_prediction`).
    """
    if network.layer_covariance:
        if any(element.kind != "volatile" for element in network.layers):
            raise NotImplementedError(
                "layer_covariance requires every layer to be volatile (Gaussian)."
            )
        if not (network.predict_precision and network.feedforward_uncertainty):
            raise NotImplementedError(
                "layer_covariance requires predict_precision=True and "
                "feedforward_uncertainty=True."
            )

    elements = list(network.layers)
    n_elements = len(elements)

    elements[-1] = _set_top_predictors(elements[-1], x)
    if _sweeps_reach_top(network):
        elements[-1] = _predict_top_precisions(
            elements[-1],
            time_step=time_step,
            predict_precision=network.predict_precision,
        )

    for i in range(n_elements - 1, 0, -1):
        elements[i - 1] = _topdown_predict(
            elements[i],
            elements[i - 1],
            time_step=time_step,
            precision_clipping_value=network.precision_clipping_value,
            predict_precision=network.predict_precision,
            feedforward_uncertainty=network.feedforward_uncertainty,
            coupling_moments=_volatile_coupling_moments(network),
            layer_covariance=network.layer_covariance,
        )

    return dataclasses.replace(network, layers=tuple(elements))


def _update_sweep(
    network: VectorisedNetwork, y: jnp.ndarray, *, time_step: float = 1.0
) -> VectorisedNetwork:
    """Bottom-up prediction-error + posterior-update sweep, returning the network.

    Clamps the observations on the bottom element, computes the leaf prediction error,
    then performs the interleaved posterior update + prediction error for every interior
    element, in bottom-up order. Belief states are updated; inter-layer weights are not.
    The inference time step scales the volatility-level posterior updates with the same
    time step the prediction sweep uses.

    With ``network.update_input_layer``, the sweep also reaches the top element, but
    on different terms from the interior: its mean stays clamped to the predictors and
    only its precision moves (see :func:`_top_precision_only`). The top element holds
    observed inputs that the weight update reads back, so its value is not the
    network's to revise, only its precision is.

    With ``network.layer_covariance``, each posterior update reads the message of the
    layer below rather than its state, and combines it with the predicted covariance that
    the prediction sweep stored (see
    :mod:`pyhgf.updates.vectorised.volatile.covariance`). The message holds the square
    roots of an evidence matrix and of an information vector. The prediction error of the
    observed layer gives the first one, and the prediction error step of every hidden
    layer gives the next one. The top element keeps its prior, and stores the information
    vector it received (``routed_error``) for :func:`input_prediction_error`.
    """
    elements = list(network.layers)
    n_elements = len(elements)

    # Clamp observations and compute the leaf prediction error.
    elements[0] = _set_bottom_observations(elements[0], y)
    elements[0] = _leaf_pe(
        elements[0],
        volatility_updates=network.volatility_updates,
        max_posterior_precision=network.max_posterior_precision,
        time_step=time_step,
        feedforward_uncertainty=network.feedforward_uncertainty,
    )
    message = None
    if network.layer_covariance:
        # The observed layer is known: the evidence about its prediction is the
        # precision of the observation noise.
        observed = elements[0].state
        scale = jnp.sqrt(observed.conditional_expected_precision)
        message = (jnp.diag(scale), scale * observed.value_prediction_error)

    # Interleaved bottom-up posterior update + prediction error on every
    # interior element.
    for i in range(1, n_elements - 1):
        elements[i], message = _bottomup_posterior_pe(
            elements[i],
            elements[i - 1],
            volatility_updates=network.volatility_updates,
            max_posterior_precision=network.max_posterior_precision,
            time_step=time_step,
            mean_field_updates=network.mean_field_updates,
            coupling_moments=_volatile_coupling_moments(network),
            feedforward_uncertainty=network.feedforward_uncertainty,
            predict_precision=network.predict_precision,
            message=message,
        )

    if message is not None and n_elements > 1:
        # The prediction error that reaches the predictors.
        top = elements[-1]
        evidence_root, information_root = message_from_child(
            top.state,
            top.weights_mean,
            top.coupling_fn,
            message,
            _volatile_coupling_moments(network),
        )
        elements[-1] = dataclasses.replace(
            top,
            state=dataclasses.replace(
                top.state, routed_error=evidence_root.T @ information_root
            ),
        )

    # The top element, when asked for: precision only, mean left on the predictors.
    if _sweeps_reach_top(network):
        child_state, child_kind, child_is_input_layer = _child_view(elements[-2])
        elements[-1] = _top_precision_only(
            elements[-1],
            child_state,
            child_is_input_layer,
            max_posterior_precision=network.max_posterior_precision,
            mean_field_updates=network.mean_field_updates,
            coupling_moments=_volatile_coupling_moments(network),
            integrate_other_parents=_integrates_other_parents(
                child_kind, network.feedforward_uncertainty, network.predict_precision
            ),
        )

    return dataclasses.replace(network, layers=tuple(elements))


@eqx.filter_jit
def prediction_sweep(network: VectorisedNetwork, x: jnp.ndarray) -> VectorisedNetwork:
    """JIT-compiled top-down prediction sweep.

    See :func:`_prediction_sweep`.
    """
    return _prediction_sweep(network, x)


@eqx.filter_jit
def update_sweep(
    network: VectorisedNetwork, y: jnp.ndarray, time_step: float = 1.0
) -> VectorisedNetwork:
    """JIT-compiled bottom-up prediction-error + posterior sweep.

    See :func:`_update_sweep`.
    """
    return _update_sweep(network, y, time_step=time_step)


def _input_prediction_error(network: VectorisedNetwork) -> jnp.ndarray:
    r"""Prediction error routed to the network's input (top) layer.

    This is the error message the top layer receives from the layer below it —
    the same gain-weighted prediction error that drives the posterior mean
    shift of every interior layer:

    .. math::

        \varepsilon_x = g'(\hat{\mu}_x) \odot W^\top (g_a \, \delta_a),

    where :math:`\delta_a` is the child layer's value prediction error,
    :math:`g_a` its relaxed gain (the same gain used by
    :func:`pyhgf.updates.vectorised.volatile.posterior.vectorised_posterior_update_mean_value_level`),
    :math:`W` the weight matrix connecting the child into the top layer
    (bias column excluded), and :math:`g'` the derivative of the top layer's
    coupling function at the clamped predictors. When the update integrates the
    other parents of each child (:func:`_integrates_other_parents`), the gain
    depends on the edge and the message to the predictor :math:`m` is
    :math:`g'(\hat{\mu}_m) \sum_a W_{a,m} \, g_{a|m} \, \delta_a`.

    With unit precisions and an identity coupling this reduces to
    :math:`W^\top \delta_a` — the error multiplied back through the weights.
    Because prediction errors follow the ``observed - predicted`` convention,
    the result is the *negative* of the gradient of a squared-error loss with
    respect to the predictors.

    The quantity is the same whether or not the network updates its top layer:
    it is read off the child, not the top. With ``update_input_layer=True`` the
    top layer's own ``value_prediction_error`` is this message divided by the
    top layer's posterior precision — the shift the belief actually made, rather
    than the raw message that drove it.

    With ``network.layer_covariance`` the message is the information vector that the
    covariance update sends to the top layer,

    .. math::

        \varepsilon_x = A_x (I + \Lambda_u R_x)^{-1} W^\top G_a \nu_a, \qquad
        \Lambda_u = W^\top G_a \Lambda_a W, \qquad
        G_a = \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1},

    with :math:`A_x` and :math:`R_x` the slopes and the residual variances of the
    coupling function of the top layer, and :math:`\bar{P}_a`, :math:`\Lambda_a` and
    :math:`\nu_a` those of the child layer (see
    :mod:`pyhgf.updates.vectorised.volatile.covariance`). When the child layer is the
    observed one, :math:`G_a \Lambda_a = \bar{P}_a` and
    :math:`G_a \nu_a = \bar{P}_a (y - \hat{\mu}_a)`. With
    ``coupling_moments="taylor"``, the message does not depend on the precision of the
    top layer. For linear layers it is the gradient of the log density of the
    observations with respect to the predictors.
    The update sweep stores it, so it is formed with the weights that predicted the
    observations, also when a weight update follows the sweep.

    Must be called after the update sweep, so the child layer carries its
    posterior prediction error.

    Parameters
    ----------
    network :
        The network state, after :func:`_update_sweep`.

    Returns
    -------
    jnp.ndarray
        The prediction error at the top layer, shape ``(n_input_features,)``.
    """
    top = network.layers[-1]
    if isinstance(top, LayerStack):
        raise NotImplementedError("Top of network must be a Layer, not a LayerStack.")
    if top.weights_mean is None:
        raise ValueError(
            "The network has a single layer: there is no layer below the "
            "input layer to route an error from."
        )
    if network.layer_covariance:
        return top.state.routed_error
    child_state, child_kind, child_is_input_layer = _child_view(network.layers[-2])

    weights = top.weights_mean
    if top.add_constant_input:
        # The bias column connects the constant node, not a real input.
        weights = weights[:, :-1]

    # Slope of the coupling function, as in the interior posterior mean update: its
    # derivative at the expected mean or, with the exact moments, its mean slope
    # under the top layer's predicted belief.
    _, coupling_prime, _ = Coupling.from_callable(top.coupling_fn).linearise(
        top.state.expected_mean,
        1.0 / top.state.expected_precision,
        _volatile_coupling_moments(network),
    )

    # Relaxed gain of the child layer, identical to the gain used by the
    # interior posterior mean update, so the top layer sees exactly the
    # message any interior layer would see. Under mean-field the interior mean
    # update weights by the canonical predicted precision, so the same factor
    # is used here.
    _, message = _value_messages(
        top.state,
        child_state,
        weights,
        coupling_prime,
        child_is_input_layer,
        network.mean_field_updates,
        _integrates_other_parents(
            child_kind, network.feedforward_uncertainty, network.predict_precision
        ),
    )
    return message * coupling_prime


@eqx.filter_jit
def input_prediction_error(network: VectorisedNetwork) -> jnp.ndarray:
    """JIT-compiled prediction error at the input (top) layer.

    See :func:`_input_prediction_error`.
    """
    return _input_prediction_error(network)


def _learn_sweep(
    network: VectorisedNetwork,
    opt_state: optax.OptState,
    optimiser: Optional[optax.GradientTransformation],
    learning_kind: str = "precision_weighted",
    belief_settings: Optional[BeliefSettings] = None,
    precision_gradients: Optional[tuple] = None,
) -> tuple[VectorisedNetwork, optax.OptState]:
    """Weight-learning phase: the gradients of ``learning_kind``, then one step.

    Runs after :func:`_update_sweep`, as in :func:`propagation_step`, so the per-layer
    states already carry their prediction errors and posteriors. Updates
    ``weights_mean`` on every element that has them, by one optimiser step unless
    ``belief_settings`` names a weight belief. With
    :class:`~pyhgf.updates.vectorised.learning.synaptic_uncertainty.SynapticUncertaintySettings`
    the weight-belief rule runs
    (:func:`~pyhgf.updates.vectorised.learning.synaptic_uncertainty.resolve_synaptic_uncertainty_settings`),
    with the sample as a batch of one: it reads its own vectors from the layers
    (:func:`~pyhgf.updates.vectorised.learning.synaptic_uncertainty.synaptic_uncertainty_vectors`),
    ``learning_kind`` is not used, and both the means and the precisions of the
    weights advance. With :class:`~pyhgf.updates.vectorised.learning.kronecker.KroneckerSettings`
    the Kronecker-factored weight belief runs
    (:func:`~pyhgf.updates.vectorised.learning.kronecker.vectorised_kronecker_update`)
    on the gradient of ``learning_kind``, with the sample as a batch of one. Its
    ``learning_kind`` is the belief's ``gradient`` setting, which can also be
    ``"variational"``
    (:func:`~pyhgf.updates.vectorised.learning.variational.vectorised_variational_gradient`
    at the posterior the update sweep left) or ``"backprop"`` (the gradient of the
    precision-weighted squared error of the forward pass, see
    :mod:`~pyhgf.updates.vectorised.learning.backprop`). With
    :class:`~pyhgf.updates.vectorised.learning.kalman.KalmanSettings` the Kalman
    weight belief runs
    (:func:`~pyhgf.updates.vectorised.learning.kalman.vectorised_kalman_update`),
    with the sample as a batch of one; it reads its own gradient from the layers and
    ``learning_kind`` is not used. Every belief returns the optimiser state
    unchanged, since it carries none.

    ``precision_gradients`` holds, for the weight-belief rule with its
    ``precision_gradient`` setting, the gradient of the surprise of the observations
    through their predicted precision
    (:func:`~pyhgf.updates.vectorised.learning.synaptic_uncertainty.synaptic_uncertainty_precision_gradients`).
    It is taken from the prediction sweep of the sample, which this phase does not
    run: :func:`propagation_step` supplies it, and the rule raises
    ``NotImplementedError`` without it.
    """
    if isinstance(belief_settings, KalmanSettings):
        vectors = jax.tree_util.tree_map(
            lambda a: a[None],
            kalman_increment_vectors(
                network, belief_settings.curvature, belief_settings.beliefs
            ),
        )
        one = jnp.ones((1,))
        return vectorised_kalman_update(
            network, belief_settings, vectors, one, one
        ), opt_state
    if isinstance(belief_settings, SynapticUncertaintySettings):
        if belief_settings.precision_gradient and precision_gradients is None:
            raise NotImplementedError(
                "precision_gradient=True needs the prediction sweep of the sample: "
                "it is available with fit() on one sample per step."
            )
        vectors = jax.tree_util.tree_map(
            lambda a: a[None], synaptic_uncertainty_vectors(network)
        )
        return _apply_synaptic_uncertainty_updates(
            network, vectors, jnp.ones((1,)), belief_settings, precision_gradients
        ), opt_state
    if isinstance(belief_settings, KroneckerSettings):
        elements = network.layers
        # The variational gradient and the increments of the factors read the same
        # vectors, whose computation forms the messages between the layers.
        posterior_vectors = (
            covariance_weight_vectors(network, "posterior")
            if network.layer_covariance
            else None
        )
        if learning_kind == VARIATIONAL_KIND and network.layer_covariance:
            grads: tuple = tuple(
                None
                if f is None
                else jnp.matmul(jnp.swapaxes(f[2], -1, -2), f[3]) - _gradient_matrix(f)
                for f in covariance_variational_vectors(network, posterior_vectors)
            )
        elif learning_kind == VARIATIONAL_KIND:
            precisions = factorised_posterior_precisions(network)
            variational: list = [None]
            for i in range(1, len(elements)):
                parent = elements[i]

                def matrix_gradient(
                    parent_state,
                    weights,
                    child_state,
                    child_kind,
                    child_is_input_layer,
                    precision,
                    parent=parent,
                ):
                    return vectorised_variational_gradient(
                        parent_state=parent_state,
                        child_state=child_state,
                        weights=weights,
                        coupling_fn=parent.coupling_fn,
                        parent_has_constant=parent.add_constant_input,
                        child_is_input_layer=child_is_input_layer,
                        mean_field_updates=network.mean_field_updates,
                        parent_precision=precision,
                        coupling_moments=_volatile_coupling_moments(network),
                        child_kind=child_kind,
                    )

                if isinstance(parent, LayerStack):
                    # One gradient per slice, each read with the child of its slice.
                    variational.append(
                        _map_stack_slices(
                            parent, elements[i - 1], matrix_gradient, precisions[i]
                        )
                    )
                else:
                    variational.append(
                        matrix_gradient(
                            parent.state,
                            parent.weights_mean,
                            *_child_view(elements[i - 1]),
                            precisions[i],
                        )
                    )
            grads = tuple(variational)
        elif learning_kind == BACKPROP_KIND:
            grads = vectorised_backprop_gradient(network)
        else:
            grads = tuple(
                _gradient_matrix(f) for f in _weight_quantities(network, learning_kind)
            )
        vectors = jax.tree_util.tree_map(
            lambda a: a[None], kronecker_increment_vectors(network, posterior_vectors)
        )
        new_network = vectorised_kronecker_update(
            network, grads, belief_settings, vectors, jnp.ones((1,))
        )
        return new_network, opt_state
    grads = tuple(
        _gradient_matrix(f) for f in _weight_quantities(network, learning_kind)
    )
    return _apply_weight_updates(network, grads, opt_state, optimiser)


@eqx.filter_jit
def learn_sweep(
    network: VectorisedNetwork,
    opt_state: optax.OptState,
    optimiser: Optional[optax.GradientTransformation],
    learning_kind: str,
    belief_settings: Optional[BeliefSettings] = None,
) -> tuple[VectorisedNetwork, optax.OptState]:
    """JIT-compiled weight-learning phase.

    See :func:`_learn_sweep`.
    """
    return _learn_sweep(
        network,
        opt_state,
        optimiser,
        learning_kind,
        belief_settings,
    )


# ---------------------------------------------------------------------------
# Pure per-sample step + batch-synchronous learning
# ---------------------------------------------------------------------------

# The state fields that carry information from one sample to the next. Every
# other field is rewritten by the sweeps: expected means and precisions come
# from the prediction sweep, posterior means are rebuilt as expected mean +
# correction. What persists is the value-level posterior precision (each
# prediction reads the previous one) and the volatility level's belief.
_CARRIED_FIELDS: tuple = ("precision", "mean_vol", "precision_vol")


def _precision_increments(before: VectorisedNetwork, after: VectorisedNetwork) -> tuple:
    """Per-element change of the carried precision fields, ``after - before``.

    Returns one ``dict`` per element, keyed by field name. For a ``Layer``
    each entry has shape ``(n_nodes,)``; for a ``LayerStack``,
    ``(n_slices, n_nodes)``.
    """
    # ``mean_vol``/``precision_vol`` are ``None`` on layers without a volatility
    # parent — there is no volatility-level belief to carry, so skip them.
    return tuple(
        {
            field: getattr(elem_after.state, field) - getattr(elem_before.state, field)
            for field in _CARRIED_FIELDS
            if getattr(elem_before.state, field) is not None
        }
        for elem_before, elem_after in zip(before.layers, after.layers)
    )


def apply_precision_increments(
    network: VectorisedNetwork, increments: tuple
) -> VectorisedNetwork:
    """Add precision increments (see :func:`_precision_increments`) to a network.

    Used by :func:`batch_step` to carry the batch-averaged precision change into the
    state used by the next batch.
    """
    new_elements = []
    for elem, inc in zip(network.layers, increments):
        new_state = dataclasses.replace(
            elem.state,
            **{
                field: getattr(elem.state, field) + inc[field]
                for field in _CARRIED_FIELDS
                if field in inc
            },
        )
        new_elements.append(dataclasses.replace(elem, state=new_state))
    return dataclasses.replace(network, layers=tuple(new_elements))


def carry_precisions(network: VectorisedNetwork) -> VectorisedNetwork:
    r"""Replace each volatile layer's posterior precision with the one it carries.

    Applied between samples, after the sweeps and the weight update have read the
    posterior. With ``network.carry_precision``, a volatile layer carries its
    posterior precision conditional on its value parents,

    .. math::

        \pi_a + \bar{\pi}_a - \hat{\pi}_a = \bar{\pi}_a + \pi_{y,a},

    the evidence :math:`\pi_{y,a} = \pi_a - \hat{\pi}_a` it received on top of its
    conditional predicted precision :math:`\bar{\pi}_a`. The variance the value
    parents added to this sample's prediction is left out, since the next prediction
    adds it afresh. Without ``feedforward_uncertainty`` the conditional and the
    marginal predicted precision coincide and the posterior precision is carried
    unchanged. The bottom element is clamped to the observations and receives no
    evidence, so it carries its precision, that of the observation noise, unchanged:
    with ``network.layer_covariance`` its expected precision is that of the predictive
    distribution of the observations, below its conditional one, and the difference is
    not evidence. Without ``carry_precision``, every volatile layer goes back to its
    prior precision ``params.prior_precision``. Other layer kinds are left unchanged.

    With ``network.layer_covariance``, :math:`\pi_a - \hat{\pi}_a` also contains what
    the other units of the layer reveal about the value parents they share, which is
    not evidence on unit :math:`a`. Every hidden layer then carries the
    ``conditional_precision`` the update sweep stored, one over the diagonal of
    :math:`(\bar{P} + \Lambda)^{-1}`, with :math:`\bar{P}` the diagonal matrix of its
    conditional expected precisions and :math:`\Lambda` the evidence matrix it received.
    Under a weight belief, this :math:`\bar{P}` is without the variance of the incoming
    weights (see :func:`~pyhgf.updates.vectorised.volatile.covariance.message_to_parent`).

    With the exact coupling moments (see :func:`_volatile_coupling_moments`) and without
    ``network.layer_covariance``, whose conditional expected precisions leave it out, the
    value parents add a second variance to the prediction of a layer: the variance
    of the residuals of their linearised coupling functions. Under a weight belief,
    with ``predict_precision``, the incoming weights add their own variance (see
    :func:`~pyhgf.updates.vectorised.volatile.prediction.vectorised_layer_prediction`).
    The prediction counts the sum :math:`V^{\mathrm{res}}_a` of the two
    (``residual_variance``) in the conditional predicted variance
    :math:`1/\bar{\pi}_a`. The next prediction adds it afresh too, so a hidden layer
    carries the evidence on top of its predicted precision without this variance,

    .. math::

        \pi_{y,a} + \left( \frac{1}{\bar{\pi}_a} - V^{\mathrm{res}}_a
            \right)^{-1},

    with the variance in parentheses floored at the inverse of
    ``network.max_posterior_precision`` against rounding.
    """
    # Whether the prediction added the variance of the weights of a weight belief.
    weights_vary = network.predict_precision and any(
        elem.weights_precision_delta is not None for elem in network.layers
    )
    if (
        network.carry_precision
        and not network.feedforward_uncertainty
        and not weights_vary
    ):
        return network

    afresh = weights_vary or _volatile_coupling_moments(network) == "exact"
    new_elements = []
    for elem in network.layers:
        observed = isinstance(elem, Layer) and elem.is_input_layer
        if elem.kind != "volatile" or (observed and network.carry_precision):
            new_elements.append(elem)
            continue
        state = elem.state
        if network.carry_precision and state.conditional_precision is not None:
            precision = state.conditional_precision
        elif network.carry_precision:
            conditional = state.conditional_expected_precision
            if afresh and state.residual_variance is not None:
                # Predicted precision of the layer without the variance that the
                # next prediction adds afresh: the residuals of the linearised
                # coupling functions of its value parents and the variance of its
                # incoming weights.
                conditional = 1.0 / jnp.maximum(
                    1.0 / conditional - state.residual_variance,
                    1.0 / network.max_posterior_precision,
                )
            precision = state.precision + jnp.maximum(
                conditional - state.expected_precision, 0.0
            )
        else:
            precision = elem.params.prior_precision
        new_elements.append(
            dataclasses.replace(
                elem, state=dataclasses.replace(state, precision=precision)
            )
        )
    return dataclasses.replace(network, layers=tuple(new_elements))


def _restore_precisions(
    network: VectorisedNetwork, template: VectorisedNetwork
) -> VectorisedNetwork:
    """Reset the carried precision fields to a template's values.

    The inverse of carrying: with this applied after every propagation step, each
    sample's sweeps still compute full per-sample posteriors but the filtered
    precisions never become the next sample's starting point.
    """
    new_elements = []
    for elem, ref in zip(network.layers, template.layers):
        repl = {
            field: getattr(ref.state, field)
            for field in _CARRIED_FIELDS
            if getattr(ref.state, field) is not None
        }
        new_elements.append(
            dataclasses.replace(elem, state=dataclasses.replace(elem.state, **repl))
        )
    return dataclasses.replace(network, layers=tuple(new_elements))


def sample_step(
    network: VectorisedNetwork,
    x: jnp.ndarray,
    y: jnp.ndarray,
    learning_kind: str = "precision_weighted",
    time_step: float = 1.0,
) -> tuple[jnp.ndarray, tuple, tuple]:
    """One full local learning step for one sample, as a pure function.

    Runs the prediction sweep (clamp ``x`` on top, predict downward) and the
    update sweep (clamp ``y`` at the bottom, compute errors and correct
    beliefs upward), then reads out everything a caller needs without
    mutating anything.

    Parameters
    ----------
    network :
        The state template. Not modified; every call starting from the same
        template sees the same weights and the same precisions, which is
        what makes this function safe to ``jax.vmap`` over a batch of
        samples.
    x :
        Predictors clamped on the top layer, shape ``(n_input_features,)``.
    y :
        Observations clamped on the bottom layer, shape
        ``(n_output_features,)``.
    learning_kind :
        Weight-gradient mode, as in
        :func:`pyhgf.updates.vectorised.learning.factors.learning_weights_vectorised`.
    time_step :
        Inference time step for the prediction sweep.

    Returns
    -------
    input_error :
        The prediction error at the input (top) layer (see
        :func:`input_prediction_error`).
    grads :
        Per-element weight gradients (descent form, ``None`` for the bottom
        element). Average these across a batch and apply once.
    increments :
        Per-element change of the carried precision fields (the value-level
        precision each layer carries, see :func:`carry_precisions`, and the
        volatility level), relative to the template. Average these across a batch
        and apply once with :func:`apply_precision_increments`.
    """
    updated = _update_sweep(
        _prediction_sweep(network, x, time_step=time_step), y, time_step=time_step
    )
    return (
        _input_prediction_error(updated),
        tuple(_gradient_matrix(f) for f in _weight_quantities(updated, learning_kind)),
        _precision_increments(network, carry_precisions(updated)),
    )


def _batch_step(
    network: VectorisedNetwork,
    opt_state: Optional[optax.OptState],
    x: jnp.ndarray,
    y: jnp.ndarray,
    optimiser: Optional[optax.GradientTransformation] = None,
    learning_kind: str = "precision_weighted",
    update_precisions: bool = True,
    time_step: float = 1.0,
    predicted: Optional[tuple] = None,
    sample_weight: Optional[jnp.ndarray] = None,
    belief_settings: Optional[BeliefSettings] = None,
    weight_reuse: float = 1.0,
    trust_region_scale=1.0,
) -> tuple[VectorisedNetwork, Optional[optax.OptState], jnp.ndarray]:
    r"""One batch-synchronous learning step over many samples at once.

    Every sample in the batch is processed from the *same* state template
    (same weights, same precisions) through the same sweeps as
    :func:`sample_step`, under ``jax.vmap``, so samples are exchangeable and
    nothing depends on their order. The per-sample results are then averaged
    and applied once, so the batch counts as a single observation:

    * the mean weight gradient drives one optimiser step (skipped when
      ``optimiser`` is ``None``);
    * the mean precision increments are added to the carried fields (skipped
      when ``update_precisions`` is ``False``, e.g. to keep the carried
      precisions pinned when comparing against backpropagation).

    Averaging (rather than summing) makes the result invariant to repeating
    the batch: the same samples twice produce the same step.

    Parameters
    ----------
    network :
        The state template shared by every sample in the batch.
    opt_state :
        The optimiser state, or ``None`` when ``optimiser`` is ``None``.
    x :
        Predictors, shape ``(batch, n_input_features)``.
    y :
        Observations, shape ``(batch, n_output_features)``.
    optimiser :
        Optax optimiser for the weight step. ``None`` freezes the weights.
    learning_kind :
        Weight-gradient mode. ``"variational"`` is the mean over the batch of the
        gradient of
        :func:`~pyhgf.updates.vectorised.learning.variational.vectorised_variational_gradient`,
        formed from the sums over the samples of the two outer products of
        :func:`~pyhgf.updates.vectorised.learning.variational.variational_gradient_vectors`.
        It counts the active samples only, those whose observed layer carries a
        non-zero prediction error: the term that shrinks the weights by the
        variances of the parents does not vanish with the prediction error, and a
        sample without one moves no weight. ``"backprop"`` is not available.
    update_precisions :
        Whether to carry the batch-averaged precision increments into the
        returned network.
    time_step :
        Inference time step, applied once per batch.
    sample_weight :
        Optional per-sample weights, shape ``(batch,)``. The batch mean becomes a
        weighted mean whose denominator is ``sample_weight.sum()`` rather than the
        row count, so rows that carry no information do not dilute the update.

        This exists because "average over the batch" is ambiguous once a caller pads.
        A padded row contributes a zero gradient either way, but with a plain mean it
        still counts in the denominator, so the effective step shrinks by the padding
        fraction. Anything that hands this function a variable-length batch (a token
        sequence, a masked objective, a ragged observation) is affected, and the
        symptom is a *systematic* gradient scale error rather than noise. Pass the mask
        as weights to make the reduction mean-over-contributing-rows instead.

        An all-zero mask contributes zero data gradient and precision increments;
        optimiser state transitions and weight-prior dynamics still run.

        ``None`` (default) keeps the plain mean.
    predicted :
        Optional per-sample predicted states from
        :func:`batched_prediction_states` (one batched ``LayerState`` per
        element). When given, the internal prediction sweep is skipped and
        the update starts from these states, so the forward pass a caller has
        already run is not repeated. ``x`` is ignored in that case.
    belief_settings :
        When given, the weight belief these settings describe runs in place of
        ``optimiser`` and the optimiser state is left untouched. Under the
        weight-belief rule (see
        :func:`pyhgf.updates.vectorised.learning.synaptic_uncertainty.resolve_synaptic_uncertainty_settings`)
        every sample is one observation: the mean and the accumulated precision of
        each element advance together, by the sums over the samples of the gradients
        and the curvatures that
        :func:`~pyhgf.updates.vectorised.learning.synaptic_uncertainty.synaptic_uncertainty_vectors`
        reads, each weighted by ``sample_weight`` where it is given, and
        ``learning_kind`` is not used. Under the
        Kronecker-factored weight belief (see
        :func:`pyhgf.updates.vectorised.learning.kronecker.resolve_kronecker_settings`)
        the two factors mix in, as one increment per batch, the mean over the batch of
        each sample's increments
        (:func:`~pyhgf.updates.vectorised.learning.kronecker.kronecker_increment_vectors`).
        That mean runs over the **active** samples, those whose observed layer carries
        a non-zero prediction error, weighted by ``sample_weight`` where it is given: a
        sample with no error moves no weight, so its activations are no part of the
        curvature the step divides by. A batch with no active sample leaves both
        factors unchanged. Under the Kalman weight belief (see
        :func:`pyhgf.updates.vectorised.learning.kalman.resolve_kalman_settings`)
        every active sample is one observation: it adds its precision to the belief,
        the gradient is the mean of the batch times the number of active samples,
        and ``learning_kind`` is not used.
    weight_reuse :
        How many times each weight matrix is applied per sample, default ``1.0``
        (once, the ordinary case).

        This exists because "average over the batch" is also ambiguous when one
        weight matrix is *reused* several times per sample. A weight shared across
        ``k`` positions of a sample sees ``k`` rows per sample, so the plain mean
        divides by ``k`` more than that weight's true per-sample quantities, which
        sum over its ``k`` uses and average only over samples. Pass ``k`` to recover
        those sums. The caller owns the count, since only it knows how the rows were
        built (see :func:`pyhgf.model.conv.conv_block`, which passes the patch
        count).

        The weight-belief rule of ``synaptic_uncertainty`` does not read it: the
        rule sums the gradients and the curvatures over the rows of the batch, and
        the uses of a shared weight are rows. Summing the gradient over the uses is
        the chain rule; summing the curvature over them treats the ``k`` uses as
        independent observations, which overlapping convolution patches are not.
        Under the Kronecker-factored weight belief, the output increment is
        multiplied by ``k``, as the gradient is.
    trust_region_scale :
        Multiplies the trust region :math:`\kappa` of the Kronecker-factored weight
        belief for this step (see
        :func:`~pyhgf.updates.vectorised.learning.kronecker.kronecker_step_scale`),
        or that of the Kalman weight belief when it has one (see
        :func:`~pyhgf.updates.vectorised.learning.kalman.vectorised_kalman_update`).
        Default ``1.0``; ignored unless ``belief_settings`` are
        :class:`~pyhgf.updates.vectorised.learning.kronecker.KroneckerSettings` or
        :class:`~pyhgf.updates.vectorised.learning.kalman.KalmanSettings`.

    Returns
    -------
    network :
        The template advanced by one batch: new weights and, if requested,
        new precisions. Everything else is untouched (it is rewritten by
        the sweeps on the next call anyway).
    opt_state :
        The advanced optimiser state (``None`` if no optimiser was given).
    input_errors :
        Per-sample prediction errors at the input layer, shape
        ``(batch, n_input_features)``: the messages a caller passes to
        whatever sits behind this network.
    """
    if learning_kind == BACKPROP_KIND:
        raise NotImplementedError(
            f"The {learning_kind!r} gradient is available in online learning (fit) "
            "only: it is not a product of per-sample vectors, which is what the "
            "batch average contracts. With learning_kind='kronecker', set "
            "learning_kwargs={'gradient': 'precision_weighted'} or "
            "{'gradient': 'variational'} for batch learning."
        )
    learns = optimiser is not None or belief_settings is not None
    kalman = isinstance(belief_settings, KalmanSettings)
    synaptic = isinstance(belief_settings, SynapticUncertaintySettings)

    # Each sample contributes only its gradient factors (small vectors); the
    # batch-mean gradient is then one contraction per weight matrix, or two for the
    # variational gradient. This avoids materialising one weight-matrix-sized
    # gradient per sample under vmap: the same arithmetic, a batch factor less
    # memory traffic. Every gradient kind accepted here is a sum of outer products
    # of per-sample vectors. The Kronecker factors are contracted from per-sample
    # vectors in the same way.
    def finish_sample(swept: VectorisedNetwork, yi):
        updated = _update_sweep(swept, yi, time_step=time_step)
        observed = updated.layers[0].state
        active = jnp.any(observed.mean != observed.expected_mean).astype(
            observed.mean.dtype
        )
        # The variational gradient and the increments of the Kronecker factors read
        # the same vectors, whose computation forms the messages between the layers.
        posterior_vectors = (
            covariance_weight_vectors(updated, "posterior")
            if isinstance(belief_settings, KroneckerSettings)
            and updated.layer_covariance
            else None
        )
        factors = None
        if synaptic:
            # The vectors of every weight matrix, which the rule reads in place of
            # a gradient.
            factors = synaptic_uncertainty_vectors(updated)
        elif (
            learns
            and not kalman
            and learning_kind == VARIATIONAL_KIND
            and updated.layer_covariance
        ):
            factors = tuple(
                None if f is None else (active * f[0], f[1], active * f[2], f[3])
                for f in covariance_variational_vectors(updated, posterior_vectors)
            )
        elif learns and not kalman and learning_kind == VARIATIONAL_KIND:
            # The four vectors of every weight matrix, those of the children set to
            # zero for a sample whose observed layer carries no prediction error.
            elements = updated.layers
            precisions = factorised_posterior_precisions(updated)
            vectors: list = [None]
            for i in range(1, len(elements)):
                parent = elements[i]

                def matrix_vectors(
                    parent_state,
                    matrix,
                    child_state,
                    child_kind,
                    child_is_input_layer,
                    precision,
                    parent=parent,
                ):
                    return variational_gradient_vectors(
                        parent_state=parent_state,
                        child_state=child_state,
                        weights=matrix,
                        coupling_fn=parent.coupling_fn,
                        parent_has_constant=parent.add_constant_input,
                        child_is_input_layer=child_is_input_layer,
                        mean_field_updates=updated.mean_field_updates,
                        parent_precision=precision,
                        coupling_moments=_volatile_coupling_moments(updated),
                        child_kind=child_kind,
                    )

                if isinstance(parent, LayerStack):
                    # The vectors of every slice, each read with the child of its
                    # slice, along a leading axis over the slices.
                    residual, activation, shrink, variance = _map_stack_slices(
                        parent, elements[i - 1], matrix_vectors, precisions[i]
                    )
                else:
                    residual, activation, shrink, variance = matrix_vectors(
                        parent.state,
                        parent.weights_mean,
                        *_child_view(elements[i - 1]),
                        precisions[i],
                    )
                vectors.append((
                    active * residual,
                    activation,
                    active * shrink,
                    variance,
                ))
            factors = tuple(vectors)
        elif learns and not kalman:
            factors = _weight_quantities(updated, learning_kind)
        kronecker = None
        if isinstance(belief_settings, (KroneckerSettings, KalmanSettings)):
            kronecker = (
                kalman_increment_vectors(
                    updated, belief_settings.curvature, belief_settings.beliefs
                )
                if isinstance(belief_settings, KalmanSettings)
                else kronecker_increment_vectors(updated, posterior_vectors),
                active,
            )
        return (
            _input_prediction_error(updated),
            _precision_increments(network, carry_precisions(updated)),
            factors,
            kronecker,
        )

    if predicted is None:

        def per_sample(xi, yi):
            return finish_sample(
                _prediction_sweep(network, xi, time_step=time_step), yi
            )

        input_errors, increments, factors, kronecker = jax.vmap(per_sample)(x, y)
    else:
        # Rebuild each sample's network around the shared (unbatched) weights
        # and static fields; only the layer states carry a batch axis.
        def per_sample_predicted(states_i, yi):
            swept = dataclasses.replace(
                network,
                layers=tuple(
                    dataclasses.replace(elem, state=state_i)
                    for elem, state_i in zip(network.layers, states_i)
                ),
            )
            return finish_sample(swept, yi)

        input_errors, increments, factors, kronecker = jax.vmap(per_sample_predicted)(
            predicted, y
        )

    # Every batch mean below is weighted by these normalised sample weights. A batch
    # whose weights sum to zero contributes no data.
    if sample_weight is None:
        weights = jnp.full(y.shape[0], 1.0 / y.shape[0])
    else:
        total = sample_weight.sum()
        weights = sample_weight / jnp.where(total > 0, total, 1.0)

    new_network = network
    if isinstance(belief_settings, KalmanSettings):
        # Every sample whose observed layer carries a prediction error is one
        # observation: it adds its precision to the belief, and the gradient is the
        # mean of the batch times the number of such samples.
        vectors, active = kronecker
        new_network = vectorised_kalman_update(
            new_network,
            belief_settings,
            vectors,
            weights,
            active if sample_weight is None else active * sample_weight,
            weight_reuse=weight_reuse,
            trust_region_scale=trust_region_scale,
        )
    elif isinstance(belief_settings, SynapticUncertaintySettings):
        # Every sample is one observation: the rule sums the gradients and the
        # curvatures over the samples, each weighted by its sample weight. The rows
        # of a weight matrix that is applied several times per sample are summed
        # with them, so weight_reuse is not read.
        if belief_settings.precision_gradient:
            raise NotImplementedError(
                "precision_gradient=True is available for online learning only: "
                "fit() on one sample per step."
            )
        new_network = _apply_synaptic_uncertainty_updates(
            new_network,
            factors,
            jnp.ones(y.shape[0]) if sample_weight is None else sample_weight,
            belief_settings,
        )
    elif learns:
        # A weight applied k times per sample sums the gradients and curvatures of
        # its k uses, so both contractions are scaled by weight_reuse.
        learning_weights = weights * weight_reuse
        if learning_kind == VARIATIONAL_KIND and network.layer_covariance:
            # The second term is a sum of outer products too, one per row of the
            # evidence that each layer passes on.
            mean_grads = tuple(
                None
                if f is None
                else jnp.einsum("b,b...ri,b...rj->...ij", learning_weights, f[2], f[3])
                - _contract_factors(f, learning_weights)
                for f in factors
            )
        elif learning_kind == VARIATIONAL_KIND:
            # The descent gradient is minus the first outer product, plus the
            # weights times the second one.
            mean_grads = tuple(
                None
                if f is None
                else elem.weights_mean * _contract_factors(f[2:], learning_weights)
                - _contract_factors(f, learning_weights)
                for f, elem in zip(factors, network.layers)
            )
        else:
            mean_grads = tuple(_contract_factors(f, learning_weights) for f in factors)
        if isinstance(belief_settings, KroneckerSettings):
            vectors, active = kronecker
            # The factors mix in the mean over the active samples. A batch with no
            # active sample gives all-zero weights, which leave the factors and their
            # mass as they are.
            mass = active if sample_weight is None else active * sample_weight
            total = mass.sum()
            new_network = vectorised_kronecker_update(
                new_network,
                mean_grads,
                belief_settings,
                vectors,
                mass / jnp.where(total > 0, total, 1.0),
                weight_reuse=weight_reuse,
                trust_region_scale=trust_region_scale,
            )
        else:
            new_network, opt_state = _apply_weight_updates(
                new_network, mean_grads, opt_state, optimiser
            )

    if update_precisions:
        mean_increments = jax.tree_util.tree_map(
            lambda i: jnp.tensordot(weights, i, axes=(0, 0)), increments
        )
        new_network = apply_precision_increments(new_network, mean_increments)

    return new_network, opt_state, input_errors


# Compiled entry point. The unjitted ``_batch_step`` is importable so a larger
# compiled program (e.g. a fused pipeline step) can inline it.
batch_step = eqx.filter_jit(_batch_step)


@eqx.filter_jit
def prediction_pass(
    network: VectorisedNetwork, x: jnp.ndarray, time_step: float = 1.0
) -> jnp.ndarray:
    """Forward-only sweep through the network.

    Sets the predictors on the top element and runs the top-down prediction sweep —
    no prediction errors, posterior updates, or weight learning — returning the
    bottom element's ``expected_mean``. Used by
    :meth:`pyhgf.model.DeepNetwork.predict`.

    Parameters
    ----------
    network :
        The current vectorised network state.
    x :
        The predictors set on the top element.
    time_step :
        The time step of the prediction sweep. The predicted precisions depend on
        it, and so do the predicted means under ``coupling_moments="exact"``, which
        take the moments of the coupling functions under the predicted beliefs: use
        the time step of the training steps to predict as they do.

    Returns
    -------
    expected_mean :
        The bottom element's ``expected_mean`` after the forward sweep.
    """
    return (
        _prediction_sweep(network, x, time_step=time_step).layers[0].state.expected_mean
    )


@eqx.filter_jit
def batched_prediction_pass(
    network: VectorisedNetwork, x: jnp.ndarray, time_step: float = 1.0
) -> jnp.ndarray:
    """Forward-only sweep for a batch of samples, compiled once and reused.

    The batched equivalent of :func:`prediction_pass`: every row of ``x`` is
    an independent sample swept from the same network state. Used by
    :meth:`pyhgf.model.DeepNetwork.predict` so repeated batched calls hit
    the compilation cache instead of rebuilding the batching wrapper.

    Parameters
    ----------
    network :
        The current vectorised network state.
    x :
        Predictors, shape ``(batch, n_input_features)``.
    time_step :
        The time step of the prediction sweep. The predicted precisions depend on
        it, and so do the predicted means under ``coupling_moments="exact"``, which
        take the moments of the coupling functions under the predicted beliefs: use
        the time step of the training steps to predict as they do.

    Returns
    -------
    expected_mean :
        The bottom element's ``expected_mean`` per sample, shape
        ``(batch, n_output_features)``.
    """
    return jax.vmap(
        lambda xi: (
            _prediction_sweep(network, xi, time_step=time_step)
            .layers[0]
            .state.expected_mean
        )
    )(x)


@eqx.filter_jit
def batched_prediction_states(
    network: VectorisedNetwork, x: jnp.ndarray, time_step: float = 1.0
) -> tuple:
    """Batched forward sweep returning the per-sample swept states.

    Like :func:`batched_prediction_pass`, but keeps what the sweep computed:
    one batched ``LayerState`` per element (each field with a leading batch
    axis). Passing these to :func:`batch_step` as ``predicted`` lets the
    learning step start directly from them instead of repeating the forward
    sweep — the weights and static fields are not duplicated per sample,
    only the layer states are.

    The states are the *only* output: the per-sample predictions are read
    from the bottom element's ``expected_mean`` after the call. Returning
    that array alongside the states from the same compiled function produces
    incorrect values under the vmap-of-jit composition on CPU, so callers
    must read it from the returned states.

    Parameters
    ----------
    network :
        The current vectorised network state.
    x :
        Predictors, shape ``(batch, n_input_features)``.
    time_step :
        The time step of the prediction sweep. The predicted precisions depend on
        it, and so do the predicted means under ``coupling_moments="exact"``, which
        take the moments of the coupling functions under the predicted beliefs: use
        the time step of the training steps to predict as they do.

    Returns
    -------
    states :
        One batched ``LayerState`` per element, ordered as
        ``network.layers``.
    """

    def one(xi):
        return tuple(
            elem.state
            for elem in _prediction_sweep(network, xi, time_step=time_step).layers
        )

    return jax.vmap(one)(x)


# ---------------------------------------------------------------------------
# DAG networks
# ---------------------------------------------------------------------------
#
# Continuous networks are DAGs rather than chains: each layer can have one
# value-parent layer and one volatility-parent layer, recorded on the *parent*
# as ``value_child_idx`` / ``volatility_child_idx``. The builder guarantees
# that every parent has a higher index than its children, so the prediction
# sweep runs top-down in descending index order and the update sweep runs
# bottom-up in ascending order.


def _assert_continuous_network(network: VectorisedNetwork) -> None:
    """Check that every element is a continuous ``Layer`` (no stacks, no mixing)."""
    for i, elem in enumerate(network.layers):
        if isinstance(elem, LayerStack):
            raise NotImplementedError(
                "Continuous networks do not support LayerStack elements yet."
            )
        if elem.kind != "continuous":
            raise ValueError(
                f"Layer {i} has kind {elem.kind!r}: continuous sweeps require "
                "an all-continuous network."
            )


def _continuous_parent_maps(
    network: VectorisedNetwork,
) -> tuple[list, list]:
    """Invert the child indices into per-layer parent indices.

    Returns ``(value_parent_of, volatility_parent_of)``, each one entry per layer
    holding the parent's index or ``None``.
    """
    n = len(network.layers)
    value_parent_of: list = [None] * n
    volatility_parent_of: list = [None] * n
    for j, elem in enumerate(network.layers):
        if elem.value_child_idx is not None:
            value_parent_of[elem.value_child_idx] = j
        if elem.volatility_child_idx is not None:
            volatility_parent_of[elem.volatility_child_idx] = j
    return value_parent_of, volatility_parent_of


def _continuous_prediction_sweep(
    network: VectorisedNetwork,
    value_parent_of: list,
    volatility_parent_of: list,
    *,
    time_step: float = 1.0,
) -> VectorisedNetwork:
    """Top-down prediction sweep over a continuous network.

    Predicts every layer from its value and volatility parents, in descending
    index order so parents are always predicted before their children. Nothing
    is clamped: observations enter in :func:`_continuous_update_sweep`. The
    parent maps come from :func:`_continuous_parent_maps`.
    """
    elements = list(network.layers)
    for i in range(len(elements) - 1, -1, -1):
        elem = elements[i]
        vp = value_parent_of[i]
        vlp = volatility_parent_of[i]
        new_state = vectorised_continuous_prediction(
            child_state=elem.state,
            params=elem.params,
            time_step=time_step,
            value_parent_state=None if vp is None else elements[vp].state,
            weights=None if vp is None else elements[vp].weights_mean,
            coupling_fn=None if vp is None else elements[vp].coupling_fn,
            volatility_parent_state=(None if vlp is None else elements[vlp].state),
            volatility_weights=(
                None if vlp is None else elements[vlp].volatility_weights
            ),
            is_input_layer=elem.is_input_layer,
            mean_field_updates=network.mean_field_updates,
            coupling_moments=network.coupling_moments,
        )
        elements[i] = dataclasses.replace(elem, state=new_state)

    return dataclasses.replace(network, layers=tuple(elements))


def _continuous_update_order(network: VectorisedNetwork, value_parent_of: list) -> list:
    """Order in which the update sweep visits the layers above the observation layer.

    A layer is updated after its value and volatility children. The noise parent of
    the observation layer (its volatility parent) is also updated after the value
    parent of the observation layer, since the noise prediction error reads the
    posterior of that value parent (Eq. 72 of [1]_). Among the layers that are ready,
    the lowest index comes first, which is the ascending order when the noise parent
    has a higher index than the value parent.

    References
    ----------
    .. [1] Weber, L. A., Waade, P. T., Legrand, N., Møller, A. H., Stephan, K. E., &
       Mathys, C. (2026). The generalized hierarchical Gaussian filter.
       doi:10.7554/elife.110174.1
    """
    n = len(network.layers)
    dependencies: dict[int, set[int]] = {i: set() for i in range(1, n)}
    for i in range(1, n):
        elem = network.layers[i]
        for child_idx in (elem.value_child_idx, elem.volatility_child_idx):
            if child_idx is not None and child_idx != 0:
                dependencies[i].add(child_idx)
        if elem.volatility_child_idx == 0 and value_parent_of[0] is not None:
            dependencies[i].add(value_parent_of[0])

    order: list = []
    while dependencies:
        ready = [i for i, deps in sorted(dependencies.items()) if not deps - set(order)]
        if not ready:
            raise ValueError("The layers of the continuous network form a cycle.")
        order.append(ready[0])
        del dependencies[ready[0]]
    return order


def _continuous_update_sweep(
    network: VectorisedNetwork,
    y: jnp.ndarray,
    value_parent_of: list,
    *,
    time_step: float = 1.0,
) -> VectorisedNetwork:
    """Bottom-up prediction-error and posterior-update sweep.

    Clamps the observations on layer 0 and computes its value prediction error, then
    walks the layers in the order of :func:`_continuous_update_order`: each layer's
    posterior integrates the prediction errors of its value and volatility children,
    and its own prediction errors are then written for the parents above. When layer
    0 has a volatility parent, that parent is a noise parent: before its update,
    layer 0 computes its noise prediction error from the posterior of its value
    parent (Eq. 72 of [1]_). ``value_parent_of`` comes from
    :func:`_continuous_parent_maps`; the volatility side is read off each layer's
    ``has_volatility_parent``.

    References
    ----------
    .. [1] Weber, L. A., Waade, P. T., Legrand, N., Møller, A. H., Stephan, K. E., &
       Mathys, C. (2026). The generalized hierarchical Gaussian filter.
       doi:10.7554/elife.110174.1
    """
    elements = list(network.layers)
    # The mean-field updates do not read the coupling moments.
    moments = "taylor" if network.mean_field_updates else network.coupling_moments

    # Clamp the observations and compute the leaf value prediction error. A
    # volatility parent of the leaf reads its noise prediction error instead of a
    # volatility prediction error, computed below.
    leaf_state = dataclasses.replace(elements[0].state, mean=y)
    leaf_state = vectorised_continuous_prediction_error(
        leaf_state, has_volatility_parent=False
    )
    elements[0] = dataclasses.replace(elements[0], state=leaf_state)

    for i in _continuous_update_order(network, value_parent_of):
        elem = elements[i]

        value_child = None
        if elem.value_child_idx is not None:
            child_elem = elements[elem.value_child_idx]
            value_child = ValueChild(
                state=child_elem.state,
                weights=elem.weights_mean,
                coupling_fn=elem.coupling_fn,
                # Only layer 0 is clamped, and the update loop below skips it,
                # so its posterior precision is the one that never moves.
                precision_is_clamped=child_elem.is_input_layer,
                # The time step scales the drift of a state layer, not that of the
                # observation layer (see `vectorised_continuous_prediction`).
                time_scale=1.0 if child_elem.is_input_layer else time_step,
            )

        volatility_child = None
        if elem.volatility_child_idx is not None:
            child_elem = elements[elem.volatility_child_idx]
            if child_elem.is_input_layer:
                # Noise parent: the noise prediction error of the observation layer
                # reads the posterior of its value parent, updated before this layer.
                vp = value_parent_of[elem.volatility_child_idx]
                noise_precision = None
                if moments == "exact":
                    # The predicted precision of the observation layer also counts
                    # the residual of the linearised coupling function: the noise
                    # prediction error reads the precision of the observation noise
                    # alone, exp(-(ω + κ μ̂)).
                    assert child_elem.params.tonic_volatility is not None
                    noise_precision = jnp.exp(
                        -child_elem.params.tonic_volatility
                        - jnp.matmul(elem.volatility_weights, elem.state.expected_mean)
                    )
                noise_state = vectorised_continuous_noise_prediction_error(
                    child_elem.state,
                    value_parent_state=None if vp is None else elements[vp].state,
                    weights=None if vp is None else elements[vp].weights_mean,
                    coupling_fn=None if vp is None else elements[vp].coupling_fn,
                    coupling_moments=moments,
                    noise_precision=noise_precision,
                )
                child_elem = dataclasses.replace(child_elem, state=noise_state)
                elements[elem.volatility_child_idx] = child_elem
            volatility_child = VolatilityChild(
                state=child_elem.state,
                kappa=elem.volatility_weights,
                params=child_elem.params,
                is_noise_child=child_elem.is_input_layer,
            )

        if value_child is None and volatility_child is None:
            # A layer nobody names as parent receives no message; nothing to do.
            continue

        new_state = vectorised_continuous_posterior_update(
            elem.state,
            value_child=value_child,
            volatility_child=volatility_child,
            volatility_updates=network.volatility_updates,
            time_step=time_step,
            max_posterior_precision=network.max_posterior_precision,
            mean_field_updates=network.mean_field_updates,
            coupling_moments=network.coupling_moments,
        )

        # Prediction errors are only needed when a parent above will read them.
        if value_parent_of[i] is not None or elem.has_volatility_parent:
            new_state = vectorised_continuous_prediction_error(
                new_state, has_volatility_parent=elem.has_volatility_parent
            )

        elements[i] = dataclasses.replace(elem, state=new_state)

    return dataclasses.replace(network, layers=tuple(elements))


@eqx.filter_jit
def run_continuous_scan(
    network: VectorisedNetwork,
    ys: jnp.ndarray,
    time_steps: jnp.ndarray,
    record: tuple = (),
) -> tuple:
    """Filter a sequence of observations through a continuous network.

    Runs ``jax.lax.scan`` over (prediction sweep, update sweep) pairs. There
    is no weight learning: the coupling matrices are parameters of the filter.

    Parameters
    ----------
    network :
        The initial continuous network state.
    ys :
        Observations clamped on layer 0 at each step, shape ``(T, n_obs)``.
    time_steps :
        Per-step time steps, shape ``(T,)``.
    record :
        Tuple of ``LayerState`` field names to record at every step. With an
        empty tuple (default) the per-step output is layer 0's ``expected_mean``
        alone; otherwise it is ``(traj_step, prediction)``.

    Returns
    -------
    ``(final_network, step_output)`` with per-step outputs stacked along a
    leading ``(T,)`` axis.
    """
    # The topology is static, so validate and invert it once rather than once
    # per sweep inside the scan body.
    _assert_continuous_network(network)
    value_parent_of, volatility_parent_of = _continuous_parent_maps(network)

    def body(net, xs):
        y, dt = xs
        predicted = _continuous_prediction_sweep(
            net, value_parent_of, volatility_parent_of, time_step=dt
        )
        updated = _continuous_update_sweep(predicted, y, value_parent_of, time_step=dt)
        prediction = updated.layers[0].state.expected_mean
        if record:
            traj_step = {
                field: tuple(getattr(elem.state, field) for elem in updated.layers)
                for field in record
            }
            return updated, (traj_step, prediction)
        return updated, prediction

    return jax.lax.scan(body, network, (ys, time_steps))
