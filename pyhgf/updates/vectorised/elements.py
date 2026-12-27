# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

"""Uniform views of the elements of a vectorised network.

A vectorised network is a chain of elements, each a ``Layer`` or a ``LayerStack``. These
helpers read what the belief propagation sweeps and the weight learning need from either
kind, so that neither has to branch on the element type.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp

from pyhgf.coupling import Coupling
from pyhgf.typing.vectorised import LayerStack, LayerState, VectorisedNetwork

#: Floor applied to precisions before any division.
_EPS = 1e-30


def _stack_slice(stack: LayerStack, index: int):
    """Return ``(state, params, weights_mean)`` of the stack slice at ``index``.

    Index ``0`` is the bottommost slice, ``-1`` the topmost.
    """
    state = jax.tree_util.tree_map(lambda x: x[index], stack.state)
    params = jax.tree_util.tree_map(lambda x: x[index], stack.params)
    return state, params, stack.weights_mean[index]


def _child_view(elem) -> tuple[Any, str, bool]:
    """Treat a ``Layer`` or ``LayerStack`` uniformly when acting as a child.

    Returns ``(state, kind, is_input_layer)``. What's needed when something above is
    doing a posterior update or computing prediction-error-driven weight gradients using
    this element's state as the child.

    For a ``LayerStack``, the child role is filled by the *topmost* slice (the slice
    closest to the parent above the stack).
    """
    if isinstance(elem, LayerStack):
        state, _, _ = _stack_slice(elem, -1)
        return state, elem.kind, False  # interior; never the clamped leaf
    return elem.state, elem.kind, elem.is_input_layer


def _map_stack_slices(stack: LayerStack, child_elem, matrix_fn, *per_slice):
    """Apply ``matrix_fn`` to every weight matrix of a ``LayerStack``.

    Slice :math:`k` of a stack holds the weights that predict its child from the layer
    of that slice. The child of slice 0 is the element below the stack (``child_elem``),
    with its own kind, which may be the clamped observed layer. The child of every other
    slice is the slice below it, a hidden layer of the stack. Slice 0 is therefore
    computed on its own and the other slices are mapped together.

    ``matrix_fn(parent_state, weights, child_state, child_kind, child_is_input_layer,
    *values)`` reads one slice: the state and the weight matrix of its layer, the view
    of its child (see :func:`_child_view`), and the entry of each array of ``per_slice``
    for that slice. It returns a PyTree of arrays whose structure is the same for every
    slice.

    Returns the results stacked along a leading axis over the slices. A stack of one
    slice maps over an axis of length zero, and the result holds slice 0 alone.
    """
    child_state, child_kind, child_is_input_layer = _child_view(child_elem)
    first_state, _, first_weights = _stack_slice(stack, 0)
    first = matrix_fn(
        first_state,
        first_weights,
        child_state,
        child_kind,
        child_is_input_layer,
        *(values[0] for values in per_slice),
    )
    rest = jax.vmap(
        lambda state, weights, below, *values: matrix_fn(
            state, weights, below, stack.kind, False, *values
        )
    )(
        jax.tree_util.tree_map(lambda x: x[1:], stack.state),
        stack.weights_mean[1:],
        jax.tree_util.tree_map(lambda x: x[:-1], stack.state),
        *(values[1:] for values in per_slice),
    )
    return jax.tree_util.tree_map(
        lambda f, r: jnp.concatenate([f[None, ...], r], axis=0), first, rest
    )


def _sweeps_reach_top(network: VectorisedNetwork) -> bool:
    """Whether both sweeps should treat the top element as a member of the hierarchy.

    Gating the two sweeps on one predicate keeps them in step: a top element that
    receives a posterior update must also receive the precision prediction that
    carries it into the next step, or its precision would accumulate with nothing
    advancing it.

    Requires ``update_input_layer``, something below the top to send it a message,
    and a volatile top element. A binary layer's predicted precision is a function
    of its predicted mean, which is clamped to the predictors here, so there is no
    precision of its own for the sweeps to move.
    """
    return (
        network.update_input_layer
        and len(network.layers) > 1
        and network.layers[-1].kind == "volatile"
    )


def _volatile_coupling_moments(network: VectorisedNetwork) -> str:
    """Return the coupling moments that the sweeps of a volatile network read.

    The moments of a coupling function are taken under the uncertainty that a value
    parent propagates to its children. ``network.coupling_moments`` therefore applies
    only with ``feedforward_uncertainty`` and ``predict_precision``, under the relaxed
    updates; otherwise the sweeps linearise the coupling functions at the expected means
    (``"taylor"``). The prediction and the update sweeps read the same value, so that
    both use the same linearisation.
    """
    if (
        network.feedforward_uncertainty
        and network.predict_precision
        and not network.mean_field_updates
    ):
        return network.coupling_moments
    return "taylor"


def _child_given_activations(
    child_state: LayerState,
    parent_state: LayerState,
    weights: jnp.ndarray,
    coupling_fn: Callable,
    coupling_moments: str,
) -> LayerState:
    r"""Condition a child on the coupled activations of its parents.

    The conditional expected precision :math:`\bar{\pi}_a` of the prediction is that of
    the child given the values :math:`x_b` of its parents. With the exact coupling
    moments, each activation :math:`g(x_b)` is a linear function of :math:`x_b` plus a
    residual of variance :math:`R_b` that :math:`x_b` leaves unknown, so
    :math:`1 / \bar{\pi}_a` holds :math:`\sum_b W_{ab}^2 R_b`. The gradient and the
    curvature of the weights condition the child on the activations themselves, which
    hold their residuals, and count :math:`R_b` in the variance of :math:`g(x_b)`. The
    precision they read is

    .. math::

        \Big( \frac{1}{\bar{\pi}_a} - \sum_b W_{ab}^2 R_b \Big)^{-1},

    with :math:`R_b` under the predicted belief of the parent, as the prediction counts
    it. The variance of uncertain weights stays in it. The first-order expansion leaves
    no residual, and the state is returned as it is.

    Returns the state of the child with this precision as its
    ``conditional_expected_precision``.
    """
    if coupling_moments != "exact":
        return child_state
    _, _, residual = Coupling.from_callable(coupling_fn).linearise(
        parent_state.expected_mean,
        1.0 / parent_state.expected_precision,
        coupling_moments,
    )
    variance = 1.0 / child_state.conditional_expected_precision
    # The difference is known up to the rounding of the variance it is taken from.
    remaining = jnp.maximum(
        variance - jnp.matmul(weights[:, : residual.shape[-1]] ** 2, residual),
        jnp.finfo(variance.dtype).eps * variance,
    )
    return dataclasses.replace(
        child_state, conditional_expected_precision=1.0 / remaining
    )


def _integrates_other_parents(
    child_kind: str, feedforward_uncertainty: bool, predict_precision: bool
) -> bool:
    r"""Whether a parent's update integrates the other parents of its child.

    The posterior-step relaxation conditions a Gaussian child :math:`a` on the updated
    parent :math:`b` alone, with the other parents of :math:`a` integrated over their
    predicted beliefs (:math:`\bar{\pi}_{a|b}`), when the prediction step integrates
    them too: with ``feedforward_uncertainty`` and ``predict_precision``, the
    condition under which the predicted precision of a child carries the variance of
    its value parents (see :func:`_volatile_coupling_moments`). Otherwise the
    prediction step treats the parents as known, and so does the posterior step
    (:math:`\bar{\pi}_a`). Binary and categorical children keep their canonical
    factors.
    """
    return (
        feedforward_uncertainty
        and predict_precision
        and child_kind in ("volatile", "continuous")
    )


def _edge_mask(elem) -> Optional[jnp.ndarray]:
    """Boolean mask of the weights that are edges, or ``None`` when all of them are.

    A one-to-one element (``fully_connected=False``) connects node :math:`i` of the
    child layer to node :math:`i` of this layer only, so only the diagonal of its
    ``weights_mean`` is an edge. A ``LayerStack`` mask broadcasts over the slice axis.
    """
    if elem.fully_connected or elem.weights_mean is None:
        return None
    n_children, n_parents = elem.weights_mean.shape[-2:]
    return jnp.eye(n_children, n_parents, dtype=bool)


def _weights_variance(elem) -> Optional[jnp.ndarray]:
    r"""Variance of every incoming weight of an element, or ``None`` without a belief.

    One over the precision of the weight belief, :math:`1 / (\pi_p + \Delta)`, with
    :math:`\pi_p` the element's ``weights_precision_prior`` and :math:`\Delta` its
    ``weights_precision_delta``, shape of ``weights_mean``. The entries of a one-to-one
    element that are not edges (see :func:`_edge_mask`) have no variance.
    """
    if elem.weights_precision_delta is None:
        return None
    variance = 1.0 / jnp.maximum(
        elem.weights_precision_prior + elem.weights_precision_delta, _EPS
    )
    mask = _edge_mask(elem)
    return variance if mask is None else jnp.where(mask, variance, 0.0)
