# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

"""Rank-one factors of the ``"standard"`` and ``"precision_weighted"`` learning kinds.

:func:`learning_weights_vectorised` returns, for one weight matrix, the two vectors
whose outer product is the descent gradient. The private helpers compute the factors of
every element after the update sweep, and assemble or contract them over a batch.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax
import jax.numpy as jnp

from pyhgf.coupling import IDENTITY, Coupling
from pyhgf.typing.vectorised import Layer, LayerStack, LayerState, VectorisedNetwork
from pyhgf.updates.vectorised.elements import _child_view, _volatile_coupling_moments

# The learning kinds whose factors :func:`learning_weights_vectorised` returns. Both
# share the same base term and factorise into a child-side and a parent-side vector (a
# rank-one product), which is why the gradient is assembled as a single outer product.
SEPARABLE_KINDS: tuple = ("standard", "precision_weighted")


def learning_weights_vectorised(
    parent_state: LayerState,
    child_state: LayerState,
    coupling_fn: Callable,
    kind: str = "precision_weighted",
    parent_has_constant: bool = False,
    child_kind: str = "continuous",
    coupling_moments: str = "taylor",
) -> tuple:
    r"""Per-layer weight-learning factors for the vectorised deep network.

    Returns the two vectors of the descent gradient of one weight matrix, which is
    rank-one: :math:`u \otimes h`, with :math:`u` a factor per child and :math:`h`
    the coupled activation of each parent. Returning factors rather than an
    assembled matrix lets a batched caller average over samples and contract once
    (``einsum('bi,bj->ij') / batch``): the same arithmetic, without materialising
    one weight-matrix-sized array per sample.

    The gradient is strictly *local*: what one weight gets reads only the prediction
    error and precision at its child and the activation at its parent, never a
    reduction over the other parents or children in the layer.

    **The parent-side factor** is the activation of the parent that the weight
    multiplies. With ``coupling_moments="taylor"``, it is the coupling function at
    the parent's posterior mean, :math:`h_i = g(\mu_i)`. With
    ``coupling_moments="exact"`` and a non-linear coupling function, the child is
    predicted from :math:`\sum_i w_{ai} \, \mathbb{E}[g(x_i)]` under the predicted
    belief :math:`x_i \sim \mathcal{N}(\hat{\mu}_i, 1/\hat{\pi}_i)` of the parent
    (:func:`~pyhgf.updates.vectorised.volatile.prediction.vectorised_layer_prediction`),
    and the factor is this mean, :math:`h_i = \mathbb{E}[g(x_i)]`: the derivative of
    the child's prediction with respect to the weight, so that :math:`u \otimes h`
    is the gradient of the prediction error that the sweep computed. The two
    factors differ most for a parent below the kink of a rectified linear unit,
    where :math:`g(\mu_i)` is close to zero and :math:`\mathbb{E}[g(x_i)]` is not.
    The identity coupling (:data:`pyhgf.coupling.IDENTITY`) keeps the posterior mean
    :math:`h_i = \mu_i` under both settings, so that a linear network learns the
    same weights under both.

    **The child-side gradient factor** starts from the value prediction error
    :math:`\delta = \mu_\text{child} - \hat{\mu}_\text{child}`, and *kind*
    decides what scales it:

    - ``"standard"`` takes :math:`\delta` alone, the raw gradient of an
      *unweighted* squared error. This coincides with the free-energy gradient
      only where the child precision is one (the unit-precision output or
      categorical convention).
    - ``"precision_weighted"`` scales by the child's *posterior* precision,
      :math:`\delta\,\pi_a`. This is the **backprop-parity** mode: a moved
      interior belief shifts by (routed error) / posterior precision, so
      weighting by that same posterior precision cancels the division and
      reproduces the backpropagated gradient node for node at *any* precision
      setting. A hidden layer with a covariance matrix (``layer_covariance`` of
      :class:`pyhgf.model.DeepNetwork`) moves by its posterior covariance times the
      routed error, which no precision per node undoes: :math:`\delta\,\pi_a` would
      mix the errors of the units of the layer. The factor is then the routed error
      itself, which the update sweep stores in the state (``routed_error``).

    A binary child drops the precision factor either way: its ``precision``
    field holds the Bernoulli variance :math:`p(1-p)`, which cancels through
    the sigmoid in the gradient, so keeping it would count the same term
    twice.

    Parameters
    ----------
    parent_state :
        Current state of the parent layer.
    child_state :
        Current state of the child layer (with observations), after the update
        sweep has written its posterior.
    coupling_fn :
        Coupling function applied to parent means.
    kind :
        The metric the gradient is expressed in, one of
        :data:`SEPARABLE_KINDS`.
    parent_has_constant :
        If True, the parent layer has a constant input node (mean = 1.0,
        precision = 1.0) appended to its activations after coupling.
    child_kind :
        The child layer's node kind, ``"binary"``, ``"categorical"`` or
        anything else for a continuous one.
    coupling_moments :
        ``"taylor"`` (default) takes the parent-side factor :math:`g(\mu_i)` at the
        parent's posterior mean. ``"exact"`` takes the mean
        :math:`\mathbb{E}[g(x_i)]` of a non-linear coupling function under the
        parent's predicted belief, which is the activation an exact prediction
        uses, and leaves the factor of the identity coupling at the posterior mean.

    Returns
    -------
    factors :
        The pair ``(u, h)``. The child-side factor :math:`u` has shape
        ``(n_children,)`` and the parent-side factor :math:`h` has shape
        ``(n_parents[+1],)``. The gradient is ``u[:, None] * h[None, :]``.
        Non-finite entries are zeroed, so optax never propagates a NaN or an inf
        through its moment accumulators.

    Raises
    ------
    ValueError
        If *kind* is unrecognised.
    """
    if kind not in SEPARABLE_KINDS:
        raise ValueError(f"Unknown kind '{kind}'. Expected one of {SEPARABLE_KINDS}.")

    # The parent-side factor: h_i = g(mu_i) or, with the exact moments and a
    # non-linear coupling, the mean E[g(x_i)] under the parent's predicted belief,
    # which the prediction of the child read. The identity coupling keeps the
    # posterior mean. A constant input node contributes a fixed activation of 1.0.
    coupling = Coupling.from_callable(coupling_fn)
    if coupling_moments == "exact" and coupling is not IDENTITY:
        h, _, _ = coupling.moments(
            parent_state.expected_mean, 1.0 / parent_state.expected_precision
        )
    else:
        h = coupling_fn(parent_state.mean)
    if parent_has_constant:
        h = jnp.concatenate([h, jnp.ones(1)])
    h = jnp.where(jnp.isfinite(h), h, 0.0)

    # Child-side gradient factor, in descent form: sign-flipped from the
    # natural "ascent" formulation so it composes with standard optax
    # (apply_updates performs weights + updates, and sgd(lr).update returns
    # -lr * grad).
    u = child_state.mean - child_state.expected_mean
    if kind != "standard" and child_kind != "binary":
        if child_state.routed_error is None:
            u = u * child_state.precision  # posterior precision
        else:
            u = child_state.routed_error
    u = -jnp.where(jnp.isfinite(u), u, 0.0)

    return u, h


def _stack_weight_op(
    stack: LayerStack, child_elem, learning_kind: str, coupling_moments: str = "taylor"
):
    """Learning factors for every slice of a ``LayerStack``.

    The child of slice 0 is the layer below the stack (``child_elem``); the child of
    slice k>0 is slice k-1 within the stack. Slice 0 is the boundary and is computed
    on its own: its child keeps its actual kind, since it may be the clamped binary
    or categorical observation layer, whose gradient factor differs from a continuous
    child's. The interior slices ``1 .. N-1`` all have a stack slice as their child
    and are ``vmap``-ed together.

    Returns
    -------
    tuple
        The stacked factor pair.
    """
    child_state, child_kind, _ = _child_view(child_elem)

    def slice_factors(parent_state, child_state_for_slice, kind):
        return learning_weights_vectorised(
            parent_state=parent_state,
            child_state=child_state_for_slice,
            coupling_fn=stack.coupling_fn,
            kind=learning_kind,
            parent_has_constant=stack.add_constant_input,
            child_kind=kind,
            coupling_moments=coupling_moments,
        )

    # Boundary: slice 0 from the external child, with the child's own kind.
    first = slice_factors(
        jax.tree_util.tree_map(lambda x: x[0], stack.state), child_state, child_kind
    )
    # Interior slices 1 .. N-1, whose children are the stack's own slices. A
    # single-slice stack maps over a zero-length axis and the concatenation
    # below just wraps the boundary factors.
    rest = jax.vmap(lambda p, c: slice_factors(p, c, "continuous"))(
        jax.tree_util.tree_map(lambda x: x[1:], stack.state),
        jax.tree_util.tree_map(lambda x: x[:-1], stack.state),
    )
    return jax.tree_util.tree_map(
        lambda f, r: jnp.concatenate([f[None, ...], r], axis=0), first, rest
    )


def _weight_quantities(network: VectorisedNetwork, learning_kind: str) -> tuple:
    r"""Per-element weight-learning factors, without applying them.

    Must run *after* :func:`~pyhgf.utils.vectorised_belief_propagation._update_sweep`,
    so the per-layer states already carry their prediction errors / posteriors.
    Returns one entry per element, matched 1:1 to
    ``network.layers`` (``None`` for the bottom element, which has no incoming
    weights); each entry is the factor pair of
    :func:`learning_weights_vectorised`.
    Assemble them with :func:`_gradient_matrix`.

    With the exact coupling moments (see
    :func:`~pyhgf.updates.vectorised.elements._volatile_coupling_moments`), the
    parent-side factor of a non-linear coupling function is its mean under the
    parent's predicted belief, so that the weight update reads the linearisation that
    the sweeps used.
    """
    elements = network.layers
    coupling_moments = _volatile_coupling_moments(network)
    factors: list = [None]
    for i in range(1, len(elements)):
        parent = elements[i]
        if isinstance(parent, LayerStack):
            factors.append(
                _stack_weight_op(
                    parent, elements[i - 1], learning_kind, coupling_moments
                )
            )
            continue
        child_state, child_kind, _ = _child_view(elements[i - 1])
        factors.append(
            learning_weights_vectorised(
                parent_state=parent.state,
                child_state=child_state,
                coupling_fn=parent.coupling_fn,
                kind=learning_kind,
                parent_has_constant=parent.add_constant_input,
                child_kind=child_kind,
                coupling_moments=coupling_moments,
            )
        )
    return tuple(factors)


def _gradient_matrix(factors) -> Optional[jnp.ndarray]:
    """Assemble the descent gradient from one element's factors."""
    if factors is None:
        return None
    u, h = factors[0], factors[1]
    return u[..., :, None] * h[..., None, :]


def _contract_factors(factors, weights: jnp.ndarray) -> Optional[jnp.ndarray]:
    r"""Weighted sum over the batch of per-sample outer products :math:`u \otimes v`.

    ``factors`` is ``None`` for the bottom element, or a tuple whose first two entries
    ``(u, v)`` carry a leading batch axis: ``(batch, n_children)`` and ``(batch,
    n_parents)`` for a ``Layer``, ``(batch, n_slices, ...)`` for a ``LayerStack``.
    ``weights`` has shape ``(batch,)``; with the normalised weights of
    :func:`~pyhgf.utils.vectorised_belief_propagation._batch_step` the result is the
    weighted batch mean, with the weights' shape.

    Each sample's two factors are multiplied before the sum, so their covariance over
    the batch is kept.
    """
    if factors is None:
        return None
    u, v = factors[:2]
    return jnp.einsum("b,b...i,b...j->...ij", weights, u, v)
