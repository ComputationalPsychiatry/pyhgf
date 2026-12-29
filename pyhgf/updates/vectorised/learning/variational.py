# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

"""The ``"variational"`` gradient of the Kronecker-factored weight belief.

:func:`vectorised_variational_gradient` is the descent gradient of one weight matrix
under the posterior of the beliefs, the M-step of variational expectation maximisation.
It is not a rank-one product, so it is assembled per weight matrix rather than from the
factors of :mod:`~pyhgf.updates.vectorised.learning.factors`. It is the difference of
two outer products of the vectors that :func:`variational_gradient_vectors` returns,
which batch learning sums over the samples. :func:`relaxed_effective_precision` is the
precision of a child's prediction under the observations, which the gradient shrinks the
weights by and the Kronecker-factored weight belief uses as its output increment.
:func:`factorised_posterior_precisions` returns the posterior precisions of the parents
under a belief that factorises over the units of a layer, which the gradient and the
input increment of the Kronecker-factored weight belief read as the variances of the
parents.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax.numpy as jnp

from pyhgf.coupling import Coupling
from pyhgf.math import relaxed_edge_factors
from pyhgf.typing.vectorised import LayerStack, LayerState, VectorisedNetwork
from pyhgf.updates.vectorised.elements import (
    _EPS,
    _child_given_activations,
    _child_view,
    _integrates_other_parents,
    _map_stack_slices,
    _sweeps_reach_top,
    _volatile_coupling_moments,
)
from pyhgf.updates.vectorised.volatile.posterior import (
    vectorised_posterior_update_precision_value_level,
)

#: The ``gradient`` setting of ``"kronecker"`` whose gradient is not rank-one and is
#: assembled by :func:`vectorised_variational_gradient` instead of the factors of
#: :func:`~pyhgf.updates.vectorised.learning.factors.learning_weights_vectorised`.
VARIATIONAL_KIND: str = "variational"


def relaxed_effective_precision(
    child_state: LayerState,
    child_is_input_layer: bool = False,
    mean_field_updates: bool = False,
) -> jnp.ndarray:
    r"""Relaxed effective precision of a child layer, one value per unit.

    .. math::

        s_a = \frac{\bar{\pi}_a\, \pi^y_a}{\bar{\pi}_a + \pi^y_a},
        \qquad \pi^y_a = \max(\pi_a - \hat{\pi}_a, 0),

    with :math:`\bar{\pi}_a` the conditional expected precision of the child and
    :math:`\pi^y_a` the evidence it received from below. :math:`s_a` is the precision
    of the prediction of unit :math:`a` under the observations: one over the sum of the
    variance of the prediction given the parents, :math:`1 / \bar{\pi}_a`, and the
    variance the evidence leaves, :math:`1 / \pi^y_a`. It is :math:`\bar{\pi}_a` for the
    clamped observed layer (:math:`\pi^y_a \to \infty`, the observations are known
    exactly) and under ``mean_field_updates``, whose posterior has no covariance
    between layers.

    :math:`\bar{\pi}_a` is read from the state. With the exact coupling moments, the
    variance :math:`1 / \bar{\pi}_a` of the prediction holds the residuals of the
    linearised coupling functions, and the learning rules pass a state without them
    (see :func:`vectorised_variational_gradient`).

    Parameters
    ----------
    child_state :
        The child layer after the update sweep, as its parent sees it.
    child_is_input_layer :
        Whether the child is the clamped observed layer.
    mean_field_updates :
        Whether the beliefs follow the mean-field updates.

    Returns
    -------
    jnp.ndarray
        :math:`s_a`, shape ``(n_child,)``.
    """
    conditional = child_state.conditional_expected_precision
    if child_is_input_layer or mean_field_updates:
        return conditional
    evidence = jnp.maximum(child_state.precision - child_state.expected_precision, 0.0)
    return conditional * evidence / jnp.maximum(conditional + evidence, _EPS)


def factorised_posterior_precisions(network: VectorisedNetwork) -> tuple:
    r"""Posterior precisions of the layers under a belief that factorises over units.

    The weights predicting child :math:`a` from the parents :math:`b` are learned
    from the belief over the whole parent layer. With the coupling functions replaced
    by linear functions of slope :math:`A_b`, as in the update sweep, the children
    :math:`a` give the parent layer the joint posterior precision

    .. math::

        \Lambda_{bb'} = \hat{\pi}_b\, \delta_{bb'}
            + \sum_a s_a\, W_{ab} A_b\, W_{ab'} A_{b'},

    with :math:`\hat{\pi}_b` the expected precision of parent :math:`b` and
    :math:`s_a` the relaxed effective precision of child :math:`a`
    (:func:`relaxed_effective_precision`). The Gaussian belief :math:`q` that
    factorises over the units of the layer and minimises the Kullback-Leibler
    divergence from :math:`q` to this posterior has the precisions of its diagonal,

    .. math::

        \Lambda_{bb} = \hat{\pi}_b + A_b^2 \sum_a W_{ab}^2\, s_a,

    which this function returns for every layer that the update sweep updates.

    The posterior precision :math:`\pi_b` that the update sweep stores is
    :math:`\Lambda_{bb}` when the sweep conditions each child on all of its parents.
    When the sweep integrates the other parents of a child over their predicted
    beliefs (a Gaussian child, with ``feedforward_uncertainty`` and
    ``predict_precision``, see
    :func:`~pyhgf.updates.vectorised.volatile.posterior.vectorised_posterior_update_precision_value_level`),
    :math:`1 / \pi_b` is instead the marginal variance of unit :math:`b`,
    :math:`(\Lambda^{-1})_{bb} \geq 1 / \Lambda_{bb}`, exactly when no two children of
    :math:`b` share another parent and approximately otherwise. :math:`\Lambda_{bb}`
    is then computed here from the same messages, with each child conditioned on all
    of its parents. The two precisions are equal when every child has a single
    parent. The learning rules do not read them in a network with ``layer_covariance``,
    whose layers have a full posterior covariance (see
    :func:`~pyhgf.updates.vectorised.learning.covariance.covariance_weight_vectors`).

    A ``LayerStack`` holds one layer per slice, and its precisions have a leading
    axis over the slices. The children of slice 0 are the units of the element below
    the stack, and those of every other slice are the units of the slice below it.

    Parameters
    ----------
    network :
        The network after the update sweep.

    Returns
    -------
    tuple
        One array of precisions per element, shape ``(n_nodes,)``, or
        ``(n_slices, n_nodes)`` for a ``LayerStack``, and ``None`` for the bottom
        element. A top element that the sweeps do not update is clamped to the
        predictors, which are known, so its precisions are infinite: the sweeps never
        read the posterior precision its state holds.
    """
    elements = network.layers
    top = len(elements) - 1
    coupling_moments = _volatile_coupling_moments(network)
    precisions: list = [None]
    for i in range(1, len(elements)):
        parent = elements[i]
        if i == top and not _sweeps_reach_top(network):
            precisions.append(jnp.full_like(parent.state.mean, jnp.inf))
            continue

        def layer_precisions(
            parent_state,
            weights,
            child_state,
            child_kind,
            child_is_input_layer,
            parent=parent,
        ):
            # The precisions of one layer: ``parent_state`` and ``weights`` are those
            # of that layer, the element ``parent`` gives what its layers share.
            if network.mean_field_updates or not _integrates_other_parents(
                child_kind, network.feedforward_uncertainty, network.predict_precision
            ):
                return parent_state.precision
            # The sweep stored the marginal precisions of the units. The precisions
            # of the factorised belief come from the same update with each child
            # conditioned on all of its parents, and take the bounds of the sweep.
            n_parents = parent_state.mean.shape[-1]
            return jnp.clip(
                vectorised_posterior_update_precision_value_level(
                    layer=parent_state,
                    child=child_state,
                    weights=weights[:, :n_parents],
                    coupling_fn=parent.coupling_fn,
                    child_is_input_layer=child_is_input_layer,
                    coupling_moments=coupling_moments,
                ),
                parent_state.expected_precision,
                network.max_posterior_precision,
            )

        if isinstance(parent, LayerStack):
            precisions.append(
                _map_stack_slices(parent, elements[i - 1], layer_precisions)
            )
        else:
            precisions.append(
                layer_precisions(
                    parent.state, parent.weights_mean, *_child_view(elements[i - 1])
                )
            )
    return tuple(precisions)


def variational_gradient_vectors(
    parent_state: LayerState,
    child_state: LayerState,
    weights: jnp.ndarray,
    coupling_fn: Callable,
    parent_has_constant: bool = False,
    child_is_input_layer: bool = False,
    mean_field_updates: bool = False,
    parent_precision: Optional[jnp.ndarray] = None,
    coupling_moments: str = "taylor",
    child_kind: str = "volatile",
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    r"""Return the four vectors of one sample's variational gradient.

    The descent gradient of :func:`vectorised_variational_gradient`, which states
    every term, is

    .. math::

        -\big( u\, \bar{g}^\top - W \odot (s\, v^\top) \big),

    with :math:`u_a = \bar{\pi}_a\, \rho_a` the weighted noise of each child,
    :math:`\bar{g}` the coupled activations of the parents, :math:`s` the relaxed
    effective precisions of the children (:func:`relaxed_effective_precision`) and
    :math:`v` the variances of the coupled activations. The weights enter the second
    term only, so the mean of the gradient over a batch is formed from the sums over
    the samples of the two outer products, without a matrix per sample.

    The parameters are those of :func:`vectorised_variational_gradient`.

    Returns
    -------
    tuple
        ``(u, g, s, v)``: :math:`u` and :math:`s` of shape ``(n_child,)``,
        :math:`\bar{g}` and :math:`v` of the length of a row of ``weights``. With
        ``parent_has_constant``, :math:`\bar{g}` ends with one for the constant input
        and :math:`v` with zero. A non-finite entry is set to zero together with the
        entry of the other vector of the same side, so that it removes its row or
        its column from both products.
    """
    n_parents = parent_state.mean.shape[-1]
    matrix = weights[:, :n_parents]
    if parent_precision is None:
        parent_precision = parent_state.precision
    # The residuals of the coupling functions are in the variance of the activations. A
    # binary or categorical child never counts them in its precision.
    gaussian_child = _integrates_other_parents(
        child_kind, feedforward_uncertainty=True, predict_precision=True
    )
    if gaussian_child:
        child_state = _child_given_activations(
            child_state, parent_state, weights, coupling_fn, coupling_moments
        )
    conditional = child_state.conditional_expected_precision
    shrink = relaxed_effective_precision(
        child_state, child_is_input_layer, mean_field_updates
    )
    coupling = Coupling.from_callable(coupling_fn)
    if coupling_moments == "exact":
        # The predicted variance of the activations, zero for clamped parents, then
        # their posterior given the child.
        variance = jnp.where(
            jnp.isinf(parent_precision), 0.0, 1.0 / parent_state.expected_precision
        )
        activation, slope, residual = coupling.linearise(
            parent_state.expected_mean, variance, coupling_moments
        )
        spread = slope**2 * variance + residual
        effective, gain = relaxed_edge_factors(
            conditional,
            child_state.expected_precision,
            child_state.precision,
            matrix**2 * spread if gaussian_child else jnp.zeros_like(matrix),
            child_is_input_layer,
        )
        message = jnp.matmul(child_state.value_prediction_error, matrix * gain)
        activation += (
            spread * message / (1.0 + spread * jnp.sum(matrix**2 * effective, axis=0))
        )
        parent_variance = spread / (1.0 + spread * jnp.matmul(shrink, matrix**2))
    else:
        variance = 1.0 / jnp.maximum(parent_precision, _EPS)
        activation, slope, _ = coupling.linearise(parent_state.mean, variance)
        parent_variance = slope**2 * variance
    prediction = jnp.matmul(matrix, activation)
    if parent_has_constant:
        prediction = prediction + weights[:, -1]
    if child_is_input_layer or mean_field_updates:
        # The noise is the difference of the posterior means: the observations are
        # known exactly, and the mean-field posterior has no covariance between
        # layers.
        weighted_residual = conditional * (child_state.mean - prediction)
    else:
        # The child's noise given its parents' posterior beliefs: the prediction
        # error it sent up, weighted by the relaxed gain, less s_a times the shift
        # of its prediction.
        evidence = jnp.maximum(
            child_state.precision - child_state.expected_precision, 0.0
        )
        gain = (
            conditional
            * child_state.precision
            / jnp.maximum(conditional + evidence, _EPS)
        )
        weighted_residual = gain * (
            child_state.mean - child_state.expected_mean
        ) - shrink * (prediction - child_state.expected_mean)
    if parent_has_constant:
        activation = jnp.append(activation, 1.0)
        parent_variance = jnp.append(parent_variance, 0.0)
    child_side = jnp.isfinite(weighted_residual) & jnp.isfinite(shrink)
    parent_side = jnp.isfinite(activation) & jnp.isfinite(parent_variance)
    return (
        jnp.where(child_side, weighted_residual, 0.0),
        jnp.where(parent_side, activation, 0.0),
        jnp.where(child_side, shrink, 0.0),
        jnp.where(parent_side, parent_variance, 0.0),
    )


def vectorised_variational_gradient(
    parent_state: LayerState,
    child_state: LayerState,
    weights: jnp.ndarray,
    coupling_fn: Callable,
    parent_has_constant: bool = False,
    child_is_input_layer: bool = False,
    mean_field_updates: bool = False,
    parent_precision: Optional[jnp.ndarray] = None,
    coupling_moments: str = "taylor",
    child_kind: str = "volatile",
) -> jnp.ndarray:
    r"""Descent gradient of one weight matrix under the posterior of the beliefs.

    The weights :math:`W` predict child :math:`a` from the parents :math:`b` with
    precision :math:`\bar{\pi}_a` (the child's conditional expected precision),
    :math:`x_a \sim \mathcal{N}(\sum_b W_{ab}\, g(x_b) + c_a, 1/\bar{\pi}_a)`. This
    returns the gradient of the expected log-likelihood of that factor under the
    posterior of the beliefs (the M-step of variational expectation maximisation):

    .. math::

        \frac{\partial}{\partial W_{ab}} = \bar{\pi}_a \Big( \rho_a\, \bar{g}_b
            + \mathrm{Cov}(x_a, g(x_b))
            - W_{ab}\, v_b \Big),

    with the units of the parent layer independent of each other, :math:`\rho_a` the
    posterior mean of the child's noise :math:`x_a - \sum_b W_{ab}\, g(x_b) - c_a`,
    and :math:`\bar{g}_b = \mathbb{E}[g(x_b)]` and :math:`v_b =
    \mathrm{Var}[g(x_b)]` the posterior mean and variance of the coupled activation of
    parent :math:`b`. With ``coupling_moments="taylor"`` this is
    :math:`\bar{g}_b = g(\mu_b)` and :math:`v_b = g'(\mu_b)^2 / \pi_b`. With
    ``"exact"``, the sweeps read the activation as a linear function of the parent plus a
    residual (:meth:`pyhgf.coupling.Coupling.linearise`), of predicted mean :math:`c_b`
    and predicted variance :math:`C_b = A_b^2 / \hat{\pi}_b + R_b`. The observations
    inform the residual as well as the parent, so the activation has its own posterior,

    .. math::

        \bar{g}_b = c_b + \frac{C_b \sum_a W_{ab}\, g_{a|b}\, \delta_a}
            {1 + C_b \sum_a W_{ab}^2\, \pi^{\mathrm{eff}}_{a|b}}, \qquad
        v_b = \frac{C_b}{1 + C_b \sum_a W_{ab}^2\, s_a},

    with the factors of :func:`pyhgf.math.relaxed_edge_factors` for the edge variances
    :math:`W_{ab}^2 C_b`. The moments of :math:`g` under the posterior belief of
    :math:`x_b` would take :math:`R_b` afresh instead, and the gradient would not be
    zero on average at the weights that generate the observations.
    :math:`\bar{\pi}_a` is the precision of the child given the activations
    :math:`g(x_b)`, whose residuals :math:`v_b` counts: with ``"exact"``, the variance
    that the residuals under the predicted beliefs add to the conditional variance of
    the child is taken out of it.
    :math:`\pi_b` is ``parent_precision``, the precision of the parent under a belief
    that factorises over the units of its layer
    (:func:`factorised_posterior_precisions`). On the relaxed edge the posterior
    covariance is :math:`\mathrm{Cov}(x_a, g(x_b)) = \bar{\pi}_a W_{ab}\, v_b /
    (\bar{\pi}_a + \pi^y_a)`, with :math:`\pi^y_a = \pi_a - \hat{\pi}_a` the evidence
    the child received from below, so the two variance terms combine into

    .. math::

        \frac{\partial}{\partial W_{ab}} = \bar{\pi}_a\, \rho_a\, \bar{g}_b
            - W_{ab}\, s_a\, v_b,
        \qquad s_a = \frac{\bar{\pi}_a\, \pi^y_a}{\bar{\pi}_a + \pi^y_a}.

    :math:`s_a` is the relaxed effective precision of the child. It is
    :math:`\bar{\pi}_a` for the clamped observed layer (:math:`\pi^y_a \to \infty`, the
    observations are known exactly) and under ``mean_field_updates``, whose posterior
    has no covariance between layers. The second term shrinks each weight in
    proportion to the variance of the coupled activation of its parent. The bias
    column takes :math:`\bar{\pi}_a\, \rho_a`.

    The noise is read at the parents' posterior beliefs. Given them, the child's prior
    is :math:`\mathcal{N}(\hat{\mu}_a + \Delta_a, 1/\bar{\pi}_a)`, with
    :math:`\Delta_a = \sum_b W_{ab}\, \bar{g}_b + c_a - \hat{\mu}_a` the shift of its
    prediction, and the evidence from below brings the precision :math:`\pi^y_a` and
    the information :math:`\pi_a \delta_a`, with :math:`\delta_a = \mu_a -
    \hat{\mu}_a` the child's prediction error. Combining the two gives

    .. math::

        \bar{\pi}_a\, \rho_a = \frac{\bar{\pi}_a}{\bar{\pi}_a + \pi^y_a}
            \big( \pi_a \delta_a - \pi^y_a \Delta_a \big)
            = \frac{\bar{\pi}_a\, \pi_a}{\bar{\pi}_a + \pi^y_a}\, \delta_a
            - s_a\, \Delta_a,

    the prediction error of the child, weighted by its relaxed gain given all of its
    parents, less the part of it that the parents' moves explain. The gain is that of
    :func:`~pyhgf.updates.vectorised.volatile.posterior.vectorised_posterior_update_mean_value_level`
    when the update sweep conditions the child on all of its parents. When the sweep
    integrates the other parents of the child over their predicted beliefs, its gain
    depends on the edge, and the gain given all of the parents still applies here:
    the noise of the child is read at the posterior beliefs of all of its parents. For
    the clamped observed layer and under ``mean_field_updates`` this is the difference
    of the posterior means, :math:`\rho_a = \mu_a - \sum_b W_{ab}\, \bar{g}_b - c_a`.
    On a hidden child
    with more than one unit the two differ: the child's mean is formed with the
    diagonal of its predicted covariance, while the parents' moves also carry the
    evidence its sibling units received, so the difference of the means keeps a share
    of those moves that does not shrink as the hidden precisions grow. With
    :math:`\rho_a` read at the parents' posterior beliefs, under the relaxed updates,
    the gradient tends to that of the forward pass (the ``"backprop"`` gradient) as the
    conditional expected precisions of the hidden layers grow, provided the variance
    of the top layer, clamped to the predictors, stays negligible against theirs.

    The child is taken to be Gaussian. For a clamped categorical or binary child,
    whose prediction passes through a link function, this is the gradient of the
    squared distance between the observations and the prediction of the weights, not
    that of the likelihood of the layer. In a network with ``layer_covariance``,
    :func:`~pyhgf.updates.vectorised.learning.covariance.covariance_variational_vectors`
    gives this gradient with the covariances between the units of a layer.

    Parameters
    ----------
    parent_state :
        The parent layer after the update sweep (posterior means and precisions).
    child_state :
        The child layer after the update sweep, as its parent sees it: the topmost
        slice when the child is a ``LayerStack``.
    weights :
        The weight matrix predicting the child, shape ``(n_child, n_parent)`` or
        ``(n_child, n_parent + 1)`` with the bias as the last column.
    coupling_fn :
        Coupling function applied to the parents.
    parent_has_constant :
        Whether the last column of ``weights`` is the bias.
    child_is_input_layer :
        Whether the child is the clamped observed layer.
    mean_field_updates :
        Whether the beliefs follow the mean-field updates.
    parent_precision :
        The posterior precision :math:`\pi_b` of the parents under a belief that
        factorises over the units of their layer, shape ``(n_parent,)``, as
        :func:`factorised_posterior_precisions` returns it. ``None`` (default) reads
        the posterior precision of ``parent_state``.
    coupling_moments :
        ``"taylor"`` (default) or ``"exact"``: how the coupling function is replaced by
        a linear function. The learning sweep passes the moments that the update sweep
        read
        (:func:`~pyhgf.updates.vectorised.elements._volatile_coupling_moments`).
    child_kind :
        The kind of the child layer, read with ``coupling_moments="exact"``. The
        precisions of a ``"binary"`` or ``"categorical"`` child hold neither the variance
        of its parents nor their residuals.

    Returns
    -------
    jnp.ndarray
        The descent gradient (the negative of the derivative above), shape of
        ``weights``, so that it composes with ``optax.apply_updates`` as the other
        learning kinds do.
    """
    residual, activation, shrink, variance = variational_gradient_vectors(
        parent_state=parent_state,
        child_state=child_state,
        weights=weights,
        coupling_fn=coupling_fn,
        parent_has_constant=parent_has_constant,
        child_is_input_layer=child_is_input_layer,
        mean_field_updates=mean_field_updates,
        parent_precision=parent_precision,
        coupling_moments=coupling_moments,
        child_kind=child_kind,
    )
    ascent = residual[:, None] * activation[None, :] - weights * (
        shrink[:, None] * variance[None, :]
    )
    return -jnp.where(jnp.isfinite(ascent), ascent, 0.0)
