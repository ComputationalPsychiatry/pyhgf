# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

"""Vectorised prediction update for volatile node layers."""

import dataclasses
from typing import Callable, Optional

import jax.numpy as jnp
from jax import Array

from pyhgf.coupling import Coupling
from pyhgf.typing.vectorised import LayerParams, LayerState
from pyhgf.updates.prediction.continuous import MIN_PREDICTED_VARIANCE
from pyhgf.updates.vectorised.volatile.covariance import (
    predicted_factor,
    propagated_root,
)


def _predict_volatility_level(
    state: LayerState,
    params: LayerParams,
    time_step: float,
    has_volatility_parent: bool,
) -> tuple[Optional[Array], Optional[Array], Optional[Array], Array]:
    r"""Advance a layer's internal volatility level and read off its diffusion term.

    Shared by every value-level prediction, whether the layer is predicted from a
    parent (:func:`vectorised_layer_prediction`) or from nothing at all
    (:func:`vectorised_root_prediction`).

    Returns ``(expected_mean_vol, expected_precision_vol, effective_precision_vol,
    predicted_volatility)``. The last is :math:`\Omega_a^{(k)}`, the variance the
    value level accumulates over this time step. The volatility level enters it at
    its expected mean, :math:`\Omega_a^{(k)} = t^{(k)} \exp(\omega_a +
    \hat{\mu}_{\mathrm{vol}})`. Volatility coupling is fixed at 1. The
    value level carries a tonic volatility :math:`\omega` of its own only when
    ``params.tonic_volatility`` is allocated (see
    ``DeepNetwork(tonic_volatility=True)``); when it is ``None`` the diffusion is
    driven entirely by the volatility level.

    Without a volatility parent the level is frozen: its three fields pass through
    unchanged. The diffusion term is then zero — unless the layer carries a tonic
    volatility, in which case the value level still undergoes a Gaussian random
    walk at the fixed rate :math:`\exp(\omega)`.
    """
    if not has_volatility_parent:
        if params.tonic_volatility is None:
            return (
                state.mean_vol,
                state.precision_vol,
                state.effective_precision_vol,
                jnp.zeros_like(state.precision),
            )
        predicted_volatility = time_step * jnp.exp(params.tonic_volatility)
        predicted_volatility = jnp.where(
            predicted_volatility > 1e-128, predicted_volatility, jnp.nan
        )
        return (
            state.mean_vol,
            state.precision_vol,
            state.effective_precision_vol,
            predicted_volatility,
        )

    assert state.mean_vol is not None
    assert state.precision_vol is not None

    # Autoconnection strength of the volatility level is fixed at 1.
    expected_mean_vol = state.mean_vol

    predicted_volatility_vol = time_step * jnp.exp(params.tonic_volatility_vol)
    predicted_volatility_vol = jnp.where(
        predicted_volatility_vol > 1e-128, predicted_volatility_vol, jnp.nan
    )
    expected_precision_vol = 1.0 / (
        1.0 / state.precision_vol + predicted_volatility_vol
    )
    effective_precision_vol = predicted_volatility_vol * expected_precision_vol

    total_volatility = expected_mean_vol
    if params.tonic_volatility is not None:
        total_volatility = total_volatility + params.tonic_volatility
    predicted_volatility = time_step * jnp.exp(total_volatility)
    predicted_volatility = jnp.where(
        predicted_volatility > 1e-128, predicted_volatility, jnp.nan
    )

    return (
        expected_mean_vol,
        expected_precision_vol,
        effective_precision_vol,
        predicted_volatility,
    )


def vectorised_layer_prediction(
    child_state: LayerState,
    parent_state: LayerState,
    weights: jnp.ndarray,
    params: LayerParams,
    time_step: float,
    coupling_fn: Callable = jnp.tanh,
    parent_has_constant: bool = False,
    has_volatility_parent: bool = True,
    is_input_layer: bool = False,
    predict_precision: bool = True,
    feedforward_uncertainty: bool = False,
    coupling_moments: str = "taylor",
    layer_covariance: bool = False,
    weights_variance: Optional[jnp.ndarray] = None,
) -> LayerState:
    r"""Predict expected mean/precision for all nodes in a volatile-node layer.

    Computes both the value-level (external) and volatility-level (internal)
    predictions. Two predicted precisions of the value level are stored:

    .. math::

        \bar{\pi}_a^{(k)} = \left( \frac{1}{\pi_a^{(k-1)}} + \Omega_a^{(k)}
            \right)^{-1}, \qquad
        \frac{1}{\hat{\pi}_a^{(k)}} = \frac{1}{\bar{\pi}_a^{(k)}}
            + \sum_b \frac{ (\alpha_b \, g'(\hat{\mu}_b))^2 }
                          { \hat{\pi}_b },

    without the time step: the expected mean is :math:`\sum_b \alpha_b
    g(\hat{\mu}_b)`, a level rather than a drift, so the value parents and their
    updates do not take the time step either. Here :math:`\bar{\pi}_a`
    (``conditional_expected_precision``) is the
    AR-plus-volatility chain precision without parent-uncertainty bleed-through and
    :math:`\hat{\pi}_a` (``expected_precision``) adds the first-order Taylor
    value-coupling contribution from each value parent. The bleed-through term uses
    the parent's *marginal* predicted precision :math:`\hat{\pi}_b`
    (``parent_state.expected_precision``), so that every parent passes its full
    marginal predictive variance on to its children. The volatility level enters
    :math:`\Omega_a^{(k)}` at its expected mean.

    With ``coupling_moments="exact"``, the coupling function is replaced by its
    statistical linearisation under the predicted belief
    :math:`x_b \sim \mathcal{N}(\hat{\mu}_b, 1/\hat{\pi}_b)` of each value parent, as
    in :func:`pyhgf.updates.prediction.continuous.predict_value_coupling_variance`.
    With :math:`A_b = \mathbb{E}[g'(x_b)]` the mean slope and
    :math:`R_b = \mathrm{Var}[g(x_b)] - A_b^2 / \hat{\pi}_b` the variance of the
    residual of the linear function (:meth:`pyhgf.coupling.Coupling.moments`):

    .. math::

        \hat{\mu}_a^{(k)} = \sum_b \alpha_b \, \mathbb{E}[g(x_b)], \qquad
        \frac{1}{\bar{\pi}_a^{(k)}} = \frac{1}{\pi_a^{(k-1)}} + \Omega_a^{(k)}
            + \sum_b \alpha_b^2 R_b, \qquad
        \frac{1}{\hat{\pi}_a^{(k)}} = \frac{1}{\bar{\pi}_a^{(k)}}
            + \sum_b \frac{(\alpha_b A_b)^2}{\hat{\pi}_b}.

    The marginal predicted variance then carries
    :math:`\sum_b \alpha_b^2 \mathrm{Var}[g(x_b)]`. An input layer, which keeps its
    prior precision :math:`\pi_a`, takes
    :math:`1 / (1/\pi_a + \sum_b \alpha_b^2 R_b)` for both predicted precisions.
    The residual variance :math:`\sum_b \alpha_b^2 R_b` is stored in
    ``residual_variance``, so that the precision carried to the next sample can leave
    it out.

    With ``layer_covariance``, the value parents propagate the covariance of their
    beliefs, and :math:`1 / \hat{\pi}_a` is the diagonal of the predicted covariance of
    the layer,

    .. math::

        \hat{\Sigma}_a = \operatorname{diag} \left( \frac{1}{\bar{\pi}_a} \right)
            + W \left( A_b \hat{\Sigma}_b A_b + R_b \right) W^\top, \qquad
        \frac{1}{\bar{\pi}_a^{(k)}} = \frac{1}{\pi_a^{(k-1)}} + \Omega_a^{(k)}.

    The residuals :math:`R_b` are shared by the nodes of the layer, so that their
    variance is part of the propagated covariance under both ``coupling_moments``, and
    ``residual_variance`` does not hold it. The square root of :math:`\hat{\Sigma}_a` is
    stored in ``expected_covariance_root`` for the posterior update (see
    :mod:`pyhgf.updates.vectorised.volatile.covariance`). An input layer has
    :math:`\bar{\pi}_a = \pi_a`, and does not store the square root: its value is
    observed.

    With ``weights_variance``, the coupling strengths are the means of Gaussian
    beliefs, :math:`\alpha_b \sim \mathcal{N}(\mu_{\alpha_b}, \sigma^2_{\alpha_b})`,
    independent of each other and of the value parents. The expected mean reads the
    means :math:`\mu_{\alpha_b}`, as do the two variances above, and the product of
    each coupling strength with the coupled activation of its parent adds

    .. math::

        V^{\alpha}_a = \sum_b \sigma^2_{\alpha_b} \, \mathbb{E}[g(x_b)^2],
        \qquad
        \mathbb{E}[g(x_b)^2] = \mathbb{E}[g(x_b)]^2 + \mathrm{Var}[g(x_b)],

    to the conditional predicted variance :math:`1/\bar{\pi}_a^{(k)}`, and so to the
    marginal one: the variance of a product of two independent Gaussian variables,
    less the term :math:`\mu_{\alpha_b}^2 \mathrm{Var}[g(x_b)]` that the value
    coupling already counts. :math:`\mathrm{Var}[g(x_b)]` is the variance that the
    value parent propagates, :math:`(g'(\hat{\mu}_b))^2 / \hat{\pi}_b` or, with the
    exact moments, :math:`A_b^2 / \hat{\pi}_b + R_b`; it is zero without
    ``feedforward_uncertainty``, and for the constant input, whose activation is one.
    An input layer takes :math:`1 / (1/\pi_a + V^{\alpha}_a)` for both predicted
    precisions, so that the precision of its prediction carries the uncertainty of
    the weights. :math:`V^{\alpha}_a` is added to ``residual_variance``: the next
    prediction adds it afresh, so the precision carried to the next sample leaves it
    out.

    With ``layer_covariance``, :math:`\mathrm{Var}[g(x_b)]` is read from the diagonal of
    :math:`A_b \hat{\Sigma}_b A_b + R_b`. The coupling strengths of two nodes of the
    layer are independent, so :math:`V^{\alpha}_a` adds to the diagonal matrix
    :math:`\operatorname{diag}(1 / \bar{\pi}_a)` and leaves the covariances between the
    nodes unchanged. ``residual_variance`` then holds :math:`V^{\alpha}_a` alone.

    Parameters
    ----------
    child_state :
        Current state of the child layer (being predicted).
    parent_state :
        Current state of the parent layer (predictor).
    weights :
        Weight matrix connecting child to parent, shape
        ``(n_children, n_parents)`` or ``(n_children, n_parents + 1)``
        when the parent layer includes a constant input node.
    params :
        Layer parameters for the child layer.
    time_step :
        Time step :math:`t^{(k)}` for the prediction.
    coupling_fn :
        Coupling function applied to parent means (default :func:`jax.numpy.tanh`).
    parent_has_constant :
        If True, the parent layer has a constant input node (mean = 1.0)
        appended to its activations. The last column of *weights* carries the
        bias connections and is treated as linearly coupled (:math:`g(1) = 1`),
        regardless of *coupling_fn*; the constant node's derivative is zero and
        its predicted precision is infinite, so it contributes nothing to the
        value-coupling variance.
    predict_precision :
        Whether the prediction step advances the precisions; see
        :func:`vectorised_layer_prediction`.
    has_volatility_parent :
        If True (default), the layer has an implied internal volatility parent
        whose state (``mean_vol``, ``precision_vol``) is predicted and updated.
        If False, the value level's only volatility source is its tonic
        volatility, when one is allocated; without one it does not undergo a
        Gaussian random walk at all: the diffusion term is dropped and the
        conditional predicted precision equals the prior precision.
    feedforward_uncertainty :
        Whether the value parents propagate their uncertainty to this layer. With
        ``False`` (the default) they do not: the value-coupling variance is dropped,
        so the marginal and the conditional predicted precision coincide and the only
        uncertainty entering the layer is its own volatility parent's. With ``True``
        the parent's uncertainty bleeds through as the law of total variance requires.
    coupling_moments :
        ``"taylor"`` (default) linearises the coupling function at the expected means
        of the value parents. ``"exact"`` uses its moments under the predicted
        beliefs of the value parents. Only read with ``feedforward_uncertainty`` and
        ``predict_precision``, since the moments are taken under the uncertainty that
        the value parents propagate.
    layer_covariance :
        Whether the value parents propagate the covariance of their beliefs rather than
        one variance each. Requires ``feedforward_uncertainty`` and
        ``predict_precision``. Defaults to ``False``.
    predict_precision :
        Whether the prediction step advances the precisions at all. With ``False``
        both predicted precisions are held at the layer's prior precision, the
        effective precision is zero, and the volatility level is left untouched,
        so the only thing prediction produces is the expected mean. Precision then
        moves solely through the posterior update, if that is enabled. This is the
        same treatment ``is_input_layer`` gives an observed leaf, applied to every
        layer.
    is_input_layer :
        If True, the layer is treated as an observed input/leaf: it does not
        undergo a Gaussian random walk between observations. The volatility
        contribution to the value-level expected precision is skipped,
        ``expected_precision`` and ``conditional_expected_precision`` are both set
        to the prior precision, and the effective precision is zeroed — mirroring
        the continuous-node treatment in
        :func:`pyhgf.updates.prediction.continuous.continuous_node_prediction`.
    weights_variance :
        The variances :math:`\sigma^2_{\alpha_b}` of the coupling strengths under a
        weight belief, shape of *weights*, or ``None`` (default) for coupling
        strengths that are known. Not read without ``predict_precision``.

    Returns
    -------
    LayerState
        Updated child layer state with predicted means and precisions populated
        for both the value and volatility levels.
    """
    # 1. VOLATILITY LEVEL PREDICTION (internal) ----------------------------------------
    # ----------------------------------------------------------------------------------
    if predict_precision:
        (
            expected_mean_vol,
            expected_precision_vol,
            effective_precision_vol,
            predicted_volatility,
        ) = _predict_volatility_level(
            child_state, params, time_step, has_volatility_parent
        )
    else:
        # Nothing downstream reads the volatility level when the value-level
        # precisions are frozen: its only route into the value level is the
        # diffusion term, and its own posterior update is driven by the effective
        # precision, which is zero below.
        expected_mean_vol = child_state.mean_vol
        expected_precision_vol = child_state.precision_vol
        effective_precision_vol = child_state.effective_precision_vol

    # 2. VALUE LEVEL PREDICTION (external) ---------------------------------------------
    # ----------------------------------------------------------------------------------

    # Mean prediction via matrix multiply
    # weights shape: (n_children, n_parents) or (n_children, n_parents + 1)
    # parent_state.expected_mean shape: (n_parents,)
    # Apply coupling to the parent activations only; the constant bias node is
    # always wired in linearly (g(1) = 1) regardless of coupling_fn — the same
    # convention as the binary prediction, the weight-learning step, the
    # per-node backend, and the Rust backend (constant-state nodes are forced
    # to identity coupling).
    exact_moments = (
        coupling_moments == "exact" and predict_precision and feedforward_uncertainty
    )
    # Linear stand-in of g around each parent's expected mean: its value, its slope
    # and the variance of its residual. The first-order Taylor expansion gives g(μ̂_b),
    # g'(μ̂_b) and no residual; the exact moments give E[g], E[g'] and the residual
    # variance under the parent's predicted belief N(μ̂_b, 1/π̂_b).
    coupled_parents, g_prime, residual = Coupling.from_callable(coupling_fn).linearise(
        parent_state.expected_mean,
        1.0 / parent_state.expected_precision,
        "exact" if exact_moments else "taylor",
    )
    if parent_has_constant:
        coupled_parents = jnp.concatenate([coupled_parents, jnp.ones(1)])

    # Expected mean: λ = 0 for i.i.d. classification — the previous value does
    # not bias the next prediction. time_step does not enter the mean here.
    expected_mean = jnp.matmul(weights, coupled_parents)

    # Variance of the residuals of the linearised coupling function, which only the
    # exact moments leave: Σ_j W[i, j]² · (Var[g_j] − A_j² / π̂_j). With a covariance per
    # layer it is part of the covariance that the parents propagate, and the field is
    # kept for the variance of the weights, on the states that have it.
    residual_variance = (
        None
        if layer_covariance
        and weights_variance is None
        and child_state.residual_variance is None
        else jnp.zeros_like(child_state.precision)
    )
    covariance_root = child_state.expected_covariance_root

    if predict_precision:
        # Value-coupling term. Linearising g around μ̂_b and marginalising over each
        # parent's Gaussian yields, per child node i, the additional variance
        #     Σ_j (W[i, j] · A_j)² / π̂_j,
        # using the parent's marginal predicted precision π̂_j (= `expected_precision`).
        # The slope A_j is g'(μ̂_j) (first-order Taylor expansion) or, with the exact
        # moments, E[g'(x_j)]. The constant-bias parent (if any) has infinite
        # precision and contributes zero.
        # Second moment E[g_j²] of the coupled activation of each parent, which the
        # variance of the weights multiplies. Without feedforward uncertainty the
        # parents are known and it is the squared activation.
        second_moment = coupled_parents**2
        if not feedforward_uncertainty:
            # No uncertainty is propagated by the value parents: the child's predicted
            # precision comes from its own prior and its own volatility parent alone,
            # which is what :func:`vectorised_root_prediction` already does for the top
            # layer. The parent's derivative is not needed, so the autodiff call goes
            # with it.
            value_coupling_variance = jnp.zeros_like(child_state.precision)
        elif layer_covariance:
            # Diagonal of W (A Σ̂ A + R) Wᵀ, with Σ̂ the predicted covariance of the
            # parent layer. The constant node never varies: its column is left out.
            parent_root = propagated_root(
                parent_state,
                weights[:, : g_prime.shape[0]],
                g_prime,
                residual if exact_moments else None,
            )
            value_coupling_variance = jnp.sum(parent_root**2, axis=1)
            # The variance of each coupled activation, on the diagonal of A Σ̂ A + R.
            second_moment = second_moment.at[: g_prime.shape[0]].add(
                g_prime**2 / parent_state.expected_precision + residual
            )
        else:
            parent_precision = parent_state.expected_precision
            if exact_moments:
                if parent_has_constant:
                    residual = jnp.concatenate([residual, jnp.zeros(1)])
                residual_variance = jnp.matmul(weights**2, residual)
            if parent_has_constant:
                # The constant node never varies: zero derivative, infinite precision.
                parent_precision = jnp.concatenate([
                    parent_precision,
                    jnp.array([jnp.inf]),
                ])
                g_prime = jnp.concatenate([g_prime, jnp.zeros(1)])
            # Σ_j (W[i, j] · g'_j)² / π_j, computed as (W²) @ (g'² / π): the
            # weight-dependent factor is a constant matrix, so the per-node sum is a
            # matrix product with a per-node vector. No time step: the expected mean
            # W @ g(μ̂) is a level, not a drift (unlike a state node of the Network
            # class, whose drift the time step scales).
            per_parent_variance = g_prime**2 / parent_precision
            value_coupling_variance = jnp.matmul(weights**2, per_parent_variance)
            second_moment = second_moment + per_parent_variance
            if exact_moments:
                second_moment = second_moment + residual

        if weights_variance is not None:
            # Variance of the weights: Σ_j Var[W_ij] · E[g_j²]. Like the residual of
            # the linearised coupling function, it does not depend on the values of
            # the parents, so it adds to the conditional variance and is stored with
            # the variances that the next prediction adds afresh.
            residual_variance = residual_variance + jnp.matmul(
                weights_variance, second_moment
            )

        # Precision: λ = 1 — the posterior variance is learned and carried across
        # trials, so carried_variance = λ²/π = 1/π. Split from the mean's λ = 0.
        carried_variance = 1.0 / child_state.precision
        # Conditional π̄_a: carried variance + volatility, no parent bleed-through
        # (the parent's Schur complement acts on this; π̂_a would double-count). With
        # the exact moments, the residual of the linearised coupling function does
        # not depend on the parent's value and adds to the conditional variance; with a
        # covariance per layer, the value-coupling variance holds it. The variance of
        # the weights adds to the conditional variance in both cases.
        conditional_variance = carried_variance + predicted_volatility
        if residual_variance is not None:
            conditional_variance = conditional_variance + residual_variance
        conditional_expected_precision = 1.0 / jnp.maximum(
            conditional_variance, MIN_PREDICTED_VARIANCE
        )

        # Marginal π̂_a: add the law-of-total-variance parent bleed-through.
        expected_precision = 1.0 / jnp.maximum(
            1.0 / conditional_expected_precision + value_coupling_variance,
            MIN_PREDICTED_VARIANCE,
        )
        if layer_covariance and not is_input_layer:
            covariance_root = predicted_factor(
                conditional_expected_precision, parent_root
            )

        # Effective precision γ — only the volatility-driven part enters γ, since γ
        # is consumed by the volatility-coupling posterior update.
        effective_precision = predicted_volatility * expected_precision
    else:
        # Frozen: both predicted precisions stay at the prior and nothing is
        # carried into the volatility-coupling update. The parent's derivative is
        # not needed either, so the autodiff call is skipped with it.
        conditional_expected_precision = child_state.precision
        expected_precision = child_state.precision
        effective_precision = jnp.zeros_like(child_state.precision)

    # Input/leaf override: an observed layer with no value children does not
    # undergo a Gaussian random walk between observations, so the
    # tonic-volatility contribution to the value-level expected precision is
    # dropped (matches the continuous-node treatment). The conditional and
    # marginal coincide in this regime since both lose the volatility term and
    # there is no parent-uncertainty bleed-through to apply. With a covariance per
    # layer, the marginal is the precision of the predictive distribution of the
    # observations, and the conditional that of the observation noise.
    if is_input_layer:
        conditional_expected_precision = child_state.precision
        if (exact_moments and not layer_covariance) or (
            predict_precision and weights_variance is not None
        ):
            # The residual of the linearised coupling function and the variance of
            # the weights add to the variance of the observation noise.
            conditional_expected_precision = 1.0 / (
                1.0 / child_state.precision + residual_variance
            )
        expected_precision = conditional_expected_precision
        if layer_covariance:
            expected_precision = 1.0 / (
                1.0 / conditional_expected_precision + value_coupling_variance
            )
        effective_precision = jnp.zeros_like(effective_precision)

    return dataclasses.replace(
        child_state,
        expected_mean=expected_mean,
        expected_precision=expected_precision,
        conditional_expected_precision=conditional_expected_precision,
        effective_precision=effective_precision,
        expected_mean_vol=expected_mean_vol,
        expected_precision_vol=expected_precision_vol,
        effective_precision_vol=effective_precision_vol,
        residual_variance=residual_variance,
        expected_covariance_root=covariance_root,
    )


def vectorised_root_prediction(
    layer_state: LayerState,
    params: LayerParams,
    time_step: float,
    has_volatility_parent: bool = True,
    predict_precision: bool = True,
) -> LayerState:
    r"""Predict the precisions of a layer that has no value parent above it.

    The top (input) layer of a deep network is clamped to the predictors, so its
    expected mean is supplied from outside the hierarchy rather than produced by a
    parent's top-down prediction. Everything else about it is still predicted: the
    volatility level advances exactly as it does anywhere else, and the value-level
    predicted precisions follow the same chain as
    :func:`vectorised_layer_prediction`, minus the value-coupling variance. The conditional and the
    marginal predicted precision therefore coincide:

    .. math::

        \bar{\pi}_a^{(k)} = \hat{\pi}_a^{(k)}
            = \left( \frac{1}{\pi_a^{(k-1)}} + \Omega_a^{(k)} \right)^{-1}.

    This is what lets the input layer's precision *move*. Without it,
    ``expected_precision`` is frozen at whatever the layer was built with, and
    because the layer below reads it to form its own value-coupling variance, the
    whole hierarchy inherits a constant input precision. Running this kernel makes
    that quantity track the evidence the layer has accumulated: the posterior
    precision written by the bottom-up sweep enters here on the next step, damped by
    the volatility level.

    ``expected_mean`` is deliberately left untouched.

    Parameters
    ----------
    layer_state :
        Current state of the layer, carrying the posterior ``precision`` (and, with a
        volatility parent, ``precision_vol`` / ``mean_vol``) left by the previous step.
    params :
        Layer parameters for this layer.
    time_step :
        Time step :math:`t^{(k)}` for the prediction.
    has_volatility_parent :
        If True (default), the implied internal volatility parent is predicted and
        contributes a diffusion term to the value level. If False, the value level
        diffuses only through its tonic volatility, when one is allocated; without
        one it does not drift between observations and the predicted precision is
        just the prior precision.

    Returns
    -------
    LayerState
        Updated layer state with the predicted precisions of both levels populated,
        and ``expected_mean`` unchanged.
    """
    if predict_precision:
        (
            expected_mean_vol,
            expected_precision_vol,
            effective_precision_vol,
            predicted_volatility,
        ) = _predict_volatility_level(
            layer_state, params, time_step, has_volatility_parent
        )

        # No value parent, hence no value-coupling variance: the conditional and
        # the marginal predicted precision are the same quantity.
        expected_precision = 1.0 / (1.0 / layer_state.precision + predicted_volatility)
        effective_precision = predicted_volatility * expected_precision
    else:
        # Frozen, as in :func:`vectorised_layer_prediction`.
        expected_mean_vol = layer_state.mean_vol
        expected_precision_vol = layer_state.precision_vol
        effective_precision_vol = layer_state.effective_precision_vol
        expected_precision = layer_state.precision
        effective_precision = jnp.zeros_like(layer_state.precision)

    return dataclasses.replace(
        layer_state,
        expected_precision=expected_precision,
        conditional_expected_precision=expected_precision,
        effective_precision=effective_precision,
        expected_mean_vol=expected_mean_vol,
        expected_precision_vol=expected_precision_vol,
        effective_precision_vol=effective_precision_vol,
    )
