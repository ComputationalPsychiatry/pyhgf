# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

r"""Weight-belief rule of the ``"synaptic_uncertainty"`` learning kind.

Each weight carries a Gaussian belief: its mean is the weight, and its precision
accumulates what the samples say about it. The prediction sweep adds the variance of the
weights to the predicted variance of the layers, and one learning step is the posterior
update of every weight, read in closed form from the precisions that the update sweep
leaves on the layers.

:func:`resolve_synaptic_uncertainty_settings` states the rule and validates its
settings. :func:`synaptic_uncertainty_vectors` reads what one sample says about every
weight matrix, and :func:`vectorised_synaptic_uncertainty_update` advances the belief of
one weight matrix. :func:`synaptic_uncertainty_precision_gradients` gives the gradient
of the surprise of the observations through their predicted precision, which the
``precision_gradient`` setting adds to the step of the means.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from pyhgf.coupling import Coupling
from pyhgf.math import leave_one_out_sum
from pyhgf.typing.vectorised import LayerStack, VectorisedNetwork
from pyhgf.updates.vectorised.elements import (
    _EPS,
    _child_view,
    _edge_mask,
    _integrates_other_parents,
    _stack_slice,
    _volatile_coupling_moments,
    _weights_variance,
)
from pyhgf.updates.vectorised.learning.covariance import covariance_weight_vectors
from pyhgf.updates.vectorised.volatile.covariance import (
    predicted_factor,
    propagated_root,
)

#: Settings of the weight-belief rule and their defaults, as
#: ``learning_kwargs`` accepts them (see :func:`resolve_synaptic_uncertainty_settings`).
SYNAPTIC_UNCERTAINTY_DEFAULTS: dict = {
    "window": None,
    "prior_variance": 1.0,
    "prior_mean": 0.0,
    "learning_rate": 1.0,
    "precision_rate": 1.0,
    "precision_gradient": False,
}


class SynapticUncertaintySettings(NamedTuple):
    r"""Validated settings of the weight-belief rule.

    Built from a ``learning_kwargs`` dictionary by
    :func:`resolve_synaptic_uncertainty_settings`; every field is documented there.
    """

    window: float
    prior_variance: float
    prior_mean: float
    learning_rate: float
    precision_rate: float
    prior_precision: float
    precision_gradient: bool


def resolve_synaptic_uncertainty_settings(
    learning_kwargs: Optional[dict] = None,
) -> SynapticUncertaintySettings:
    r"""Validate the weight-belief rule's settings and fill in the defaults.

    Each weight carries a Gaussian belief
    :math:`W_{ab} \sim \mathcal{N}(\mu_{W_{ab}}, 1/\pi_{W_{ab}})`, independent of the
    other weights: ``weights_mean`` is its mean and
    :math:`\pi_{W_{ab}} = \pi_p + \Delta_{ab}` its precision, with :math:`\pi_p` the
    prior precision (``weights_precision_prior``) and :math:`\Delta_{ab}` the precision
    accumulated above it (``weights_precision_delta``).

    **Prediction.** A weight is a value parent of the child it predicts, with the
    coupled activation of the parent node as its coupling strength. With
    ``predict_precision``, the prediction sweep adds the variance of the weights to the
    predicted variance of every volatile layer,
    :math:`\sum_b \mathbb{E}[g(x_b)^2] / \pi_{W_{ab}}` (see
    :func:`~pyhgf.updates.vectorised.volatile.prediction.vectorised_layer_prediction`),
    so that the precision of a prediction carries the uncertainty of the weights, and
    the update sweep credits a layer with less evidence where the weights below it are
    uncertain.

    **What one sample says.** The data below a hidden unit :math:`a` act on it as a
    Gaussian message of precision :math:`\pi^y_a`, the evidence of the sample for the
    unit. With every weight and every parent uncertain, the sample constrains the
    prediction of the unit with the precision :math:`\hat{s}_a`, and the
    precision-weighted prediction error is :math:`e_a`:

    .. math::

        \hat{s}_a = \Big(\frac{1}{\pi^y_a} + \frac{1}{\hat{\pi}_a}\Big)^{-1}
            = \frac{\hat{\pi}_a\, \pi^y_a}{\hat{\pi}_a + \pi^y_a},
        \qquad e_a = \frac{\hat{\pi}_a}{\hat{\pi}_a + \pi^y_a}\, \pi_a\, \delta_a,

    with :math:`\delta_a = \mu_a - \hat{\mu}_a` the prediction error of the unit, so
    that :math:`\pi_a \delta_a` is the precision-weighted message that moved its mean.

    **The evidence.** :math:`\pi^y_a` is carried upward from the observed layer by a
    pass of its own, which reads the layers and writes nothing. The parent :math:`b`
    receives, from its children :math:`a`,

    .. math::

        \pi^y_b = A_b^2 \sum_a W_{ab}^2\, \pi^{\mathrm{eff}}_{a|b},
        \qquad
        \pi^{\mathrm{eff}}_{a|b} = \frac{\pi^y_a}{1 + \pi^y_a / \bar{\pi}_{a|b}},

    with :math:`A_b` the slope of the linear function that replaces the coupling
    function of the parent, and :math:`\bar{\pi}_{a|b}` the predicted precision of the
    child given this parent alone (:func:`pyhgf.math.relaxed_edge_factors`). A clamped
    continuous child is observed exactly and contributes
    :math:`\pi^{\mathrm{eff}}_{a|b} = \bar{\pi}_{a|b}`. A clamped binary child
    contributes its :math:`\hat{s}_a`, the curvature of its likelihood attenuated by
    the variance of its logit (:func:`synaptic_uncertainty_vectors`). The classes of a
    clamped categorical layer are coupled by the softmax, and the layer sends its parent
    the message of all of them together:

    .. math::

        \pi^y_b = A_b^2 \sum_a q_a \big( W_{ab} - \bar{W}_b \big)^2,
        \qquad
        q_a = \frac{\hat{p}_a}{1 + \hat{p}_a V_a},
        \qquad
        \bar{W}_b = \frac{\sum_a q_a W_{ab}}{\sum_a q_a},

    with :math:`\hat{p}` the predicted probabilities and :math:`V_a` the variance that
    the weights give the logit of class :math:`a`. This is
    :math:`A_b^2\, W_{\cdot b}^\top (I + F V)^{-1} F\, W_{\cdot b}`, with
    :math:`F = \operatorname{diag}(\hat{p}) - \hat{p} \hat{p}^\top` the Fisher
    information of the likelihood with respect to the logits and
    :math:`V = \operatorname{diag}(V_a)`. A parent that moves every logit by the same
    amount leaves the probabilities unchanged and receives no evidence.

    The recursion is the precision update of the
    posterior-step relaxation
    (:func:`~pyhgf.updates.vectorised.volatile.posterior.vectorised_posterior_update_precision_value_level`)
    with :math:`\pi^y_a` carried from one layer to the next in place of the difference
    :math:`\pi_a - \hat{\pi}_a` of the precisions that the update sweep leaves. Above
    a continuous observed layer whose posterior precisions are not clipped, the two are
    equal: :math:`\hat{s}_a = \hat{\pi}_a (1 - r_a)` and
    :math:`e_a = \hat{\pi}_a \delta_a`, with :math:`r_a = \hat{\pi}_a / \pi_a` the
    precision ratio. Above a categorical observed layer they differ: that layer enters
    the update sweep with a precision of one per unit, where the curvature of its
    likelihood is :math:`F`. The recursion also forms no
    difference of two precisions, so :math:`\hat{s}_a` keeps its relative accuracy
    where :math:`\pi^y_a` is below the rounding of :math:`\pi_a`.

    **What one sample says about a weight.** The posterior-step relaxation of the
    value-coupling edges (see
    :func:`~pyhgf.updates.vectorised.volatile.posterior.vectorised_posterior_update_precision_value_level`)
    conditions the child on one parent alone and integrates the others. For the weight
    :math:`W_{ab}`, the predicted variance of the child given this weight is its
    marginal predicted variance less the part that the weight explains,
    :math:`1/\bar{\pi}_{a|ab} = 1/\hat{\pi}_a - \hat{h}_b^2 / \pi_{W_{ab}}`, with
    :math:`\hat{h}_b = \mathbb{E}[g(x_b)]` the coupled activation that the prediction
    read. The relaxed precision and the relaxed gain of the edge then give the
    curvature and the gradient of the sample for this weight,

    .. math::

        H_{ab} = \hat{h}_b^2\, \frac{\bar{\pi}_{a|ab}\, \pi^y_a}
            {\bar{\pi}_{a|ab} + \pi^y_a}
            = \frac{\hat{s}_a\, \hat{h}_b^2}{1 - k_{ab}},
        \qquad
        G_{ab} = \hat{h}_b\, \frac{\bar{\pi}_{a|ab}\, \pi_a}
            {\bar{\pi}_{a|ab} + \pi^y_a}\, \delta_a
            = \frac{e_a\, \hat{h}_b}{1 - k_{ab}},
        \qquad
        k_{ab} = \frac{\hat{s}_a\, \hat{h}_b^2}{\pi_{W_{ab}}},

    with :math:`k_{ab}`, between 0 and 1, the share of the variance between the
    prediction and the message that the weight explains.

    **The step.** The precision forgets a fraction :math:`1/N` of what it holds above
    the prior, with :math:`N` the ``window``, and receives the curvature of the
    samples :math:`t` of the step. The mean then moves by the gradient of the samples
    and by a reversion towards the prior mean :math:`\mu_p`, both divided by the
    updated precision:

    .. math::

        \pi'_{W_{ab}} &= \pi_{W_{ab}} + \rho \Big( \sum_t H_{ab,t}
            - \frac{\pi_{W_{ab}} - \pi_p}{N} \Big), \\
        \mu'_{W_{ab}} &= \mu_{W_{ab}} + \frac{1}{\pi'_{W_{ab}}} \Big(
            \alpha \sum_t G_{ab,t}
            + \frac{\pi_p}{N} \big(\mu_p - \mu_{W_{ab}}\big) \Big),

    with :math:`\alpha` the ``learning_rate`` and :math:`\rho` the ``precision_rate``.
    With :math:`\alpha = \rho = 1` and one sample, the step without forgetting is
    :math:`\mu'_{W_{ab}} = \mu_{W_{ab}} + e_a \hat{h}_b / \pi_{W_{ab}}`. For a clamped
    continuous child predicted from known parents, both moments are those of the exact
    marginal posterior of the weight given the sample. With several samples in a step,
    each is read from the belief before the step and the sums treat them as
    independent. The precision under a constant curvature :math:`\bar{H}` tends to
    :math:`\pi_p + N \bar{H}`, whatever :math:`\rho`.

    With :math:`\alpha = \rho = 1`, the step minimises the free energy of metaplasticity
    from synaptic uncertainty (Eq. 9 of [1]_) for a cost that is quadratic in the
    weights. The update of the precision is Eq. 10 of [1]_ written for the precision
    instead of the standard deviation, without the small-step expansion; the update of
    the mean is Eq. 11 of [1]_ with the updated precision in place of the precision
    before the step. [1]_ takes the gradient and the curvature as expectations over
    sampled weights, which are those of the expected cost. :math:`G_{ab}` and
    :math:`H_{ab}` are read at the means of the weights instead: the uncertainty of the
    weights enters them through the predicted precisions of the layers, which weight
    the prediction errors. The expected cost also depends on the means of the weights
    through the variance that the uncertain weights give the observations, and neither
    :math:`G_{ab}` nor :math:`H_{ab}` holds that dependence.

    **The gradient through the predicted precision.** An observed continuous unit
    :math:`k` is predicted with the mean :math:`\hat{\mu}_k` and the marginal precision
    :math:`\hat{s}_k`, and the surprise of its observation is
    :math:`\tfrac12 (\hat{s}_k \delta_k^2 - \log \hat{s}_k)` up to a constant.
    :math:`G_{ab}` follows this surprise through :math:`\hat{\mu}_k`. The predicted
    precision depends on the means of the weights as well: on those of the weights of
    the observed layer through the variance that its parents propagate, and on those of
    the weights above through the predicted beliefs of the parents. With
    ``precision_gradient``, the step of the mean reads :math:`G_{ab,t} - P_{ab,t}` in
    place of :math:`G_{ab,t}`, with

    .. math::

        P_{ab} = \frac12 \sum_k \Big( \delta_k^2 - \frac{1}{\hat{s}_k} \Big)
            \frac{\partial \hat{s}_k}{\partial \mu_{W_{ab}}}

    the gradient of the surprise through the predicted precision, taken by automatic
    differentiation of the prediction sweep
    (:func:`synaptic_uncertainty_precision_gradients`). Where the squared prediction
    error of an observed unit is below its predicted variance, the term moves the means
    towards a more precise prediction, in which the observations depend less on the
    weights and the parents whose beliefs are uncertain; above it, towards a less
    precise one. It is available for online learning with a continuous observed layer.

    Without ``predict_precision`` the sweeps carry no variance for the weights, and
    every weight is updated as if the others were known (:math:`k_{ab} = 0`).

    **With a covariance per layer.** With ``layer_covariance``
    (:class:`pyhgf.model.DeepNetwork`), the sample constrains the predictions of the
    units of a layer together, with the precision matrix
    :math:`S_a = (\hat{\Sigma}_a + \Lambda_a^{-1})^{-1}` and the precision-weighted
    prediction error :math:`e_a = (I + \Lambda_a \hat{\Sigma}_a)^{-1} \nu_a` of
    :func:`~pyhgf.updates.vectorised.learning.covariance.covariance_weight_vectors`.
    The relaxed update of one weight, with the others integrated, then keeps the form
    above, with :math:`\hat{s}_a` the diagonal of :math:`S_a`. The variance of the
    weights adds to the predicted variance of each unit and not to the covariances,
    since the weights are independent. With ``precision_gradient``, the surprise is that
    of all the observed units together, :math:`\tfrac12 (\delta^\top
    \hat{\Sigma}_0^{-1} \delta + \log \det \hat{\Sigma}_0)`, with
    :math:`\hat{\Sigma}_0` their predicted covariance.

    Parameters
    ----------
    learning_kwargs :
        The settings, as ``DeepNetwork.fit(learning_kwargs=...)`` takes them.
        Recognised keys, with the defaults of :data:`SYNAPTIC_UNCERTAINTY_DEFAULTS`:

        ``window``
            The memory window :math:`N`, in learning steps. The precision above the
            prior decays at rate :math:`1/N`, so the evidence of samples older than
            about :math:`N` steps no longer protects a weight. Required, at least 1,
            or ``float("inf")`` for a belief that never forgets.
        ``prior_variance``
            Variance of the prior belief of every weight, :math:`1/\pi_p`, positive.
            It is also the variance of every weight before the first sample, which
            the prediction sweep adds to the predicted variance of the layers.
        ``prior_mean``
            Mean :math:`\mu_p` that the weights revert towards.
        ``learning_rate``
            Multiplier :math:`\alpha` on the gradient of the samples in the update of
            the mean, positive. It does not scale the reversion. With 1 (default)
            the mean moves to the mean of the updated belief.
        ``precision_rate``
            Multiplier :math:`\rho` on the change of the precision, forgetting
            included, positive and at most ``window``. It divides the time over which
            the precision reaches :math:`\pi_p + N \bar{H}` and leaves that value
            unchanged, as the learning rate of the standard deviation does in [1]_.
        ``precision_gradient``
            Whether the step of the mean also descends the surprise of the observations
            through their predicted precision (:math:`P_{ab}` above). ``False`` by
            default.

    Returns
    -------
    SynapticUncertaintySettings
        The validated settings, with the prior precision precomputed.

    Raises
    ------
    ValueError
        If a key is unrecognised, ``window`` is missing or below 1, a positive
        quantity is not positive, or ``precision_rate`` exceeds ``window``.

    References
    ----------
    .. [1] Bonnet, D., Cottart, K., Hirtzlin, T., Januel, T., Dalgaty, T., Vianello,
       E., & Querlioz, D. (2025). Bayesian continual learning and forgetting in neural
       networks. Nature Communications, 16, 9614. doi:10.1038/s41467-025-64601-w
    """
    settings = dict(SYNAPTIC_UNCERTAINTY_DEFAULTS)
    given = dict(learning_kwargs or {})
    unknown = sorted(set(given) - set(SYNAPTIC_UNCERTAINTY_DEFAULTS))
    if unknown:
        raise ValueError(
            "Unknown learning_kwargs for learning_kind="
            f"'synaptic_uncertainty': {unknown}. "
            f"Expected a subset of {sorted(SYNAPTIC_UNCERTAINTY_DEFAULTS)}."
        )
    settings.update(given)

    if settings["window"] is None:
        raise ValueError(
            "learning_kind='synaptic_uncertainty' requires "
            "learning_kwargs={'window': N, ...}: "
            "the memory window has no default, since it sets how long "
            "the evidence of a sample is remembered."
        )
    window = float(settings["window"])
    if not window >= 1:
        raise ValueError(f"window must be at least 1, got {window}.")
    prior_variance = float(settings["prior_variance"])
    if not (prior_variance > 0 and math.isfinite(prior_variance)):
        raise ValueError(
            f"prior_variance must be positive and finite, got {prior_variance}."
        )
    learning_rate = float(settings["learning_rate"])
    if not learning_rate > 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
    precision_rate = float(settings["precision_rate"])
    if not 0 < precision_rate <= window:
        raise ValueError(
            "precision_rate must be positive and at most window "
            f"({window}), got {precision_rate}."
        )
    return SynapticUncertaintySettings(
        window=window,
        prior_variance=prior_variance,
        prior_mean=float(settings["prior_mean"]),
        learning_rate=learning_rate,
        precision_rate=precision_rate,
        prior_precision=1.0 / prior_variance,
        precision_gradient=bool(settings["precision_gradient"]),
    )


def synaptic_uncertainty_vectors(network: VectorisedNetwork) -> tuple:
    r"""Return what one sample says about every weight matrix, as vectors.

    Must run after the update sweep. For the weights of element :math:`i`, predicting
    child :math:`a` (element :math:`i - 1`) from parent :math:`b` (element :math:`i`),
    returns ``(e, s, h)``: the precision-weighted prediction error :math:`e_a` of
    every child, the precision :math:`\hat{s}_a` with which the sample constrains its
    prediction, and the coupled activations :math:`\hat{h}_b` of the parents (see
    :func:`resolve_synaptic_uncertainty_settings`).

    :math:`\hat{h}` holds the coupled activations that the prediction of the child
    read, and one for the constant input: with :math:`g` replaced by a linear function
    under the predicted belief of each parent
    (:meth:`pyhgf.coupling.Coupling.linearise`), its value :math:`g(\hat{\mu}_b)` or,
    with the exact coupling moments, :math:`\mathbb{E}[g(x_b)]`. The other vectors
    depend on the child:

    - a hidden child contributes :math:`\hat{s}_a = \hat{\pi}_a \pi^y_a /
      (\hat{\pi}_a + \pi^y_a)` and :math:`e_a = \hat{\pi}_a \pi_a \delta_a /
      (\hat{\pi}_a + \pi^y_a)`, with :math:`\pi^y_a` the evidence of the sample for
      the unit;
    - a clamped continuous child is observed exactly, so :math:`\hat{s}_a` is the
      marginal predicted precision of the unit, :math:`(1 / \hat{\pi}_a + V_a)^{-1}`,
      and :math:`e_a = \hat{s}_a \delta_a`. A clamped layer keeps its expected
      precision :math:`\hat{\pi}_a` without the variance of its parents, so
      :math:`V_a = \sum_b (W_{ab} A_b)^2 / \hat{\pi}_b`, with :math:`A_b` the slope
      of the linear function, is added here when the prediction step propagates the
      variance of the parents (``feedforward_uncertainty`` and ``predict_precision``);
    - a clamped binary or categorical child has no predicted variance for its logits.
      Its likelihood acts on the logit of unit :math:`a` as a message of precision
      :math:`\hat{p}_a (1 - \hat{p}_a)`, the diagonal of the Fisher information at the
      predicted probabilities :math:`\hat{p}`, and the variance of the logit is that
      of the weights, :math:`V_a = \sum_b \mathbb{E}[g(x_b)^2] / \pi_{W_{ab}}`, so
      that :math:`\hat{s}_a = \hat{p}_a (1 - \hat{p}_a) / (1 + \hat{p}_a (1 -
      \hat{p}_a) V_a)` and :math:`e_a = \delta_a / (1 + \hat{p}_a (1 - \hat{p}_a)
      V_a)`. Without ``predict_precision``, :math:`V_a = 0`.

    The evidence :math:`\pi^y` of every layer is formed on the way up, from that of
    the layer below (the recursion of :func:`resolve_synaptic_uncertainty_settings`):
    the precisions that the update sweep wrote are read for the gradient only
    (:math:`\pi_a \delta_a`). The layer above a clamped categorical layer receives the
    message of the coupled classes, which is not the sum over the classes of
    :math:`A_b^2 W_{ab}^2 \hat{s}_a`: :math:`\hat{s}_a` is the precision for the logit
    of one class with the other logits known, and serves the weights of that class. A
    bottom layer that is not clamped starts the recursion
    from :math:`\pi_a - \hat{\pi}_a`. With ``mean_field_updates``, the update sweep
    sends canonical messages in place of the relaxed ones, and every hidden child
    takes :math:`\pi^y_a = \pi_a - \hat{\pi}_a` from it.

    With ``layer_covariance``, :math:`e` and :math:`\hat{h}` are those of
    :func:`~pyhgf.updates.vectorised.learning.covariance.covariance_weight_vectors`,
    and :math:`\hat{s}` is the diagonal of its precision matrix :math:`S_a`.

    Non-finite entries are set to zero.

    Parameters
    ----------
    network :
        The network after the update sweep on one sample.

    Returns
    -------
    tuple
        One ``(e, s, h)`` per element, ``None`` for the bottom element: :math:`e` and
        :math:`\hat{s}` of shape ``(n_child,)``, :math:`\hat{h}` of the length of a
        row of ``weights_mean``. A ``LayerStack`` carries a leading slice axis on all
        three.
    """
    if network.layer_covariance:
        # The weights are independent under their belief: each reads the diagonal of the
        # precision matrix of the prediction.
        return tuple(
            None if v is None else (v[0], jnp.sum(v[1] ** 2, axis=-2), v[2])
            for v in covariance_weight_vectors(network)
        )
    coupling_moments = _volatile_coupling_moments(network)
    propagates = network.feedforward_uncertainty and network.predict_precision

    def vectors(
        parent_state,
        child_state,
        weights,
        variance,
        coupling_fn,
        has_constant,
        child_kind,
        child_is_input_layer,
        evidence,
    ):
        # Returns the vectors of one weight matrix and the evidence of its parents.
        h, slope, residual = Coupling.from_callable(coupling_fn).linearise(
            parent_state.expected_mean,
            1.0 / parent_state.expected_precision,
            coupling_moments,
        )
        n_parents = h.shape[-1]
        matrix = weights[:, :n_parents]
        # Variance that each parent propagates through its coupling function.
        propagated = slope**2 / parent_state.expected_precision
        error = child_state.mean - child_state.expected_mean
        # Predicted variance of the child given one parent alone, per edge.
        given_parent = (1.0 / child_state.conditional_expected_precision)[:, None]
        if _integrates_other_parents(
            child_kind, network.feedforward_uncertainty, network.predict_precision
        ):
            given_parent = given_parent + leave_one_out_sum(
                matrix**2 * propagated[None, :]
            )
        if child_kind in ("binary", "categorical"):
            curvature = child_state.expected_mean * (1.0 - child_state.expected_mean)
            logit_variance = jnp.zeros_like(error)
            if variance is not None:
                second_moment = h**2
                if propagates:
                    second_moment = second_moment + propagated + residual
                logit_variance = jnp.matmul(variance[:, :n_parents], second_moment)
                if has_constant:
                    logit_variance = logit_variance + variance[:, -1]
            attenuation = 1.0 / (1.0 + curvature * logit_variance)
            e, s = error * attenuation, curvature * attenuation
            received = jnp.matmul(s, matrix**2)
            if child_kind == "categorical":
                # The softmax couples the classes: the evidence of a parent is the
                # variance of its weights across the classes, written as a sum of
                # squares so that no difference of two precisions is formed.
                q = child_state.expected_mean / (
                    1.0 + child_state.expected_mean * logit_variance
                )
                class_mean = jnp.matmul(q, matrix) / jnp.maximum(jnp.sum(q), _EPS)
                received = jnp.matmul(q, (matrix - class_mean[None, :]) ** 2)
        elif child_is_input_layer:
            predicted_variance = 1.0 / child_state.expected_precision
            if _integrates_other_parents(
                child_kind, network.feedforward_uncertainty, network.predict_precision
            ):
                predicted_variance = predicted_variance + jnp.matmul(
                    matrix**2, propagated
                )
            s = 1.0 / predicted_variance
            e = s * error
            received = jnp.sum(matrix**2 / given_parent, axis=0)
        else:
            expected = child_state.expected_precision
            if network.mean_field_updates:
                # The canonical messages of the update sweep carry their own evidence.
                evidence = child_state.precision - expected
            evidence = jnp.maximum(evidence, 0.0)
            softening = expected / jnp.maximum(expected + evidence, _EPS)
            s = evidence * softening
            e = child_state.precision * error * softening
            edge_precision = evidence[:, None] / (
                1.0 + evidence[:, None] * given_parent
            )
            received = jnp.sum(matrix**2 * edge_precision, axis=0)
        above = slope**2 * received
        if has_constant:
            h = jnp.append(h, 1.0)
        return tuple(jnp.where(jnp.isfinite(a), a, 0.0) for a in (e, s, h)), jnp.where(
            jnp.isfinite(above), above, 0.0
        )

    elements = network.layers
    out: list = [None]
    # Read only when the bottom layer is not clamped.
    evidence = elements[0].state.precision - elements[0].state.expected_precision
    for i in range(1, len(elements)):
        parent = elements[i]
        child_state, child_kind, child_is_input_layer = _child_view(elements[i - 1])
        variance = _weights_variance(parent) if network.predict_precision else None
        if not isinstance(parent, LayerStack):
            matrix_vectors, evidence = vectors(
                parent.state,
                child_state,
                parent.weights_mean,
                variance,
                parent.coupling_fn,
                parent.add_constant_input,
                child_kind,
                child_is_input_layer,
                evidence,
            )
            out.append(matrix_vectors)
            continue
        # The child of slice 0 is the element below the stack, with its own kind;
        # the child of slice k > 0 is slice k - 1, a hidden layer, whose evidence
        # the slice below it has just formed.
        first_state, _, first_weights = _stack_slice(parent, 0)
        first, evidence = vectors(
            first_state,
            child_state,
            first_weights,
            None if variance is None else variance[0],
            parent.coupling_fn,
            parent.add_constant_input,
            child_kind,
            child_is_input_layer,
            evidence,
        )

        def slice_vectors(evidence, slice_data, parent=parent):
            above, below, weights = slice_data
            slice_out, evidence = vectors(
                above,
                below,
                weights,
                None,
                parent.coupling_fn,
                parent.add_constant_input,
                "volatile",
                False,
                evidence,
            )
            return evidence, slice_out

        evidence, rest = jax.lax.scan(
            slice_vectors,
            evidence,
            (
                jax.tree_util.tree_map(lambda x: x[1:], parent.state),
                jax.tree_util.tree_map(lambda x: x[:-1], parent.state),
                parent.weights_mean[1:],
            ),
        )
        out.append(
            tuple(
                jnp.concatenate([f[None, ...], r], axis=0) for f, r in zip(first, rest)
            )
        )
    return tuple(out)


def synaptic_uncertainty_precision_gradients(
    network: VectorisedNetwork, predict: Callable
) -> tuple:
    r"""Gradient of the surprise of the observations through their predicted precision.

    For every weight matrix, returns :math:`P_{ab} = \tfrac12 \sum_k (\delta_k^2 -
    1 / \hat{s}_k)\, \partial \hat{s}_k / \partial \mu_{W_{ab}}`, with :math:`\delta_k`
    the prediction error of the observed unit :math:`k` and :math:`\hat{s}_k` its
    marginal predicted precision (see :func:`resolve_synaptic_uncertainty_settings`).
    The prediction errors are held fixed: the gradient follows the predicted precision
    only, by automatic differentiation of the prediction sweep. The marginal predicted
    precision is the one :func:`synaptic_uncertainty_vectors` gives a clamped
    continuous child. With ``layer_covariance``, the surprise is that of the observed
    units under their predicted covariance matrix.

    Parameters
    ----------
    network :
        The network after the update sweep on one sample.
    predict :
        A function of the tuple of the weight matrices of every element above the
        observed layer, which returns the network after the prediction sweep of the
        same sample with these weights.

    Returns
    -------
    tuple
        One gradient per element, shape of its ``weights_mean``, ``None`` for the
        observed (bottom) layer. Non-finite entries are set to zero.

    Raises
    ------
    NotImplementedError
        If the observed layer is not continuous.
    """
    elements = network.layers
    if elements[0].kind not in ("volatile", "continuous"):
        raise NotImplementedError(
            "precision_gradient needs a continuous observed layer, got "
            f"{elements[0].kind!r}."
        )
    error = elements[0].state.mean - elements[0].state.expected_mean
    coupling_moments = _volatile_coupling_moments(network)
    integrates = _integrates_other_parents(
        elements[0].kind, network.feedforward_uncertainty, network.predict_precision
    )

    def surprise(weights):
        predicted = predict(weights).layers
        variance = 1.0 / predicted[0].state.expected_precision
        if integrates:
            # The observed layer keeps its expected precision without the variance
            # of its parents, as in synaptic_uncertainty_vectors.
            above = predicted[1]
            if isinstance(above, LayerStack):
                parent, _, matrix = _stack_slice(above, 0)
            else:
                parent, matrix = above.state, above.weights_mean
            _, slope, residual = Coupling.from_callable(above.coupling_fn).linearise(
                parent.expected_mean,
                1.0 / parent.expected_precision,
                coupling_moments,
            )
            if network.layer_covariance:
                # The observed units are correlated: the surprise of all of them, from
                # the square root of their predicted covariance.
                factor = predicted_factor(
                    predicted[0].state.conditional_expected_precision,
                    propagated_root(
                        parent,
                        matrix[:, : slope.shape[-1]],
                        slope,
                        residual if coupling_moments == "exact" else None,
                    ),
                )
                scaled = solve_triangular(factor, error, lower=True)
                return 0.5 * jnp.sum(scaled**2) + jnp.sum(
                    jnp.log(jnp.abs(jnp.diagonal(factor)))
                )
            variance = variance + jnp.matmul(
                matrix[:, : slope.shape[-1]] ** 2, slope**2 / parent.expected_precision
            )
        return 0.5 * jnp.sum(error**2 / variance + jnp.log(variance))

    gradients = jax.grad(surprise)(tuple(elem.weights_mean for elem in elements[1:]))
    return (None,) + tuple(
        None if g is None else jnp.where(jnp.isfinite(g), g, 0.0) for g in gradients
    )


def vectorised_synaptic_uncertainty_update(
    weights: jnp.ndarray,
    precision_delta: jnp.ndarray,
    vectors: tuple,
    sample_weights: jnp.ndarray,
    settings: SynapticUncertaintySettings,
    leave_one_out: bool = True,
    precision_gradient: Optional[jnp.ndarray] = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""One weight matrix's belief update: new mean, new accumulated precision.

    The rule is stated in :func:`resolve_synaptic_uncertainty_settings`. A
    ``LayerStack`` carries a leading slice axis on every operand, after the batch axis
    of the vectors.

    Parameters
    ----------
    weights :
        The belief means, i.e. the element's ``weights_mean``.
    precision_delta :
        The accumulated precision above the prior, same shape.
    vectors :
        The vectors ``(e, s, h)`` of :func:`synaptic_uncertainty_vectors`, each with a
        leading batch axis.
    sample_weights :
        The weight of every sample in the sums over the samples, shape ``(batch,)``:
        one for a sample that counts as one observation, zero for a sample that
        carries none.
    settings :
        The resolved settings.
    leave_one_out :
        Whether the predicted precisions that the vectors were read from carry the
        variance of the weights. With ``True`` (default), the variance that each
        weight explains is taken out of the predicted variance of its child
        (:math:`k_{ab}` above); with ``False``, :math:`k_{ab} = 0`.
    precision_gradient :
        The gradient of the surprise of the observations through their predicted
        precision (:math:`P_{ab}` above), summed over the samples of the step, shape
        of ``weights``. ``None`` leaves it out of the step of the mean.

    Returns
    -------
    tuple of jnp.ndarray
        The updated weights and the updated accumulated precision.
    """
    e, s, h = vectors
    prior_precision = settings.prior_precision
    gradient = e[..., :, None] * h[..., None, :]
    curvature = s[..., :, None] * (h**2)[..., None, :]
    if leave_one_out:
        # Share of the variance between the prediction and the message that each
        # weight explains. It reaches one only for a weight that carries all of that
        # variance, which the bound keeps finite.
        share = curvature / jnp.maximum(precision_delta + prior_precision, _EPS)
        scale = 1.0 / (1.0 - jnp.clip(share, 0.0, 1.0 - 1e-6))
        gradient, curvature = gradient * scale, curvature * scale
    gradient = jnp.tensordot(sample_weights, gradient, axes=(0, 0))
    curvature = jnp.tensordot(sample_weights, curvature, axes=(0, 0))
    if precision_gradient is not None:
        gradient = gradient - precision_gradient

    new_delta = precision_delta + settings.precision_rate * (
        curvature - precision_delta / settings.window
    )
    reversion = (prior_precision / settings.window) * (settings.prior_mean - weights)
    update = (settings.learning_rate * gradient + reversion) / jnp.maximum(
        new_delta + prior_precision, _EPS
    )
    return weights + update, new_delta


def _apply_synaptic_uncertainty_updates(
    network: VectorisedNetwork,
    vectors: tuple,
    sample_weights: jnp.ndarray,
    settings: SynapticUncertaintySettings,
    precision_gradients: Optional[tuple] = None,
) -> VectorisedNetwork:
    r"""Advance every weight belief one step, mean and precision together.

    The rule takes its own step (see :func:`resolve_synaptic_uncertainty_settings`):
    both the mean (``weights_mean``) and the accumulated precision
    (``weights_precision_delta``) are written back to the element that carries them.
    In a one-to-one element, only the diagonal beliefs move.

    Parameters
    ----------
    network :
        The network whose beliefs are advanced.
    vectors :
        One ``(e, s, h)`` per element, each with a leading batch axis, ``None`` for
        the bottom element (see :func:`synaptic_uncertainty_vectors`).
    sample_weights :
        The weight of every sample in the sums over the samples, shape ``(batch,)``.
    settings :
        The resolved settings of the rule.
    precision_gradients :
        One gradient per element, as
        :func:`synaptic_uncertainty_precision_gradients` returns them, summed over
        the samples of the step. ``None`` leaves them out.

    Returns
    -------
    VectorisedNetwork
        The network with updated weights and precisions.

    Raises
    ------
    ValueError
        If an element holding weights carries no belief, which means the
        install step was skipped.
    """
    elements = list(network.layers)
    for i, elem in enumerate(elements):
        if elem.weights_mean is None or vectors[i] is None:
            continue
        if elem.weights_precision_delta is None:
            raise ValueError(
                f"layers[{i}] holds weights but no weight belief. Install one "
                "with install_weight_belief(), or let "
                "learning_kind='synaptic_uncertainty' install it."
            )
        mask = _edge_mask(elem)
        new_weights, new_delta = vectorised_synaptic_uncertainty_update(
            elem.weights_mean,
            elem.weights_precision_delta,
            vectors[i],
            sample_weights,
            settings,
            leave_one_out=network.predict_precision,
            precision_gradient=(
                None if precision_gradients is None else precision_gradients[i]
            ),
        )
        if mask is not None:
            # The reversion towards the prior mean moves every weight whatever its
            # gradient, so the masked weights and precisions keep their values.
            new_weights = jnp.where(mask, new_weights, elem.weights_mean)
            new_delta = jnp.where(mask, new_delta, elem.weights_precision_delta)
        elements[i] = dataclasses.replace(
            elem,
            weights_mean=new_weights,
            weights_precision_delta=new_delta,
        )
    return dataclasses.replace(network, layers=tuple(elements))
