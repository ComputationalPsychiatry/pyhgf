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
one weight matrix.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp

from pyhgf.coupling import Coupling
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

#: Settings of the weight-belief rule and their defaults, as
#: ``learning_kwargs`` accepts them (see :func:`resolve_synaptic_uncertainty_settings`).
SYNAPTIC_UNCERTAINTY_DEFAULTS: dict = {
    "window": None,
    "prior_variance": 1.0,
    "prior_mean": 0.0,
    "learning_rate": 1.0,
    "precision_rate": 1.0,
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
    Gaussian message of precision :math:`\pi^y_a = \pi_a - \hat{\pi}_a`. With every
    weight and every parent uncertain, the sample constrains the prediction of the
    unit with the precision :math:`\hat{s}_a`, and the precision-weighted prediction
    error is :math:`e_a`:

    .. math::

        \hat{s}_a = \Big(\frac{1}{\pi^y_a} + \frac{1}{\hat{\pi}_a}\Big)^{-1}
            = \hat{\pi}_a\, (1 - r_a),
        \qquad e_a = \hat{\pi}_a\, \delta_a,
        \qquad r_a = \frac{\hat{\pi}_a}{\pi_a},

    with :math:`\delta_a = \mu_a - \hat{\mu}_a` the prediction error of the unit and
    :math:`r_a` its precision ratio. :func:`synaptic_uncertainty_vectors` gives both
    for a clamped layer. The posterior-step relaxation of the value-coupling edges
    (see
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
    before the step. The gradient and the curvature, which [1]_ estimates as
    expectations over sampled weights, are here the moments above: the uncertainty of
    the weights enters them through the predicted precisions of the layers.

    Without ``predict_precision`` the sweeps carry no variance for the weights, and
    every weight is updated as if the others were known (:math:`k_{ab} = 0`).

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

    - a hidden child contributes :math:`\hat{s}_a = \hat{\pi}_a (1 - \hat{\pi}_a /
      \pi_a)` and :math:`e_a = \hat{\pi}_a \delta_a`;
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
    ):
        h, slope, residual = Coupling.from_callable(coupling_fn).linearise(
            parent_state.expected_mean,
            1.0 / parent_state.expected_precision,
            coupling_moments,
        )
        n_parents = h.shape[-1]
        # Variance that each parent propagates through its coupling function.
        propagated = slope**2 / parent_state.expected_precision
        error = child_state.mean - child_state.expected_mean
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
        elif child_is_input_layer:
            predicted_variance = 1.0 / child_state.expected_precision
            if _integrates_other_parents(
                child_kind, network.feedforward_uncertainty, network.predict_precision
            ):
                predicted_variance = predicted_variance + jnp.matmul(
                    weights[:, :n_parents] ** 2, propagated
                )
            s = 1.0 / predicted_variance
            e = s * error
        else:
            expected = child_state.expected_precision
            s = jnp.maximum(
                expected * (1.0 - expected / jnp.maximum(child_state.precision, _EPS)),
                0.0,
            )
            e = expected * error
        if has_constant:
            h = jnp.append(h, 1.0)
        return tuple(jnp.where(jnp.isfinite(a), a, 0.0) for a in (e, s, h))

    elements = network.layers
    out: list = [None]
    for i in range(1, len(elements)):
        parent = elements[i]
        child_state, child_kind, child_is_input_layer = _child_view(elements[i - 1])
        variance = _weights_variance(parent) if network.predict_precision else None
        if not isinstance(parent, LayerStack):
            out.append(
                vectors(
                    parent.state,
                    child_state,
                    parent.weights_mean,
                    variance,
                    parent.coupling_fn,
                    parent.add_constant_input,
                    child_kind,
                    child_is_input_layer,
                )
            )
            continue
        # The child of slice 0 is the element below the stack, with its own kind;
        # the child of slice k > 0 is slice k - 1, a hidden layer. Every slice reads
        # its own states only, so the slices above the first are mapped together.
        first_state, _, first_weights = _stack_slice(parent, 0)
        first = vectors(
            first_state,
            child_state,
            first_weights,
            None if variance is None else variance[0],
            parent.coupling_fn,
            parent.add_constant_input,
            child_kind,
            child_is_input_layer,
        )
        rest = jax.vmap(
            lambda above, below, weights: vectors(
                above,
                below,
                weights,
                None,
                parent.coupling_fn,
                parent.add_constant_input,
                "volatile",
                False,
            )
        )(
            jax.tree_util.tree_map(lambda x: x[1:], parent.state),
            jax.tree_util.tree_map(lambda x: x[:-1], parent.state),
            parent.weights_mean[1:],
        )
        out.append(
            tuple(
                jnp.concatenate([f[None, ...], r], axis=0) for f, r in zip(first, rest)
            )
        )
    return tuple(out)


def vectorised_synaptic_uncertainty_update(
    weights: jnp.ndarray,
    precision_delta: jnp.ndarray,
    vectors: tuple,
    sample_weights: jnp.ndarray,
    settings: SynapticUncertaintySettings,
    leave_one_out: bool = True,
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
