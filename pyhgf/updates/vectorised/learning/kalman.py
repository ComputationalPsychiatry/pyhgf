# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

r"""The Kalman weight belief of ``learning_kind="kalman"``.

Every weight matrix carries a Gaussian belief whose precision is the Kronecker product
of an output factor and an input factor, and a learning step is the Bayesian update of
that belief by the samples of the step: a Kalman filter on the weights. The step has no
step size and no damping. Its length is set by the precisions the update sweep leaves on
the layers and by the precision the belief has accumulated; a trust region can bound it.

:func:`resolve_kalman_settings` states the rule and validates its settings.
:func:`kalman_increment_vectors` reads what one sample says about every weight matrix,
:func:`kalman_projection` updates the two factors, and :func:`vectorised_kalman_update`
advances every weight belief of a network.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import jax.scipy.linalg

from pyhgf.coupling import Coupling
from pyhgf.typing.vectorised import LayerStack, VectorisedNetwork
from pyhgf.updates.vectorised.elements import (
    _EPS,
    _child_view,
    _integrates_other_parents,
    _map_stack_slices,
    _volatile_coupling_moments,
)

#: The learning kind of the Kalman weight belief (see :func:`resolve_kalman_settings`).
KALMAN_KIND: str = "kalman"

#: Settings of the Kalman weight belief and their defaults, as ``learning_kwargs``
#: accepts them (see :func:`resolve_kalman_settings`).
KALMAN_DEFAULTS: dict = {
    "memory": 3.0,
    "prior_precision": 0.1,
    "iterations": 2,
    "curvature": "fisher",
    "trust_region": 1e-3,
}

#: The accepted values of the ``curvature`` setting.
KALMAN_CURVATURES: tuple = ("fisher", "bound")


class KalmanSettings(NamedTuple):
    r"""Validated settings of the Kalman weight belief.

    Built from a ``learning_kwargs`` dictionary by :func:`resolve_kalman_settings`;
    every field is documented there.
    """

    memory: float
    prior_precision: Optional[float]
    iterations: int
    curvature: str
    trust_region: Optional[float]


def resolve_kalman_settings(learning_kwargs: Optional[dict] = None) -> KalmanSettings:
    r"""Validate the settings of the Kalman weight belief.

    The weights :math:`W` predicting layer :math:`a` from layer :math:`b` carry the
    belief :math:`\operatorname{vec}(W) \sim \mathcal{N}(\operatorname{vec}(\mu_W),
    (\Omega \otimes \Gamma)^{-1})`: ``weights_mean`` is its mean, the output factor
    :math:`\Omega` (``weights_output_factor``, over the units of :math:`a`) and the
    input factor :math:`\Gamma` (``weights_input_factor``, over the units of
    :math:`b` and the constant input) its precision.

    **What one sample says.** The data below a hidden unit :math:`a` act on it as a
    Gaussian message of precision :math:`\pi^y_a = \pi_a - \hat{\pi}_a`. The weights
    predict the unit from the parents, which are not observed when the prediction is
    made, so the variance between the prediction and the message is the marginal
    predicted variance :math:`1 / \hat{\pi}_a` of the unit, and the sample constrains
    the prediction with the precision

    .. math::

        \hat{s}_a = \Big(\frac{1}{\pi^y_a} + \frac{1}{\hat{\pi}_a}\Big)^{-1}
            = \hat{\pi}_a\, (1 - r_a),
        \qquad r_a = \frac{\hat{\pi}_a}{\pi_a},

    with :math:`r_a` the precision ratio of the unit. The distance from the
    prediction to the message, weighted by this precision, is the precision-weighted
    prediction error :math:`e_a = \hat{\pi}_a \delta_a`. With :math:`\hat{h}` the
    coupled activations of the parents that the prediction read (their expected
    value under the predicted beliefs of the parents, and one for the constant
    input), one sample has the energy

    .. math::

        I(W) = \tfrac12 \sum_a \hat{s}_a \big(z_a - \mathbf{w}_a^\top \hat{h}\big)^2,
        \qquad
        -\frac{\partial I}{\partial \mathbf{w}_a} = e_a\, \hat{h},
        \qquad
        \frac{\partial^2 I}{\partial \mathbf{w}_a\, \partial \mathbf{w}_a^\top}
            = \hat{s}_a\, \hat{h} \hat{h}^\top,

    with :math:`\mathbf{w}_a` the row of :math:`W` into unit :math:`a` and
    :math:`z_a` the location of the message. For a chain of linear layers with one
    unit each, the two derivatives are the gradient and the Gauss-Newton matrix of
    the logarithm of the likelihood of the observations given the predictors, with
    its variance held at the current weights. :func:`kalman_increment_vectors` gives
    the vectors of a clamped layer.

    **The factors.** Before any sample the belief is one independent Gaussian per
    weight, :math:`\Omega = I` and :math:`\Gamma = \pi_p I`, with the prior precision
    :math:`\pi_p`. A step forgets a fraction :math:`1/N` of the belief towards this
    prior, with :math:`N` the memory, and adds the precision of its samples :math:`t`:

    .. math::

        \Big(1 - \frac{1}{N}\Big)\, \Omega \otimes \Gamma
            + \frac{\pi_p}{N}\, I \otimes I
            + \sum_t A_t \otimes \hat{h}_t \hat{h}_t^\top,
        \qquad A_t = \operatorname{diag}(\hat{s}_t),

    which is not a Kronecker product. The factors move to the Kronecker product
    closest to it in the Kullback-Leibler divergence from the factorised belief to the
    posterior:

    .. math::

        \Gamma' &= \Big(1 - \frac{1}{N}\Big) \Gamma + \frac{\pi_p}{N}\, \tau_\Omega\, I
            + \sum_t \varepsilon_t\, \hat{h}_t \hat{h}_t^\top, \\
        \Omega' &= \alpha\, \Omega + \frac{\pi_p}{N}\, \tau_\Gamma\, I
            + \sum_t \beta_t\, A_t,

    with the weights of :func:`kalman_projection`: :math:`\varepsilon_t =
    \operatorname{tr}(\Omega'^{-1} A_t) / n_a` is the precision of sample :math:`t`
    against the precision the belief holds, :math:`\beta_t = \hat{h}_t^\top
    \Gamma'^{-1} \hat{h}_t / n_b` the size of its activations under the input factor,
    :math:`\tau_\Omega` and :math:`\tau_\Gamma` the mean eigenvalues of the inverses
    of the two factors, and :math:`n_a`, :math:`n_b` their sizes. The input factor
    accumulates the outer products of the activations, each weighted by the precision
    of its sample; the output factor moves towards the precisions of the samples whose
    activations the belief has seen little of. The prior enters both factors at every
    step, so a direction of the output factor that no sample informs (adding one
    constant to every logit of a categorical layer) keeps the precision of the prior.
    Without forgetting, both factors coincide with the running means of
    ``learning_kind="kronecker"`` (the product of averages of Eq. 1 of [1]_) when
    :math:`\hat{s}_{a,t}` is the product of a factor per unit and a factor per
    sample. The forgetting keeps the evidence of about :math:`N` steps, so that the
    weights keep following targets that change as the other layers learn.

    **The step.** The mean moves to the mean of the updated belief,

    .. math::

        \mu_W \leftarrow \mu_W
            + c\, \Omega'^{-1} \Big( \sum_t e_t\, \hat{h}_t^\top \Big) \Gamma'^{-1},

    the Kalman update of the weights, which is the exact posterior mean when the
    precision of the batch is a Kronecker product. The input factor contains the
    activations of the batch, so the prediction of a sample moves by less than the
    distance to its message. This is the online natural gradient written as a Kalman
    filter [2]_, with the precisions of the layers as the weights of the samples.

    **The trust region.** The update is exact for a likelihood that is quadratic in
    the weights. Where it is not (a categorical layer, a hidden layer whose two weight
    matrices explain the same error), a step can leave the region in which the
    quadratic holds. With a ``trust_region`` :math:`\kappa`, one scale :math:`c \leq
    1`, shared by every weight matrix of the network, bounds the mean over the samples
    of the squared change of the predictions, measured by the precision of each
    sample:

    .. math::

        c = \min\!\Big(1, \sqrt{\frac{s\, \kappa}{q}}\Big),
        \qquad
        q = \sum_{\text{matrices}} \sum_t \omega_t\,
            (\Delta W \hat{h}_t)^\top A_t\, (\Delta W \hat{h}_t),

    with :math:`\Delta W` the unscaled step, :math:`\omega_t` the weights of the
    samples and :math:`s` a scale for the current step (1 unless a pipeline sets it).
    To second order, :math:`q` is twice the Kullback-Leibler divergence between the
    predictive distributions of a layer before and after the step, per sample. With
    ``trust_region=None``, :math:`c = 1`.

    **The curvature of a clamped categorical or binary layer.** With
    ``curvature="fisher"``, :math:`A_t` is the Fisher information of the likelihood at
    the predicted probabilities, which is small for an outcome the layer gives a low
    probability, so the step it allows for that outcome is long. With
    ``curvature="bound"``, :math:`A_t` is a bound on that curvature that holds for
    every value of the logits [3]_, :math:`\tfrac12 (I - \mathbf{1}\mathbf{1}^\top /
    K)` for :math:`K` categories and :math:`1/4` for a binary unit, so the quadratic
    is a lower bound of the log-likelihood for a step of any length (see
    :func:`kalman_increment_vectors`).

    Parameters
    ----------
    learning_kwargs :
        The settings, as ``DeepNetwork.fit(learning_kwargs=...)`` takes them.
        Recognised keys, with the defaults of :data:`KALMAN_DEFAULTS`:

        ``memory``
            Memory :math:`N` of the belief, in learning steps. At least 1 (default
            3), or ``float("inf")`` for a belief that never forgets.
        ``prior_precision``
            Prior precision :math:`\pi_p` of every weight. Positive (default 0.1), or
            ``None`` for one divided by the variance of the weights of each matrix
            when the belief is installed: the weights are then read as one draw from
            their prior. A prior precision above the precision the samples give a
            weight leaves that weight to a gradient step, as at a categorical layer
            of many categories, whose Fisher information is small.
        ``iterations``
            Number of iterations of the fixed point that updates the two factors.
            At least 1.
        ``curvature``
            Curvature of a clamped categorical or binary layer: ``"fisher"``
            (default), the Fisher information at the predicted probabilities, or
            ``"bound"``, a bound on it that holds for every value of the logits.
        ``trust_region``
            Bound :math:`\kappa` on the mean squared change of the predictions per
            step, positive (default :math:`10^{-3}`), or ``None`` for no bound. With
            a prior precision below the precision of the samples, a step without a
            bound can diverge at a categorical layer under ``curvature="fisher"``.

    Returns
    -------
    KalmanSettings
        The validated settings.

    Raises
    ------
    ValueError
        If a key is unrecognised, ``memory`` is below 1, ``prior_precision`` or
        ``trust_region`` is not positive, ``iterations`` is below 1, or ``curvature``
        is not one of :data:`KALMAN_CURVATURES`.

    References
    ----------
    .. [1] Martens, J., & Grosse, R. (2015). Optimizing neural networks with
       Kronecker-factored approximate curvature. Proceedings of the 32nd International
       Conference on Machine Learning, 2408 to 2417. Equation and section numbers
       refer to the extended version, arXiv:1503.05671.
    .. [2] Ollivier, Y. (2018). Online natural gradient as a Kalman filter. Electronic
       Journal of Statistics, 12(2), 2930 to 2961. doi:10.1214/18-EJS1468
    .. [3] Böhning, D. (1992). Multinomial logistic regression algorithm. Annals of
       the Institute of Statistical Mathematics, 44(1), 197 to 200.
       doi:10.1007/BF00048682
    """
    settings = dict(KALMAN_DEFAULTS)
    given = dict(learning_kwargs or {})
    unknown = sorted(set(given) - set(KALMAN_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown learning_kwargs for learning_kind='kalman': {unknown}. "
            f"Expected a subset of {sorted(KALMAN_DEFAULTS)}."
        )
    settings.update(given)
    memory = float(settings["memory"])
    if not memory >= 1:
        raise ValueError(f"memory must be at least 1, got {memory}.")
    prior_precision = settings["prior_precision"]
    if prior_precision is not None:
        prior_precision = float(prior_precision)
        if not (prior_precision > 0 and math.isfinite(prior_precision)):
            raise ValueError(
                f"prior_precision must be positive and finite, got {prior_precision}."
            )
    iterations = int(settings["iterations"])
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}.")
    curvature = str(settings["curvature"])
    if curvature not in KALMAN_CURVATURES:
        raise ValueError(
            f"curvature must be one of {KALMAN_CURVATURES}, got {curvature!r}."
        )
    trust_region = settings["trust_region"]
    if trust_region is not None:
        trust_region = float(trust_region)
        if not (trust_region > 0 and math.isfinite(trust_region)):
            raise ValueError(
                f"trust_region must be positive and finite, got {trust_region}."
            )
    return KalmanSettings(
        memory=memory,
        prior_precision=prior_precision,
        iterations=iterations,
        curvature=curvature,
        trust_region=trust_region,
    )


def kalman_increment_vectors(
    network: VectorisedNetwork, curvature: str = "fisher"
) -> tuple:
    r"""Return what one sample says about every weight matrix, as vectors.

    Must run after the update sweep. For the weights of element :math:`i`, predicting
    child :math:`a` (element :math:`i - 1`) from parent :math:`b` (element :math:`i`),
    returns ``(e, d, p, h)``: the sample adds :math:`e\, h^\top` to the gradient of
    the weights and :math:`(\operatorname{diag}(d) - p p^\top) \otimes h h^\top` to
    their precision (see :func:`resolve_kalman_settings`).

    :math:`h = \hat{h}` holds the coupled activations of the parents that the
    prediction of the child read, and one for the constant input: with :math:`g`
    replaced by a linear function under the predicted belief of each parent
    (:meth:`pyhgf.coupling.Coupling.linearise`), its value :math:`g(\hat{\mu}_b)`
    or, with the exact coupling moments, :math:`\mathbb{E}[g(x_b)]`. The other
    vectors depend on the child:

    - a hidden child contributes :math:`d = \hat{\pi}_a (1 - \hat{\pi}_a / \pi_a)`
      and :math:`e = \hat{\pi}_a \delta_a`, and ``p`` is ``None``;
    - a clamped continuous child is observed exactly, so :math:`d` is the marginal
      predicted precision of the unit, :math:`(1 / \hat{\pi}_a + V_a)^{-1}`, and
      :math:`e = d\, \delta_a`. A clamped layer keeps its expected precision
      :math:`\hat{\pi}_a` without the variance of its parents, so
      :math:`V_a = \sum_b (W_{ab} A_b)^2 / \hat{\pi}_b`, with :math:`A_b` the slope
      of the linear function, is added here when the prediction step propagates the
      variance of the parents (``feedforward_uncertainty`` and ``predict_precision``,
      under the relaxed updates);
    - a clamped categorical child contributes :math:`e = \delta` and, with
      ``curvature="fisher"``, the Fisher information of its likelihood with respect
      to the logits, :math:`d = p = \mathbf{p}` with :math:`\mathbf{p}` its
      predicted probabilities. With ``curvature="bound"`` it contributes
      :math:`\tfrac12 (I - \mathbf{1}\mathbf{1}^\top / K)`, with :math:`K` the
      number of categories: :math:`d = 1/2` and :math:`p = 1/\sqrt{2K}` for every
      unit. The Hessian of the log-likelihood with respect to the logits is at most
      this matrix for every value of the logits [1]_, so the quadratic built from it
      is a lower bound of the log-likelihood;
    - a binary child contributes :math:`e = \delta` and
      :math:`d = \hat{p}(1 - \hat{p})`, or its largest value :math:`d = 1/4` with
      ``curvature="bound"``, and ``p`` is ``None``.

    Non-finite entries are set to zero.

    A ``LayerStack`` holds one weight matrix per slice, and its vectors have a
    leading axis over the slices. The child of slice 0 is the element below the
    stack, and the child of every other slice is the slice below it, a hidden
    layer. When the element below the stack is categorical, ``p`` is zero for the
    other slices, whose output terms are diagonal.

    Parameters
    ----------
    network :
        The network after the update sweep on one sample.
    curvature :
        ``"fisher"`` (default) or ``"bound"``: the curvature of a clamped categorical
        or binary child.

    Returns
    -------
    tuple
        One ``(e, d, p, h)`` per element, ``None`` for the bottom element; those of
        a ``LayerStack`` have shape ``(n_slices, n_nodes)``. Stacked over a batch,
        they are the ``vectors`` of :func:`vectorised_kalman_update`.

    References
    ----------
    .. [1] Böhning, D. (1992). Multinomial logistic regression algorithm. Annals of
       the Institute of Statistical Mathematics, 44(1), 197 to 200.
       doi:10.1007/BF00048682
    """
    elements = network.layers
    coupling_moments = _volatile_coupling_moments(network)

    def finite(a):
        return None if a is None else jnp.where(jnp.isfinite(a), a, 0.0)

    def matrix_vectors(
        parent, parent_state, weights, child_state, child_kind, child_is_input_layer
    ):
        # The vectors of one weight matrix: ``parent_state`` and ``weights`` are those
        # of one layer, the element ``parent`` gives what its layers share.
        h, slope, _ = Coupling.from_callable(parent.coupling_fn).linearise(
            parent_state.expected_mean,
            1.0 / parent_state.expected_precision,
            coupling_moments,
        )
        error = child_state.mean - child_state.expected_mean
        p = None
        if child_kind == "categorical":
            e = error
            if curvature == "bound":
                n_categories = child_state.expected_mean.shape[-1]
                d = jnp.full_like(child_state.expected_mean, 0.5)
                p = jnp.full_like(
                    child_state.expected_mean, (0.5 / n_categories) ** 0.5
                )
            else:
                d = p = child_state.expected_mean
        elif child_kind == "binary":
            e = error
            if curvature == "bound":
                d = jnp.full_like(child_state.expected_mean, 0.25)
            else:
                d = child_state.expected_mean * (1.0 - child_state.expected_mean)
        elif child_is_input_layer:
            variance = 1.0 / child_state.expected_precision
            if not network.mean_field_updates and _integrates_other_parents(
                child_kind, network.feedforward_uncertainty, network.predict_precision
            ):
                n_parents = parent_state.mean.shape[-1]
                variance = variance + jnp.matmul(
                    weights[:, :n_parents] ** 2,
                    slope**2 / parent_state.expected_precision,
                )
            d = 1.0 / variance
            e = d * error
        else:
            expected = child_state.expected_precision
            d = jnp.maximum(
                expected * (1.0 - expected / jnp.maximum(child_state.precision, _EPS)),
                0.0,
            )
            e = expected * error
        if parent.add_constant_input:
            h = jnp.append(h, 1.0)
        return finite(e), finite(d), finite(p), finite(h)

    vectors: list = [None]
    for i in range(1, len(elements)):
        parent = elements[i]
        child_state, child_kind, child_is_input_layer = _child_view(elements[i - 1])
        if not isinstance(parent, LayerStack):
            vectors.append(
                matrix_vectors(
                    parent,
                    parent.state,
                    parent.weights_mean,
                    child_state,
                    child_kind,
                    child_is_input_layer,
                )
            )
            continue
        # A hidden child has a diagonal output term. Below a categorical element the
        # output term of slice 0 is a full matrix, so the other slices carry a zero
        # vector p in place of none.
        full_output = child_kind == "categorical"

        def slice_vectors(*slice_view, parent=parent, full_output=full_output):
            e, d, p, h = matrix_vectors(parent, *slice_view)
            if full_output and p is None:
                p = jnp.zeros_like(d)
            return e, d, p, h

        vectors.append(_map_stack_slices(parent, elements[i - 1], slice_vectors))
    return tuple(vectors)


def kalman_projection(
    output_factor: jnp.ndarray,
    input_factor: jnp.ndarray,
    d: jnp.ndarray,
    p: Optional[jnp.ndarray],
    h: jnp.ndarray,
    weights: jnp.ndarray,
    iterations: int = 2,
    weight_reuse: float = 1.0,
    prior_precision=0.0,
    forgetting=0.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Update the two factors of a Kronecker-factored precision with a batch.

    The precision :math:`\Omega \otimes \Gamma` of a weight belief forgets the
    fraction :math:`\phi` of itself towards the prior precision :math:`\pi_p` of the
    weights and receives the precision of a batch,

    .. math::

        (1 - \phi)\, \Omega \otimes \Gamma + \phi\, \pi_p\, I \otimes I
            + \sum_t \omega_t\, k A_t \otimes h_t h_t^\top,
        \qquad A_t = \operatorname{diag}(d_t) - p_t p_t^\top,

    and the sum is not a Kronecker product. This returns the factors of the Kronecker
    product :math:`\Omega' \otimes \Gamma'` closest to it: the minimiser, over the two
    factors, of the Kullback-Leibler divergence from the Gaussian with the precision
    :math:`\Omega' \otimes \Gamma'` to the Gaussian with the precision of the sum and
    the same mean. Setting its derivatives to zero makes each factor a weighted sum of
    its own terms, with weights that the inverse of the other factor sets. A Kronecker
    product does not fix the scale of its factors. With
    :math:`\operatorname{tr}(\Omega'^{-1} \Omega) = n_a`, which leaves the growth of
    the precision to the input factor, the two equations are

    .. math::

        \Gamma' &= (1 - \phi)\, \Gamma + \phi\, \pi_p\, \tau_\Omega\, I
            + \sum_t \omega_t\, \varepsilon_t\, h_t h_t^\top, \\
        \Omega' &= \alpha\, \Omega + \phi\, \pi_p\, \tau_\Gamma\, I
            + \sum_t \omega_t\, \beta_t\, k A_t,

    .. math::

        \varepsilon_t = \frac{\operatorname{tr}(\Omega'^{-1} k A_t)}{n_a},
        \quad
        \beta_t = \frac{h_t^\top \Gamma'^{-1} h_t}{n_b},
        \quad
        \tau_\Omega = \frac{\operatorname{tr}(\Omega'^{-1})}{n_a},
        \quad
        \tau_\Gamma = \frac{\operatorname{tr}(\Gamma'^{-1})}{n_b},
        \quad
        \alpha = 1 - \phi\, \pi_p\, \tau_\Omega \tau_\Gamma
            - \sum_t \omega_t\, \varepsilon_t \beta_t,

    with :math:`n_a` and :math:`n_b` the sizes of :math:`\Omega` and :math:`\Gamma`:
    a fixed point, iterated ``iterations`` times from :math:`\Omega' = \Omega`. Every
    coefficient is positive, so both factors stay positive definite. The prior enters
    both factors, so a direction of the output factor that no sample informs keeps a
    precision of the order of the prior instead of decaying with :math:`\alpha`.
    Without forgetting, and when :math:`A_t` is the same for every sample, one
    iteration is exact and :math:`\Omega' \otimes \Gamma'` is the precision of the
    sum.

    Parameters
    ----------
    output_factor :
        The output factor :math:`\Omega`, shape ``(n_child, n_child)``.
    input_factor :
        The input factor :math:`\Gamma`, shape ``(n_in, n_in)``.
    d :
        The diagonals :math:`d_t` of the output terms, shape ``(batch, n_child)``.
    p :
        The vectors :math:`p_t` of the output terms, shape ``(batch, n_child)``, or
        ``None`` when every output term is diagonal. The output factor is then read
        and returned as a diagonal matrix.
    h :
        The vectors :math:`h_t` of the input terms, shape ``(batch, n_in)``.
    weights :
        The weights :math:`\omega_t` of the samples, shape ``(batch,)``: one for a
        sample that counts as one observation, zero for a sample that carries none.
    iterations :
        Number of iterations of the fixed point. Default 2.
    weight_reuse :
        :math:`k`, how many times the weight matrix is applied per sample. Default
        ``1.0``.
    prior_precision :
        The prior precision :math:`\pi_p` of the weights. Only read with
        ``forgetting``.
    forgetting :
        The fraction :math:`\phi` of the belief that returns to the prior, between 0
        (default, none) and 1.

    Returns
    -------
    output_factor, input_factor :
        The updated factors :math:`\Omega'` and :math:`\Gamma'`. A batch whose
        weights are all zero, without forgetting, returns the two factors unchanged.
    """
    n_child, n_in = output_factor.shape[0], input_factor.shape[0]
    identity = jnp.eye(n_in, dtype=input_factor.dtype)
    prior_term = forgetting * prior_precision
    updated_output, updated_input = output_factor, input_factor
    for _ in range(iterations):
        # Precision of each sample against the precision the belief holds.
        if p is None:
            inverse_diagonal = 1.0 / jnp.diagonal(updated_output)
            relative = jnp.matmul(d, inverse_diagonal) / n_child
            output_trace = jnp.mean(inverse_diagonal)
        else:
            inverse = jnp.linalg.inv(updated_output)
            relative = (
                jnp.matmul(d, jnp.diagonal(inverse))
                - jnp.sum(jnp.matmul(p, inverse) * p, axis=1)
            ) / n_child
            output_trace = jnp.trace(inverse) / n_child
        gram_weights = weights * weight_reuse * relative
        updated_input = (
            (1.0 - forgetting) * input_factor
            + prior_term * output_trace * identity
            + jnp.matmul((h * gram_weights[:, None]).T, h)
        )
        # Size of each sample's activations under the updated input factor.
        factorisation = jax.scipy.linalg.cho_factor(updated_input)
        leverage = (
            jnp.sum(h * jax.scipy.linalg.cho_solve(factorisation, h.T).T, axis=1) / n_in
        )
        input_trace = (
            jnp.trace(jax.scipy.linalg.cho_solve(factorisation, identity)) / n_in
        )
        shrink = (
            1.0
            - prior_term * output_trace * input_trace
            - jnp.sum(gram_weights * leverage)
        )
        mix = weights * weight_reuse * leverage
        increment = jnp.matmul(mix, d) + prior_term * input_trace
        if p is None:
            updated_output = jnp.diag(shrink * jnp.diagonal(output_factor) + increment)
        else:
            updated_output = (
                shrink * output_factor
                + jnp.diag(increment)
                - jnp.matmul((p * mix[:, None]).T, p)
            )
            updated_output = 0.5 * (updated_output + updated_output.T)
    updated_input = 0.5 * (updated_input + updated_input.T)
    finite = jnp.all(jnp.isfinite(updated_output)) & jnp.all(
        jnp.isfinite(updated_input)
    )
    return (
        jnp.where(finite, updated_output, output_factor),
        jnp.where(finite, updated_input, input_factor),
    )


def vectorised_kalman_update(
    network: VectorisedNetwork,
    settings: KalmanSettings,
    vectors: tuple,
    gradient_weights: jnp.ndarray,
    evidence_weights: jnp.ndarray,
    weight_reuse: float = 1.0,
    trust_region_scale=1.0,
) -> VectorisedNetwork:
    r"""Advance every Kalman weight belief of a network one step.

    For each element holding weights, updates ``weights_output_factor`` and
    ``weights_input_factor`` with the forgetting of the step and with the batch
    (:func:`kalman_projection`), and moves ``weights_mean`` towards the mean of the
    updated belief, as :func:`resolve_kalman_settings` states:

    .. math::

        \mu_W \leftarrow \mu_W + c\, \Omega'^{-1} G\, \Gamma'^{-1},
        \qquad
        G = n\, k \sum_t \omega_t\, e_t h_t^\top,

    with :math:`\omega` the ``gradient_weights``, :math:`k` the ``weight_reuse`` and
    :math:`n` the sum of the ``evidence_weights``: the gradient summed over the
    samples that count as observations, since each of them adds its precision to the
    belief. :math:`c` is one, or the scale of the trust region, shared by every weight
    matrix of the network. A step with no observation leaves the weights and the
    factors unchanged. The rule needs no optimiser.

    Every slice of a ``LayerStack`` holds the belief of its own weight matrix, with
    the factors and the prior precision stacked along a leading axis. Each slice is
    advanced as a layer is, and the sum of the trust region runs over the slices.

    Parameters
    ----------
    network :
        The network after the update sweep.
    settings :
        The resolved settings of the rule.
    vectors :
        One ``(e, d, p, h)`` per element, as :func:`kalman_increment_vectors` returns
        them, each with a leading batch axis: shape ``(batch, n_nodes)`` for a
        ``Layer`` and ``(batch, n_slices, n_nodes)`` for a ``LayerStack``. A single
        sample is a batch of one.
    gradient_weights :
        :math:`\omega`, shape ``(batch,)``, summing to one: the weights of the
        samples in the mean of the batch.
    evidence_weights :
        Shape ``(batch,)``: one for a sample that counts as one observation, zero
        for a sample that carries none.
    weight_reuse :
        :math:`k`, how many times each weight matrix is applied per sample. It
        multiplies the gradient and the precision of the batch. Default ``1.0``.
    trust_region_scale :
        :math:`s`, a factor on the trust region for this step. Default ``1.0``. A
        value that is not positive, or not finite, moves no weight. Not read without
        a trust region.

    Returns
    -------
    VectorisedNetwork
        The network with updated weights and factors.

    Raises
    ------
    ValueError
        If an element holding weights carries no factors or no prior precision.
        :meth:`~pyhgf.model.DeepNetwork.install_kalman_belief` installs them.
    NotImplementedError
        If an element holding weights is one-to-one (``fully_connected=False``).
    """
    count = jnp.sum(evidence_weights)
    has_data = (count > 0).astype(evidence_weights.dtype)
    mean_weights = evidence_weights / jnp.maximum(count, 1.0)

    def advance(output_factor, input_factor, prior_precision, e, d, p, h):
        # One weight matrix: its updated factors, its unscaled step and the squared
        # change of the predictions of its child. A step without an observation
        # forgets nothing.
        output_factor, input_factor = kalman_projection(
            output_factor,
            input_factor,
            d,
            p,
            h,
            evidence_weights,
            settings.iterations,
            weight_reuse,
            prior_precision=prior_precision,
            forgetting=has_data / settings.memory,
        )
        gradient = (
            count * weight_reuse * jnp.matmul((e * gradient_weights[:, None]).T, h)
        )
        if p is None:
            step = gradient / jnp.diagonal(output_factor)[:, None]
        else:
            step = jax.scipy.linalg.cho_solve(
                jax.scipy.linalg.cho_factor(output_factor), gradient
            )
        step = jax.scipy.linalg.cho_solve(
            jax.scipy.linalg.cho_factor(input_factor), step.T
        ).T
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
        quadratic = jnp.zeros((), step.dtype)
        if settings.trust_region is not None:
            # Squared change of the child's prediction under the precision of each
            # sample, averaged over the samples that count as observations.
            change = jnp.matmul(h, step.T)
            per_sample = jnp.sum(d * change**2, axis=1)
            if p is not None:
                per_sample = per_sample - jnp.sum(p * change, axis=1) ** 2
            quadratic = weight_reuse * jnp.sum(mean_weights * per_sample)
        return output_factor, input_factor, step, quadratic

    elements = list(network.layers)
    advanced = {}
    quadratic = jnp.zeros(())
    for i, elem in enumerate(elements):
        if elem.weights_mean is None or vectors[i] is None:
            continue
        if (
            elem.weights_output_factor is None
            or elem.weights_input_factor is None
            or elem.weights_prior_precision is None
        ):
            raise ValueError(
                f"layers[{i}] holds weights but no Kalman weight belief. Install it "
                "with install_kalman_belief(), or let learning_kind='kalman' install "
                "it."
            )
        if not elem.fully_connected:
            raise NotImplementedError(
                "learning_kind='kalman' requires fully connected weights."
            )
        belief = (
            elem.weights_output_factor,
            elem.weights_input_factor,
            elem.weights_prior_precision,
        )
        if isinstance(elem, LayerStack):
            # One belief per slice. The vectors carry the batch axis first and the
            # slice axis second; a vector p that is None has no axis to map.
            output_factor, input_factor, step, squared_change = jax.vmap(
                advance, in_axes=(0, 0, 0, 1, 1, 1, 1)
            )(*belief, *vectors[i])
        else:
            output_factor, input_factor, step, squared_change = advance(
                *belief, *vectors[i]
            )
        quadratic = quadratic + jnp.sum(squared_change)
        advanced[i] = (output_factor, input_factor, step)

    scale = 1.0
    if settings.trust_region is not None:
        budget = settings.trust_region * jnp.maximum(trust_region_scale, 0.0)
        scale = jnp.minimum(1.0, jnp.sqrt(budget / jnp.maximum(quadratic, _EPS)))
        scale = jnp.where(jnp.isfinite(quadratic) & jnp.isfinite(budget), scale, 0.0)
    for i, (output_factor, input_factor, step) in advanced.items():
        elements[i] = dataclasses.replace(
            elements[i],
            weights_mean=elements[i].weights_mean + scale * step,
            weights_output_factor=output_factor,
            weights_input_factor=input_factor,
        )
    return dataclasses.replace(network, layers=tuple(elements))
