# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from pyhgf.model import DeepNetwork
from pyhgf.model.fused import FusedPipeline
from pyhgf.model.hybrid import DeepNetworkAdapter
from pyhgf.typing.vectorised import LayerStack
from pyhgf.updates.vectorised.learning import (
    resolve_synaptic_uncertainty_settings,
    synaptic_uncertainty_precision_gradients,
    synaptic_uncertainty_vectors,
    vectorised_synaptic_uncertainty_update,
)
from pyhgf.utils.vectorised_belief_propagation import (
    _prediction_sweep,
    _update_sweep,
    carry_precisions,
)


def _set_weights(net, index, weights):
    """Replace the weight matrix of one element of a network, in place."""
    layers = list(net.state.layers)
    layers[index] = dataclasses.replace(
        layers[index], weights_mean=jnp.asarray(weights)
    )
    net.state = dataclasses.replace(net.state, layers=tuple(layers))
    return net


def _weight_variance(layer):
    """Variance of every weight of a layer that carries a belief."""
    return 1.0 / (
        np.asarray(layer.weights_precision_prior)
        + np.asarray(layer.weights_precision_delta)
    )


def test_settings_validation():
    """Invalid configurations are rejected when the settings are resolved."""
    with pytest.raises(ValueError, match="window"):
        resolve_synaptic_uncertainty_settings({})
    with pytest.raises(ValueError, match="at least 1"):
        resolve_synaptic_uncertainty_settings({"window": 0.5})
    with pytest.raises(ValueError, match="prior_variance"):
        resolve_synaptic_uncertainty_settings({"window": 100, "prior_variance": 0.0})
    with pytest.raises(ValueError, match="learning_rate"):
        resolve_synaptic_uncertainty_settings({"window": 100, "learning_rate": 0.0})
    with pytest.raises(ValueError, match="precision_rate"):
        resolve_synaptic_uncertainty_settings({"window": 100, "precision_rate": 0.0})
    # A rate above the window would take the precision below the prior.
    with pytest.raises(ValueError, match="precision_rate"):
        resolve_synaptic_uncertainty_settings({"window": 10, "precision_rate": 11.0})
    for unknown in ("nonsense", "increment_scale", "kind"):
        with pytest.raises(ValueError, match="Unknown learning_kwargs"):
            resolve_synaptic_uncertainty_settings({"window": 100, unknown: 1})

    settings = resolve_synaptic_uncertainty_settings({
        "window": float("inf"),
        "prior_variance": 0.25,
    })
    assert settings.window == float("inf")
    assert settings.prior_precision == 4.0
    assert settings.precision_rate == 1.0


def test_one_sample_gives_the_exact_posterior_of_a_linear_layer():
    """One step is the exact marginal posterior of every weight of a linear layer.

    With a clamped Gaussian unit predicted from known parents, the posterior of the
    weights given one sample is Gaussian. The rule keeps one variance per weight, and
    one step from the prior returns the mean and the marginal variance of every weight,
    the bias included.
    """
    observation_precision, prior_variance = 4.0, 0.5
    with jax.enable_x64():
        net = DeepNetwork(coupling_fn="identity")
        net.add_layer(
            size=1,
            precision=observation_precision,
            expected_precision=observation_precision,
        )
        net.add_layer(size=3)
        net = net.weight_initialisation("xavier", key=jax.random.key(0))
        prior_mean = np.asarray(net.state.layers[1].weights_mean).ravel()
        x, y = np.array([0.7, -1.2, 0.4]), np.array([1.5])
        net.fit(
            x[None],
            y[None],
            learning_kind="synaptic_uncertainty",
            learning_kwargs={"window": float("inf"), "prior_variance": prior_variance},
            check_gradient_health=False,
        )
        layer = net.state.layers[1]

        activation = np.append(x, 1.0)
        covariance = prior_variance * np.eye(4)
        gain = (covariance @ activation) / (
            activation @ covariance @ activation + 1.0 / observation_precision
        )
        np.testing.assert_allclose(
            np.asarray(layer.weights_mean).ravel(),
            prior_mean + gain * (y[0] - prior_mean @ activation),
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            _weight_variance(layer).ravel(),
            np.diag(covariance - np.outer(gain, activation @ covariance)),
            rtol=1e-10,
        )


def test_one_weight_follows_the_kalman_filter():
    """With one weight, the belief is the exact posterior after every sample.

    The predicted precision of the observed unit is then the precision of the exact
    predictive distribution: the observation noise plus the variance of the weight
    times the squared input.
    """
    observation_precision, prior_variance = 4.0, 0.5
    rng = np.random.default_rng(0)
    xs = rng.normal(size=(50, 1))
    ys = 0.8 * xs + rng.normal(scale=0.5, size=(50, 1))
    with jax.enable_x64():
        net = DeepNetwork(coupling_fn="identity")
        net.add_layer(
            size=1,
            precision=observation_precision,
            expected_precision=observation_precision,
            add_constant_input=False,
        )
        net.add_layer(size=1, add_constant_input=False)
        net = net.weight_initialisation("xavier", key=jax.random.key(1))
        mean = float(net.state.layers[1].weights_mean[0, 0])
        variance = prior_variance
        net.fit(
            xs,
            ys,
            learning_kind="synaptic_uncertainty",
            learning_kwargs={"window": float("inf"), "prior_variance": prior_variance},
            check_gradient_health=False,
        )
        for x, y in zip(xs[:, 0], ys[:, 0]):
            gain = variance * x / (variance * x**2 + 1.0 / observation_precision)
            mean, variance = (
                mean + gain * (y - mean * x),
                variance - gain * x * variance,
            )
        layer = net.state.layers[1]
        np.testing.assert_allclose(float(layer.weights_mean[0, 0]), mean, rtol=1e-10)
        np.testing.assert_allclose(_weight_variance(layer)[0, 0], variance, rtol=1e-10)

        predicted = _prediction_sweep(net.state, jnp.array([2.0])).layers[0].state
        np.testing.assert_allclose(
            1.0 / float(predicted.expected_precision[0]),
            1.0 / observation_precision + variance * 2.0**2,
            rtol=1e-10,
        )
        # The observed layer keeps the precision of its observation noise.
        np.testing.assert_allclose(
            net.state.layers[0].state.precision, observation_precision
        )


def test_update_kernel_without_leave_one_out():
    """The kernel sums the samples, forgets towards the prior and divides once."""
    window, prior_variance, prior_mean = 20.0, 0.5, 0.3
    alpha, rho = 0.7, 2.0
    settings = resolve_synaptic_uncertainty_settings({
        "window": window,
        "prior_variance": prior_variance,
        "prior_mean": prior_mean,
        "learning_rate": alpha,
        "precision_rate": rho,
    })
    rng = np.random.default_rng(1)
    weights = rng.normal(size=(2, 3))
    delta = rng.uniform(0.5, 2.0, size=(2, 3))
    e = rng.normal(size=(4, 2))
    s = rng.uniform(0.1, 1.0, size=(4, 2))
    h = rng.normal(size=(4, 3))
    sample_weights = np.array([1.0, 0.0, 2.0, 1.0])

    with jax.enable_x64():
        new_weights, new_delta = vectorised_synaptic_uncertainty_update(
            jnp.asarray(weights),
            jnp.asarray(delta),
            (jnp.asarray(e), jnp.asarray(s), jnp.asarray(h)),
            jnp.asarray(sample_weights),
            settings,
            leave_one_out=False,
        )
    gradient = np.einsum("t,ta,tb->ab", sample_weights, e, h)
    curvature = np.einsum("t,ta,tb->ab", sample_weights, s, h**2)
    expected_delta = delta + rho * (curvature - delta / window)
    prior_precision = 1.0 / prior_variance
    expected_weights = weights + (
        alpha * gradient + (prior_precision / window) * (prior_mean - weights)
    ) / (prior_precision + expected_delta)
    np.testing.assert_allclose(new_delta, expected_delta, rtol=1e-10)
    np.testing.assert_allclose(new_weights, expected_weights, rtol=1e-10)


def test_leave_one_out_is_the_relaxed_edge_update():
    """Each weight is updated with the predicted precision of its child given it.

    The kernel divides the gradient and the curvature by one minus the share of the
    variance that the weight explains. This is the relaxed precision and the relaxed
    gain of the edge, with the variance of the weight taken out of the predicted
    variance of the child.
    """
    settings = resolve_synaptic_uncertainty_settings({
        "window": float("inf"),
        "prior_variance": 0.4,
    })
    delta = np.array([[0.5, 2.0]])
    weight_precision = 1.0 / 0.4 + delta
    h = np.array([[0.8, -1.5]])
    expected, posterior, error = 0.25, 0.9, 0.6  # of the child
    evidence = posterior - expected
    s = np.array([[expected * evidence / posterior]])
    e = np.array([[expected * error]])

    with jax.enable_x64():
        new_weights, new_delta = vectorised_synaptic_uncertainty_update(
            jnp.zeros((1, 2)),
            jnp.asarray(delta),
            (jnp.asarray(e), jnp.asarray(s), jnp.asarray(h)),
            jnp.ones(1),
            settings,
        )
    # Predicted precision of the child given one weight, then the relaxed factors.
    conditional = 1.0 / (1.0 / expected - h**2 / weight_precision)
    relaxed_precision = conditional * evidence / (conditional + evidence)
    relaxed_gain = conditional * posterior / (conditional + evidence)
    np.testing.assert_allclose(new_delta, delta + h**2 * relaxed_precision, rtol=1e-10)
    np.testing.assert_allclose(
        new_weights,
        h * relaxed_gain * error / (weight_precision + h**2 * relaxed_precision),
        rtol=1e-10,
    )
    # With one sample and no forgetting, the step is the gradient of the sample
    # divided by the precision before the step.
    np.testing.assert_allclose(new_weights, e * h / weight_precision, rtol=1e-10)


def test_precision_rate_changes_the_speed_and_not_the_fixed_point():
    """The precision tends to prior + window * curvature at every precision rate."""
    window, prior_variance = 50.0, 1.0
    vectors = (jnp.zeros((1, 1)), jnp.array([[2.0]]), jnp.array([[0.5, 1.5]]))
    reached = {}
    for rate in (1.0, 5.0):
        settings = resolve_synaptic_uncertainty_settings({
            "window": window,
            "prior_variance": prior_variance,
            "precision_rate": rate,
        })
        weights, delta = jnp.zeros((1, 2)), jnp.zeros((1, 2))
        for step in range(2000):
            weights, delta = vectorised_synaptic_uncertainty_update(
                weights, delta, vectors, jnp.ones(1), settings, leave_one_out=False
            )
            if step == 9:
                reached[rate] = np.asarray(delta)
        np.testing.assert_allclose(
            delta[0], window * 2.0 * np.array([0.5, 1.5]) ** 2, rtol=1e-3
        )
    assert np.all(reached[5.0] > 3.0 * reached[1.0])


def test_learning_rate_scales_the_gradient_and_not_the_reversion():
    """Doubling the learning rate doubles the data term of the step alone."""
    window, prior_variance = 500.0, 0.1
    weights = jnp.array([[0.4, -0.7]])
    vectors = (jnp.array([[1.0]]), jnp.array([[1.5]]), jnp.array([[0.5, 2.0]]))

    steps, deltas = {}, {}
    for alpha in (1.0, 2.0):
        settings = resolve_synaptic_uncertainty_settings({
            "window": window,
            "prior_variance": prior_variance,
            "learning_rate": alpha,
        })
        new_weights, deltas[alpha] = vectorised_synaptic_uncertainty_update(
            weights, jnp.zeros_like(weights), vectors, jnp.ones(1), settings
        )
        steps[alpha] = np.asarray(new_weights - weights)

    precision = 1.0 / prior_variance + np.asarray(deltas[1.0])
    reversion = (
        (1.0 / prior_variance / window) * (0.0 - np.asarray(weights)) / precision
    )
    np.testing.assert_allclose(deltas[2.0], deltas[1.0], rtol=1e-9)
    np.testing.assert_allclose(
        steps[2.0] - reversion, 2.0 * (steps[1.0] - reversion), rtol=1e-4
    )


def test_layer_stack_shapes():
    """Stacked elements (leading slice axis) broadcast through the update."""
    settings = resolve_synaptic_uncertainty_settings({"window": 100.0})
    # (batch, n_slices, n_children) and (batch, n_slices, n_parents)
    vectors = (jnp.ones((5, 4, 2)), 0.1 * jnp.ones((5, 4, 2)), jnp.ones((5, 4, 3)))
    new_weights, new_delta = vectorised_synaptic_uncertainty_update(
        jnp.zeros((4, 2, 3)), jnp.zeros((4, 2, 3)), vectors, jnp.ones(5), settings
    )
    assert new_weights.shape == (4, 2, 3)
    assert new_delta.shape == (4, 2, 3)
    assert bool(jnp.all(new_delta > 0.0))


def test_vectors_of_hidden_and_clamped_continuous_children():
    """Above a continuous observed layer, the evidence is that of the update sweep."""
    net = (
        DeepNetwork(coupling_fn=jnp.tanh)
        .add_layer(size=2, precision=3.0, expected_precision=3.0)
        .add_layer(size=4, volatility_parent=False)
        .add_layer(size=2)
        .weight_initialisation("xavier", key=jax.random.key(2))
        .install_weight_belief(prior_variance=0.2)
    )
    swept = _update_sweep(
        _prediction_sweep(net.state, jnp.array([0.4, -0.9])), jnp.array([0.3, -0.5])
    )
    observed, hidden, top = (layer.state for layer in swept.layers)
    vectors = synaptic_uncertainty_vectors(swept)
    assert vectors[0] is None

    # Clamped continuous child: observed exactly, so the precision is the predicted
    # precision, which carries the variance of the weights.
    e, s, h = vectors[1]
    np.testing.assert_allclose(s, observed.expected_precision, rtol=1e-6)
    np.testing.assert_allclose(
        e, observed.expected_precision * (observed.mean - observed.expected_mean)
    )
    np.testing.assert_allclose(h[:-1], jnp.tanh(hidden.expected_mean), rtol=1e-6)
    np.testing.assert_allclose(h[-1], 1.0)
    assert np.all(np.asarray(observed.expected_precision) < 3.0)

    # Hidden child: the evidence it received against its predicted precision. The
    # evidence carried from the observed layer is the difference of the precisions
    # that the update sweep left on the child.
    e, s, h = vectors[2]
    np.testing.assert_allclose(
        s,
        hidden.expected_precision
        * (1.0 - hidden.expected_precision / hidden.precision),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        e, hidden.expected_precision * (hidden.mean - hidden.expected_mean), rtol=1e-6
    )
    np.testing.assert_allclose(h[:-1], jnp.tanh(top.expected_mean), rtol=1e-6)


@pytest.mark.parametrize("kind", ["binary", "categorical"])
def test_vectors_of_a_clamped_discrete_child(kind):
    """A discrete likelihood is attenuated by the variance of the logits.

    The curvature of the likelihood with respect to a logit acts as the precision of a
    message, and the weights give the logit a variance. Without ``predict_precision``
    the weights are known and the vectors are the residual and the curvature.
    """
    x = jnp.array([0.5, -1.0])
    if kind == "binary":
        weights, y = jnp.array([[0.8, -0.3]]), jnp.array([1.0])
    else:
        weights = jnp.array([[0.2, -0.7], [1.1, 0.3], [-0.4, 0.8]])
        y = jnp.array([0.0, 1.0, 0.0])

    def swept(predict_precision):
        net = (
            DeepNetwork(predict_precision=predict_precision)
            .add_layer(weights.shape[0], kind=kind, add_constant_input=False)
            .add_layer(2, add_constant_input=False, volatility_parent=False)
            .install_weight_belief(prior_variance=0.5)
        )
        _set_weights(net, 1, weights)
        return _update_sweep(_prediction_sweep(net.state, x), y)

    state = swept(True)
    probabilities = np.asarray(state.layers[0].state.expected_mean)
    curvature = probabilities * (1.0 - probabilities)
    residual = np.asarray(y) - probabilities
    logit_variance = 0.5 * float(jnp.sum(x**2))

    e, s, h = synaptic_uncertainty_vectors(state)[1]
    np.testing.assert_allclose(h, x)
    np.testing.assert_allclose(
        s, curvature / (1.0 + curvature * logit_variance), rtol=1e-5
    )
    np.testing.assert_allclose(
        e, residual / (1.0 + curvature * logit_variance), rtol=1e-5, atol=1e-7
    )

    e, s, _ = synaptic_uncertainty_vectors(swept(False))[1]
    np.testing.assert_allclose(s, curvature, rtol=1e-5)
    np.testing.assert_allclose(e, residual, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("mean_field_updates", [False, True])
def test_evidence_above_a_categorical_layer(mean_field_updates):
    r"""The evidence of a hidden unit starts from the curvature of the likelihood.

    A categorical observed layer enters the update sweep with a precision of one per
    unit. The evidence of the hidden layer above it is carried from the curvature of
    the likelihood instead, :math:`\pi^y_b = A_b^2\, W_{\cdot b}^\top (F^{-1} +
    V)^{-1} W_{\cdot b}` with :math:`F` the Fisher information of the logits and
    :math:`V` their variance under the weight belief, which is below the difference
    :math:`\pi_b - \hat{\pi}_b` that the update sweep leaves. With
    ``mean_field_updates``, the vectors keep that difference.
    """
    net = (
        DeepNetwork(coupling_fn=jnp.tanh, mean_field_updates=mean_field_updates)
        .add_layer(3, kind="categorical")
        .add_layer(size=4, volatility_parent=False)
        .add_layer(size=2)
        .weight_initialisation("xavier", key=jax.random.key(2))
        .install_weight_belief(prior_variance=0.2)
    )
    swept = _update_sweep(
        _prediction_sweep(net.state, jnp.array([0.4, -0.9])), jnp.array([0.0, 1.0, 0.0])
    )
    hidden = swept.layers[1].state
    vectors = synaptic_uncertainty_vectors(swept)
    slope = 1.0 - jnp.tanh(hidden.expected_mean) ** 2
    probabilities = np.asarray(swept.layers[0].state.expected_mean, dtype=float)
    weights = np.asarray(swept.layers[1].weights_mean[:, :4], dtype=float)
    fisher = np.diag(probabilities) - np.outer(probabilities, probabilities)
    # Variance of the logits: the prior variance of the weights, over the parents and
    # the constant input.
    variance = 0.2 * (float(jnp.sum(jnp.tanh(hidden.expected_mean) ** 2)) + 1.0)
    attenuated = np.linalg.solve(np.eye(3) + variance * fisher, fisher)
    carried = slope**2 * np.diagonal(weights.T @ attenuated @ weights)
    swept_difference = hidden.precision - hidden.expected_precision
    assert np.all(np.asarray(carried) < 0.5 * np.asarray(swept_difference))

    evidence = swept_difference if mean_field_updates else carried
    softening = hidden.expected_precision / (hidden.expected_precision + evidence)
    e, s, _ = vectors[2]
    np.testing.assert_allclose(s, evidence * softening, rtol=1e-5)
    np.testing.assert_allclose(
        e,
        hidden.precision * (hidden.mean - hidden.expected_mean) * softening,
        rtol=1e-5,
        atol=1e-7,
    )


def test_evidence_of_a_softmax_is_the_hessian_of_its_likelihood():
    """With known weights, the evidence is the curvature of the log-likelihood.

    The reference is the diagonal of the Hessian of the categorical surprise with
    respect to the activations of the hidden layer, by automatic differentiation. The
    coupling function is the identity, so the slope is one.
    """
    x, y = jnp.array([0.4, -0.9]), jnp.array([0.0, 0.0, 1.0, 0.0])
    net = (
        DeepNetwork(predict_precision=False)
        .add_layer(4, kind="categorical")
        .add_layer(size=3, volatility_parent=False)
        .add_layer(size=2)
        .weight_initialisation("xavier", key=jax.random.key(5))
        .install_weight_belief(prior_variance=0.2)
    )
    swept = _update_sweep(_prediction_sweep(net.state, x), y)
    _, s, _ = synaptic_uncertainty_vectors(swept)[2]
    # Inverts s = expected * evidence / (expected + evidence).
    expected = swept.layers[1].state.expected_precision
    evidence = s * expected / (expected - s)
    weights = swept.layers[1].weights_mean

    def surprise(activations):
        logits = weights[:, :3] @ activations + weights[:, 3]
        return -jnp.sum(y * jax.nn.log_softmax(logits))

    hessian = jax.hessian(surprise)(swept.layers[1].state.expected_mean)
    np.testing.assert_allclose(evidence, jnp.diagonal(hessian), rtol=1e-4)


@pytest.mark.parametrize("predict_precision", [False, True])
def test_a_common_shift_of_the_logits_carries_no_evidence(predict_precision):
    """A parent that moves every logit alike does not change the probabilities.

    Adding a constant to the weights of a parent across the classes leaves the evidence
    of that parent unchanged, and equal weights give none.
    """
    x, y = jnp.array([0.4, -0.9]), jnp.array([0.0, 1.0, 0.0])
    weights = jnp.array([[0.3, -0.5, 0.7], [-0.2, 0.4, 0.7], [0.6, 0.1, 0.7]])

    def evidence(shift):
        net = (
            DeepNetwork(predict_precision=predict_precision)
            .add_layer(3, kind="categorical")
            .add_layer(size=3, volatility_parent=False, add_constant_input=False)
            .add_layer(size=2, add_constant_input=False)
            .weight_initialisation("xavier", key=jax.random.key(1))
            .install_weight_belief(prior_variance=0.2)
        )
        _set_weights(net, 1, weights + shift)
        swept = _update_sweep(_prediction_sweep(net.state, x), y)
        _, s, _ = synaptic_uncertainty_vectors(swept)[2]
        expected = swept.layers[1].state.expected_precision
        return np.asarray(s * expected / (expected - s))

    reference = evidence(0.0)
    assert np.all(reference[:2] > 1e-3)
    np.testing.assert_allclose(reference[2], 0.0, atol=1e-7)
    np.testing.assert_allclose(
        evidence(jnp.array([1.5, -2.0, 0.0])), reference, rtol=1e-3, atol=1e-7
    )


@pytest.mark.parametrize("feedforward_uncertainty", [False, True])
def test_prediction_adds_the_variance_of_the_weights(feedforward_uncertainty):
    """A hidden layer is predicted with the variance of its incoming weights.

    The variance of each weight multiplies the second moment of the coupled activation
    of its parent, which includes the variance of the parent when the parents propagate
    their uncertainty.
    """
    prior_variance = 0.25
    x = jnp.array([0.4, -0.9])

    def build(belief):
        net = (
            DeepNetwork(
                coupling_fn=jnp.tanh, feedforward_uncertainty=feedforward_uncertainty
            )
            .add_layer(size=2)
            .add_layer(size=3, volatility_parent=False)
            .add_layer(size=2, expected_precision=5.0, precision=5.0)
            .weight_initialisation("xavier", key=jax.random.key(3))
        )
        return (
            net.install_weight_belief(prior_variance=prior_variance) if belief else net
        )

    plain = _prediction_sweep(build(False).state, x).layers[1].state
    hidden = _prediction_sweep(build(True).state, x).layers[1].state

    second_moment = np.tanh(np.asarray(x)) ** 2
    if feedforward_uncertainty:
        second_moment = second_moment + (1.0 - np.tanh(np.asarray(x)) ** 2) ** 2 / 5.0
    # Three parents' activations and the constant input, the same for every child.
    weights_variance = prior_variance * (second_moment.sum() + 1.0)
    np.testing.assert_allclose(hidden.residual_variance, weights_variance, rtol=1e-5)
    np.testing.assert_allclose(
        1.0 / hidden.conditional_expected_precision,
        1.0 / plain.conditional_expected_precision + weights_variance,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        1.0 / hidden.expected_precision,
        1.0 / plain.expected_precision + weights_variance,
        rtol=1e-5,
    )
    np.testing.assert_allclose(hidden.expected_mean, plain.expected_mean)


def test_prediction_without_predicted_precisions_ignores_the_weights():
    """With frozen precisions the belief of the weights adds no variance."""

    def build(belief):
        net = (
            DeepNetwork(predict_precision=False)
            .add_layer(size=2)
            .add_layer(size=3)
            .add_layer(size=2)
            .weight_initialisation("xavier", key=jax.random.key(3))
        )
        return net.install_weight_belief(prior_variance=0.25) if belief else net

    x = jnp.array([0.4, -0.9])
    for plain, belief in zip(
        _prediction_sweep(build(False).state, x).layers,
        _prediction_sweep(build(True).state, x).layers,
    ):
        np.testing.assert_array_equal(
            plain.state.expected_precision, belief.state.expected_precision
        )


def test_carried_precision_leaves_the_variance_of_the_weights_out():
    """A layer carries its evidence on top of its precision without the weights.

    The next prediction adds the variance of the weights afresh, so carrying it would
    count it at every sample.
    """
    net = (
        DeepNetwork()
        .add_layer(size=2)
        .add_layer(size=3, volatility_parent=False, precision=2.0)
        .add_layer(size=2)
        .weight_initialisation("xavier", key=jax.random.key(4))
        .install_weight_belief(prior_variance=0.25)
    )
    swept = _update_sweep(
        _prediction_sweep(net.state, jnp.array([0.4, -0.9])), jnp.array([0.3, -0.5])
    )
    hidden = swept.layers[1].state
    assert np.all(np.asarray(hidden.residual_variance) > 0.0)
    carried = carry_precisions(swept).layers[1].state.precision
    evidence = hidden.precision - hidden.expected_precision
    np.testing.assert_allclose(carried, 2.0 + evidence, rtol=1e-5)


def test_resolve_learning_installs_the_belief_with_its_prior():
    """The rule reads its own vectors, and its prior is written on the layers."""
    dn = DeepNetwork().add_layer(size=2).add_layer(size=3)

    gradient_kind, settings = dn._resolve_learning(
        "synaptic_uncertainty", {"window": 100.0, "prior_variance": 0.25}
    )
    assert gradient_kind == "precision_weighted"
    assert settings.prior_precision == 4.0
    np.testing.assert_allclose(dn.state.layers[1].weights_precision_prior, 4.0)
    np.testing.assert_allclose(dn.state.layers[1].weights_precision_delta, 0.0)

    # A plain kind still passes through untouched, carrying no settings.
    assert dn._resolve_learning("standard", None) == ("standard", None)


def test_deepnetwork_integration():
    """Both learning paths carry the belief on the layers, not beside them.

    The sequential (fit) and batch-synchronous (batch_update) paths accumulate precision
    above the prior on the elements that hold weights, need no optimiser, and leave
    plain optax members working unchanged.
    """
    n_targets, n_h, n_input = 2, 3, 1
    np.random.seed(7)
    x = np.random.randn(8, n_input)
    y = np.random.randn(8, n_targets)
    kwargs = {"window": 100.0, "prior_variance": 0.1}

    def build():
        return (
            DeepNetwork()
            .add_layer(size=n_targets)
            .add_layer(size=n_h)
            .add_layer(size=n_input)
            .weight_initialisation("xavier", key=jax.random.key(0))
        )

    # Sequential path: the belief is installed on first use and no optimiser
    # state is created, since the rule takes its own step.
    dn = build()
    before = [layer.weights_mean for layer in dn.state.layers]
    dn.fit(x=x, y=y, learning_kind="synaptic_uncertainty", learning_kwargs=kwargs)
    assert dn.opt_state is None
    # One precision per weight: the belief sits on exactly the elements holding a
    # weight matrix, matches its shape, and only ever accumulates above the prior,
    # which the field stores as the delta over it.
    for elem, weights in zip(dn.state.layers, before):
        precision_delta = elem.weights_precision_delta
        assert (precision_delta is None) == (elem.weights_mean is None)
        if precision_delta is not None:
            assert precision_delta.shape == elem.weights_mean.shape
            assert bool(jnp.all(jnp.isfinite(precision_delta)))
            assert bool(jnp.all(precision_delta >= 0.0))
            assert bool(jnp.any(precision_delta > 1e-6))
            assert bool(jnp.any(elem.weights_mean != weights))
            np.testing.assert_allclose(elem.weights_precision_prior, 10.0)
    assert bool(jnp.all(jnp.isfinite(dn.predict(np.array([[0.5]])))))

    # Batched path.
    dn_batch = build()
    dn_batch.batch_update(
        x, y, learning_kind="synaptic_uncertainty", learning_kwargs=kwargs
    )
    for elem in dn_batch.state.layers[1:]:
        assert bool(jnp.any(elem.weights_precision_delta > 1e-6))
        assert bool(jnp.all(jnp.isfinite(elem.weights_mean)))

    # Plain optax path is untouched, and carries no belief.
    dn_sgd = build()
    dn_sgd.fit(x=x, y=y, optimiser=optax.sgd(0.1))
    assert all(elem.weights_precision_delta is None for elem in dn_sgd.state.layers)
    assert bool(jnp.all(jnp.isfinite(dn_sgd.predict(np.array([[0.5]])))))

    # A gradient kind without an optimiser is refused rather than silently idle.
    with pytest.raises(ValueError, match="needs an optimiser"):
        build().fit(x=x, y=y)
    # learning_kwargs is only meaningful for the belief rules.
    with pytest.raises(ValueError, match="only used by"):
        build().fit(x=x, y=y, optimiser=optax.sgd(0.1), learning_kwargs=kwargs)


def test_install_weight_belief_keeps_the_accumulated_precision():
    """The belief can be installed ahead of the first fit, and its prior changed."""
    net = (
        DeepNetwork()
        .add_layer(size=2)
        .add_layer(size=3)
        .weight_initialisation("xavier", key=jax.random.key(0))
    )
    assert all(elem.weights_precision_delta is None for elem in net.state.layers)
    assert all(elem.weights_precision_prior is None for elem in net.state.layers)

    net.install_weight_belief()
    bottom, layer = net.state.layers
    assert bottom.weights_precision_delta is None  # it holds no weights
    np.testing.assert_allclose(layer.weights_precision_delta, 0.0)
    np.testing.assert_allclose(layer.weights_precision_prior, 1.0)
    assert layer.weights_precision_delta.shape == layer.weights_mean.shape

    # Installing again leaves an accumulated belief and its prior alone.
    net.state = dataclasses.replace(
        net.state,
        layers=(
            bottom,
            dataclasses.replace(
                layer,
                weights_precision_delta=jnp.full_like(layer.weights_mean, 2.5),
                weights_precision_prior=jnp.asarray(3.0),
            ),
        ),
    )
    net.install_weight_belief()
    np.testing.assert_allclose(net.state.layers[1].weights_precision_delta, 2.5)
    np.testing.assert_allclose(net.state.layers[1].weights_precision_prior, 3.0)

    # A prior variance replaces the prior and keeps the accumulated precision.
    net.install_weight_belief(prior_variance=0.5)
    np.testing.assert_allclose(net.state.layers[1].weights_precision_delta, 2.5)
    np.testing.assert_allclose(net.state.layers[1].weights_precision_prior, 2.0)

    with pytest.raises(ValueError, match="hold no weight matrix"):
        net.install_weight_belief(layers=[0])
    with pytest.raises(ValueError, match="prior_variance"):
        net.install_weight_belief(prior_variance=0.0)


@pytest.mark.parametrize("kind", ["binary", "categorical"])
@pytest.mark.parametrize("mask", [None, [1.0, 0.0, 1.0]])
def test_batch_step_sums_the_samples(kind, mask):
    """A batch adds the curvature of every sample, weighted by its sample weight.

    On a clamped discrete layer whose weights are known to the sweeps, the curvature of
    a sample is the diagonal of the Hessian of its negative log-likelihood, and the step
    adds their sum over the batch.
    """
    x = jnp.array([[0.0, 0.5], [2.0, 1.0], [-1.0, 0.5]])
    if kind == "binary":
        weights = jnp.array([[0.8, -0.3]])
        targets = jnp.array([[0.0], [1.0], [0.0]])
    else:
        weights = jnp.array([[0.2, -0.7], [1.1, 0.3], [-0.4, 0.8]])
        targets = jax.nn.one_hot(jnp.array([0, 2, 1]), 3)
    row_weights = jnp.ones(3) if mask is None else jnp.asarray(mask)

    def negative_log_likelihood(flat_weights):
        logits = x @ flat_weights.reshape(weights.shape).T
        if kind == "binary":
            per_row = (jax.nn.softplus(logits) - targets * logits).sum(axis=-1)
        else:
            per_row = jax.scipy.special.logsumexp(logits, axis=-1) - (
                targets * logits
            ).sum(axis=-1)
        return (row_weights * per_row).sum()

    hessian = jax.hessian(negative_log_likelihood)(weights.reshape(-1))
    net = (
        DeepNetwork(predict_precision=False)
        .add_layer(
            weights.shape[0],
            kind=kind,
            add_constant_input=False,
            volatility_parent=False,
        )
        .add_layer(2, add_constant_input=False, volatility_parent=False)
    )
    _set_weights(net, 1, weights)
    net.batch_update(
        x,
        targets,
        learning_kind="synaptic_uncertainty",
        learning_kwargs={"window": float("inf")},
        update_precisions=False,
        sample_weight=None if mask is None else row_weights,
    )
    np.testing.assert_allclose(
        net.state.layers[1].weights_precision_delta,
        jnp.diag(hessian).reshape(weights.shape),
        rtol=2e-5,
        atol=1e-7,
    )


def test_zero_total_weight_keeps_the_prior_dynamics():
    """Without data, the weight belief still decays and reverts towards its prior."""
    net = (
        DeepNetwork()
        .add_layer(1, kind="binary", add_constant_input=False, volatility_parent=False)
        .add_layer(1, add_constant_input=False, volatility_parent=False)
        .install_weight_belief()
    )
    parent = dataclasses.replace(
        net.state.layers[1], weights_precision_delta=jnp.array([[2.0]])
    )
    net.state = dataclasses.replace(net.state, layers=(net.state.layers[0], parent))
    net.batch_update(
        jnp.array([[0.0], [2.0]]),
        jnp.array([[0.0], [1.0]]),
        sample_weight=jnp.zeros(2),
        learning_kind="synaptic_uncertainty",
        learning_kwargs={"window": 10.0},
        update_precisions=False,
    )
    # The precision above the prior loses a tenth, and the mean reverts by the prior
    # precision over the window, divided by the updated precision.
    np.testing.assert_allclose(net.state.layers[1].weights_precision_delta, [[1.8]])
    np.testing.assert_allclose(
        net.state.layers[1].weights_mean, [[1.0 - (1.0 / 10.0) / 2.8]], rtol=1e-6
    )


def _pipeline_weight_beliefs(stacked, weight_reuse):
    """Weight means and precisions of every slice after one fused pipeline step."""
    net = DeepNetwork(coupling_fn=jnp.tanh).add_layer(
        2, kind="categorical", add_constant_input=False, volatility_parent=False
    )
    kwargs = dict(add_constant_input=False, volatility_parent=False, precision=2.0)
    if stacked:
        net.add_layer_stack([2] * 5, **kwargs)
    else:
        for _ in range(5):
            net.add_layer(2, **kwargs)
    net = net.add_layer(2, **kwargs).weight_initialisation(
        "xavier", key=jax.random.key(7)
    )
    assert stacked == any(isinstance(layer, LayerStack) for layer in net.state.layers)
    pipeline = FusedPipeline(
        DeepNetworkAdapter(
            net,
            learning_kind="synaptic_uncertainty",
            learning_kwargs={"window": 100.0},
            update_precisions=False,
            weight_reuse=weight_reuse,
        ),
        error_normalisation="rows",
    )
    pipeline.step(
        jnp.array([[0.5, -0.1], [1.3, 0.4], [-0.8, 0.7]]),
        jax.nn.one_hot(jnp.array([0, 1, 0]), 2),
    )
    pipeline.merge()
    beliefs = []
    for layer in net.state.layers:
        if layer.weights_mean is None:
            continue
        pairs = (layer.weights_mean, layer.weights_precision_delta)
        beliefs.extend(zip(*pairs) if isinstance(layer, LayerStack) else [pairs])
    return beliefs


def test_a_layer_stack_learns_as_its_unrolled_layers():
    """A LayerStack learns as its unrolled layers, and the rule ignores weight reuse.

    The prediction of every slice carries the variance of the weights of the stack, and
    the rule sums over the rows it is fed, so the reuse count changes nothing.
    """
    stacked = _pipeline_weight_beliefs(True, 3.0)
    unrolled = _pipeline_weight_beliefs(False, 3.0)
    single_use = _pipeline_weight_beliefs(True, 1.0)
    assert len(stacked) == len(unrolled) == len(single_use) == 6
    for (w, p), (w_ref, p_ref), (w_one, p_one) in zip(stacked, unrolled, single_use):
        assert float(jnp.max(p)) > 0.0
        np.testing.assert_allclose(w, w_ref, rtol=2e-4, atol=1e-7)
        np.testing.assert_allclose(p, p_ref, rtol=2e-4, atol=1e-9)
        np.testing.assert_allclose(w, w_one, rtol=1e-6)
        np.testing.assert_allclose(p, p_one, rtol=1e-6)


def test_precision_gradient_descends_the_surprise_through_the_precision():
    """The precision gradient is that of the surprise with the errors held fixed.

    The surprise of the observations is rebuilt from the marginal predicted precisions
    that the rule reads after a pair of sweeps, and differentiated by finite
    differences. With the setting, the step of every mean is the step without it less
    the learning rate times the gradient over the updated precision.
    """
    x, y = jnp.array([0.4, -0.9]), jnp.array([0.3, -0.5])

    def build():
        return (
            DeepNetwork(coupling_fn=jnp.tanh, feedforward_uncertainty=True)
            .add_layer(size=2, precision=3.0, expected_precision=3.0)
            .add_layer(size=4, volatility_parent=False)
            .add_layer(size=2)
            .weight_initialisation("xavier", key=jax.random.key(2))
            .install_weight_belief(prior_variance=0.2)
        )

    state = build().state

    def predict(weights):
        layers = (state.layers[0],) + tuple(
            dataclasses.replace(layer, weights_mean=matrix)
            for layer, matrix in zip(state.layers[1:], weights)
        )
        return _prediction_sweep(dataclasses.replace(state, layers=layers), x)

    weights = tuple(layer.weights_mean for layer in state.layers[1:])
    swept = _update_sweep(predict(weights), y)
    gradients = synaptic_uncertainty_precision_gradients(swept, predict)
    assert gradients[0] is None
    error = swept.layers[0].state.mean - swept.layers[0].state.expected_mean

    def surprise(weights):
        precision = synaptic_uncertainty_vectors(_update_sweep(predict(weights), y))[1][
            1
        ]
        return 0.5 * jnp.sum(precision * error**2 - jnp.log(precision))

    step = 1e-3 if weights[0].dtype == jnp.float32 else 1e-6
    for index, (matrix, gradient) in enumerate(zip(weights, gradients[1:])):
        assert float(jnp.max(jnp.abs(gradient))) > 0.0
        for entry in [(0, 0), (1, 1)]:
            shift = jnp.zeros_like(matrix).at[entry].set(step)
            above = weights[:index] + (matrix + shift,) + weights[index + 1 :]
            below = weights[:index] + (matrix - shift,) + weights[index + 1 :]
            np.testing.assert_allclose(
                gradient[entry],
                (surprise(above) - surprise(below)) / (2 * step),
                rtol=2e-2,
                atol=1e-5,
            )

    kwargs = {"window": 50.0, "prior_variance": 0.2, "learning_rate": 2.0}
    plain, with_gradient = build(), build()
    plain.fit(
        x=x[None],
        y=y[None],
        learning_kind="synaptic_uncertainty",
        learning_kwargs=kwargs,
    )
    with_gradient.fit(
        x=x[None],
        y=y[None],
        learning_kind="synaptic_uncertainty",
        learning_kwargs={**kwargs, "precision_gradient": True},
    )
    for layer, reference, gradient in zip(
        with_gradient.state.layers[1:], plain.state.layers[1:], gradients[1:]
    ):
        np.testing.assert_allclose(
            layer.weights_precision_delta, reference.weights_precision_delta
        )
        np.testing.assert_allclose(
            layer.weights_mean - reference.weights_mean,
            -2.0 * gradient / (5.0 + layer.weights_precision_delta),
            rtol=1e-3,
            atol=1e-6,
        )

    # The batch-synchronous path does not run the prediction sweep per weight.
    with pytest.raises(NotImplementedError, match="online"):
        build().batch_update(
            x=np.asarray(x[None]),
            y=np.asarray(y[None]),
            learning_kind="synaptic_uncertainty",
            learning_kwargs={**kwargs, "precision_gradient": True},
        )
