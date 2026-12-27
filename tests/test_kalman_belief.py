# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

r"""The Kalman weight belief of ``learning_kind="kalman"``.

Every weight matrix carries a Gaussian belief with a Kronecker-factored precision, and a
learning step is the Bayesian update of that belief by the samples of the step.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from pyhgf.model import DeepNetwork, DeepNetworkAdapter, FusedPipeline
from pyhgf.model.transplant import from_feedforward
from pyhgf.typing.vectorised import LayerStack
from pyhgf.updates.vectorised.learning import (
    kalman_increment_vectors,
    kalman_projection,
    resolve_kalman_settings,
)
from pyhgf.utils.vectorised_belief_propagation import prediction_sweep, update_sweep

try:
    from jax import enable_x64
except ImportError:  # jax releases exporting it from jax.experimental only
    from jax.experimental import enable_x64


@pytest.mark.parametrize("mode", ["batch", "online"])
def test_kalman_belief_is_bayesian_linear_regression(mode):
    r"""With known predictors and one noise precision, the belief is the exact posterior.

    The weights :math:`W` of an observed layer :math:`y = W h + \varepsilon`, with
    :math:`h` the clamped predictors and a one for the bias, have the prior precision
    :math:`\pi_p` around their initial value and the posterior precision
    :math:`I \otimes (\pi_p I + \pi_y \sum_t h_t h_t^\top)`. The belief reaches the
    posterior mean and that precision whether the samples come in one batch or one
    by one, without forgetting and without a trust region.
    """
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 3))
    observation_precision, prior = 2.0, 0.7
    settings = {"memory": float("inf"), "prior_precision": prior, "trust_region": None}

    with enable_x64(True):
        # An observed layer of 3 units predicted from 5 predictors, whose precision
        # is high enough for them to count as known.
        net = DeepNetwork(coupling_fn="identity", feedforward_uncertainty=True)
        net.add_layer(
            size=3,
            precision=observation_precision,
            expected_precision=observation_precision,
            volatility_parent=False,
        )
        net.add_layer(
            size=5, precision=1e12, expected_precision=1e12, volatility_parent=False
        )
        net = net.weight_initialisation("xavier", key=jax.random.key(1))
        start = np.asarray(net.state.layers[1].weights_mean)
        if mode == "batch":
            net.batch_update(
                x,
                y,
                learning_kind="kalman",
                learning_kwargs=settings,
                update_precisions=False,
            )
        else:
            net.fit(x, y, learning_kind="kalman", learning_kwargs=settings)
        layer = net.state.layers[1]

        h = np.concatenate([x, np.ones((40, 1))], axis=1)
        precision = prior * np.eye(6) + observation_precision * h.T @ h
        expected = start + observation_precision * (
            y - h @ start.T
        ).T @ h @ np.linalg.inv(precision)
        np.testing.assert_allclose(layer.weights_mean, expected, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(
            np.kron(layer.weights_output_factor, layer.weights_input_factor),
            np.kron(np.eye(3), precision),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(layer.weights_prior_precision, prior)


@pytest.mark.parametrize("categorical", [False, True], ids=["diagonal", "categorical"])
def test_kalman_projection_is_a_stationary_point(categorical):
    r"""The projected factors satisfy the two equations of the closest Kronecker product.

    With :math:`A_t = \operatorname{diag}(d_t) - p_t p_t^\top` and
    :math:`B_t = h_t h_t^\top`, the Kronecker product :math:`\Omega' \otimes \Gamma'`
    closest to :math:`\Omega \otimes \Gamma + \sum_t \omega_t A_t \otimes B_t` has
    :math:`n_b \Omega' = \Omega \operatorname{tr}(\Gamma'^{-1}\Gamma) + \sum_t \omega_t
    A_t \operatorname{tr}(\Gamma'^{-1} B_t)` and the symmetric equation for
    :math:`\Gamma'`, with :math:`\operatorname{tr}(\Omega'^{-1}\Omega) = n_a`.
    """
    rng = np.random.default_rng(1)
    n_child, n_in, batch = 4, 6, 9
    h = rng.normal(size=(batch, n_in))
    weights = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    if categorical:
        logits = rng.normal(size=(batch, n_child))
        d = p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        root = rng.normal(size=(n_child, n_child))
        output = root @ root.T + n_child * np.eye(n_child)
        terms = [np.diag(d_t) - np.outer(d_t, d_t) for d_t in d]
    else:
        d, p = rng.lognormal(0.0, 1.5, size=(batch, n_child)), None
        output = np.diag(rng.uniform(0.5, 2.0, size=n_child))
        terms = [np.diag(d_t) for d_t in d]
    root = rng.normal(size=(n_in, n_in))
    input_ = root @ root.T + n_in * np.eye(n_in)

    with enable_x64(True):
        new_output, new_input = kalman_projection(
            jnp.asarray(output),
            jnp.asarray(input_),
            jnp.asarray(d),
            None if p is None else jnp.asarray(p),
            jnp.asarray(h),
            jnp.asarray(weights),
            iterations=200,
        )
    new_output, new_input = np.asarray(new_output), np.asarray(new_input)
    assert np.all(np.linalg.eigvalsh(new_output) > 0)
    assert np.all(np.linalg.eigvalsh(new_input) > 0)

    input_inverse, output_inverse = np.linalg.inv(new_input), np.linalg.inv(new_output)
    np.testing.assert_allclose(np.trace(output_inverse @ output), n_child, rtol=1e-9)
    expected_output = output * np.trace(input_inverse @ input_) + sum(
        w * term * (h_t @ input_inverse @ h_t)
        for w, term, h_t in zip(weights, terms, h)
    )
    np.testing.assert_allclose(n_in * new_output, expected_output, rtol=1e-8)
    expected_input = input_ * np.trace(output_inverse @ output) + sum(
        w * np.outer(h_t, h_t) * np.trace(output_inverse @ term)
        for w, term, h_t in zip(weights, terms, h)
    )
    np.testing.assert_allclose(n_child * new_input, expected_input, rtol=1e-8)


def test_kalman_projection_is_exact_for_one_output_term():
    """When every sample has the same output term, one iteration gives the exact sum."""
    rng = np.random.default_rng(2)
    n_child, n_in, batch = 3, 5, 7
    h = rng.normal(size=(batch, n_in))
    d = np.tile(rng.uniform(0.5, 3.0, size=n_child), (batch, 1))
    output = np.diag(d[0]) * 0.8
    input_ = 1.3 * np.eye(n_in)
    with enable_x64(True):
        new_output, new_input = kalman_projection(
            jnp.asarray(output),
            jnp.asarray(input_),
            jnp.asarray(d),
            None,
            jnp.asarray(h),
            jnp.ones(batch),
            iterations=1,
        )
    np.testing.assert_allclose(
        np.kron(new_output, new_input),
        np.kron(output, input_) + np.kron(np.diag(d[0]), h.T @ h),
        rtol=1e-9,
    )
    # A batch that carries no observation changes nothing.
    with enable_x64(True):
        same_output, same_input = kalman_projection(
            jnp.asarray(output),
            jnp.asarray(input_),
            jnp.asarray(d),
            None,
            jnp.asarray(h),
            jnp.zeros(batch),
        )
    np.testing.assert_array_equal(same_output, output)
    np.testing.assert_array_equal(same_input, input_)


def test_kalman_vectors_are_the_derivatives_of_the_marginal_likelihood():
    r"""On a chain of linear units, the vectors give the gradient and its curvature.

    The observation of a chain input -> h2 -> h1 -> y is Gaussian given the predictor,
    with the mean :math:`w_1 w_2 w_3 x` and a variance :math:`C` that sums the noise of
    every layer. With :math:`C` held at the current weights, the vectors ``(e, d, h)``
    of each weight give the derivative of its logarithm, :math:`e\, h`, and the Gauss-
    Newton curvature, :math:`d\, h^2`.
    """
    weights = {1: 1.3, 2: -0.8, 3: 1.6}
    own = {1: 2.0, 2: 0.5}
    observation, x, y = 3.0, 0.7, 2.5

    with enable_x64(True):
        net = DeepNetwork(
            coupling_fn=lambda v: v, tonic_volatility=True, feedforward_uncertainty=True
        )
        layer = {
            "volatility_parent": False,
            "tonic_volatility": -40.0,
            "add_constant_input": False,
        }
        net.add_layer(size=1, precision=observation, **layer)
        for k in (1, 2):
            net.add_layer(size=1, precision=own[k], **layer)
        net.add_layer(
            size=1,
            precision=1e12,
            expected_precision=1e12,
            conditional_expected_precision=1e12,
            **layer,
        )
        layers = list(net.state.layers)
        for k in (1, 2, 3):
            layers[k] = dataclasses.replace(
                layers[k], weights_mean=jnp.array([[weights[k]]])
            )
        state = dataclasses.replace(net.state, layers=tuple(layers))
        swept = update_sweep(prediction_sweep(state, jnp.array([x])), jnp.array([y]))
        vectors = kalman_increment_vectors(swept)

        variance = (
            1 / observation
            + weights[1] ** 2 / own[1]
            + (weights[1] * weights[2]) ** 2 / own[2]
        )

        def log_likelihood(w):
            return -0.5 * (y - w[0] * w[1] * w[2] * x) ** 2 / variance

        values = jnp.array([weights[1], weights[2], weights[3]])
        gradient = jax.grad(log_likelihood)(values)
        jacobian = jax.grad(lambda w: w[0] * w[1] * w[2] * x)(values)
        for k in (1, 2, 3):
            e, d, p, h = vectors[k]
            assert p is None
            np.testing.assert_allclose(e[0] * h[0], gradient[k - 1], rtol=1e-6)
            np.testing.assert_allclose(
                d[0] * h[0] ** 2, jacobian[k - 1] ** 2 / variance, rtol=1e-6
            )


def _small_network(kind="volatile"):
    """Build a 2 <- 3 <- 2 network with a leaky rectified hidden layer."""
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu, feedforward_uncertainty=True)
        .add_layer(size=2, volatility_parent=False, kind=kind)
        .add_layer(size=3, volatility_parent=False)
        .add_layer(size=2, volatility_parent=False)
    )
    return net.weight_initialisation("he", key=jax.random.key(3))


def test_kalman_batch_of_one_is_the_online_step():
    """A batch of one sample advances weights and factors as the online step does."""
    online, batch = _small_network(), _small_network()
    x = jnp.array([[0.4, -1.2]])
    y = jnp.array([[0.7, -0.3]])
    settings = {"memory": 4.0}
    online.fit(
        x,
        y,
        learning_kind="kalman",
        learning_kwargs=settings,
        check_gradient_health=False,
    )
    batch.batch_update(x, y, learning_kind="kalman", learning_kwargs=settings)
    for a, b in zip(online.state.layers[1:], batch.state.layers[1:]):
        assert not np.allclose(a.weights_input_factor, np.eye(a.weights_mean.shape[1]))
        np.testing.assert_allclose(a.weights_mean, b.weights_mean, rtol=1e-5)
        np.testing.assert_allclose(
            a.weights_output_factor, b.weights_output_factor, rtol=1e-5
        )
        np.testing.assert_allclose(
            a.weights_input_factor, b.weights_input_factor, rtol=1e-5, atol=1e-7
        )


def test_kalman_step_stays_short_of_the_observation():
    """One step moves a prediction towards its observation and not past it."""
    # An observed layer of 3 units predicted from 5 predictors, whose precision is high
    # enough for them to count as known.
    net = DeepNetwork(coupling_fn="identity", feedforward_uncertainty=True)
    net.add_layer(
        size=3, precision=1.0, expected_precision=1.0, volatility_parent=False
    )
    net.add_layer(
        size=5, precision=1e12, expected_precision=1e12, volatility_parent=False
    )
    net = net.weight_initialisation("xavier", key=jax.random.key(1))
    x = jnp.array([[0.3, -0.8, 1.1, 0.2, -0.5]])
    y = jnp.array([[1.5, -2.0, 0.4]])
    before = np.asarray(net.predict(x))
    net.batch_update(x, y, learning_kind="kalman", update_precisions=False)
    after = np.asarray(net.predict(x))
    moved = (after - before) / (np.asarray(y) - before)
    assert np.all(moved > 0.0)
    assert np.all(moved < 1.0)


@pytest.mark.parametrize(
    "settings, passes",
    [({}, 10), ({"curvature": "bound", "trust_region": None}, 1)],
    ids=["defaults", "bound without a trust region"],
)
def test_kalman_learning_with_a_categorical_layer(settings, passes):
    """The belief learns a separable classification and keeps its factors positive.

    With the default trust region a step changes the predictions by a bounded amount, so
    the 10 batches are presented 10 times. With the curvature bound and no trust region
    one presentation is enough.
    """
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=200)
    x = rng.normal(size=(200, 2)) + 2.5 * (2 * labels[:, None] - 1)
    y = np.eye(2)[labels]
    net = _small_network(kind="categorical")
    for _ in range(passes):
        for start in range(0, 200, 20):
            net.batch_update(
                x[start : start + 20],
                y[start : start + 20],
                learning_kind="kalman",
                learning_kwargs=settings,
                update_precisions=False,
            )
    accuracy = np.mean(np.argmax(np.asarray(net.predict(x)), axis=1) == labels)
    assert accuracy > 0.95
    for layer in net.state.layers[1:]:
        assert np.isfinite(np.asarray(layer.weights_mean)).all()
        assert np.all(np.linalg.eigvalsh(np.asarray(layer.weights_output_factor)) > 0)
        assert np.all(np.linalg.eigvalsh(np.asarray(layer.weights_input_factor)) > 0)
    # The output factor of the weights into the categorical layer is a full matrix.
    head = np.asarray(net.state.layers[1].weights_output_factor)
    assert abs(head[0, 1]) > 0


def test_kalman_samples_without_weight_carry_no_evidence():
    """A sample of weight zero changes neither the weights nor the belief."""
    x = jnp.array([[0.4, -1.2], [1.0, 0.3], [-0.6, 0.9]])
    y = jnp.array([[0.7, -0.3], [0.1, 0.5], [-1.1, 0.2]])
    masked, alone = _small_network(), _small_network()
    masked.batch_update(
        x, y, learning_kind="kalman", sample_weight=jnp.array([1.0, 0.0, 0.0])
    )
    alone.batch_update(x[:1], y[:1], learning_kind="kalman")
    for a, b in zip(masked.state.layers[1:], alone.state.layers[1:]):
        np.testing.assert_allclose(a.weights_mean, b.weights_mean, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(
            a.weights_input_factor, b.weights_input_factor, rtol=1e-5, atol=1e-7
        )

    untouched = _small_network()
    before = [np.asarray(layer.weights_mean) for layer in untouched.state.layers[1:]]
    untouched.batch_update(
        x,
        y,
        learning_kind="kalman",
        sample_weight=jnp.zeros(3),
        update_precisions=False,
    )
    for layer, start in zip(untouched.state.layers[1:], before):
        np.testing.assert_array_equal(layer.weights_mean, start)
        np.testing.assert_allclose(
            layer.weights_input_factor,
            layer.weights_prior_precision * np.eye(start.shape[1]),
            rtol=1e-6,
        )


def test_kalman_in_a_fused_pipeline():
    """A fused pipeline part steps as ``batch_update`` does on the same network."""
    rng = np.random.default_rng(4)
    k1, k2 = random.split(random.key(5))
    fc1 = eqx.nn.Linear(6, 12, key=k1)
    fc2 = eqx.nn.Linear(12, 6, key=k2)
    x = jnp.asarray(rng.normal(size=(5, 6)))
    y = jnp.asarray(rng.normal(size=(5, 6)))
    layer = dict(volatility_parent=False, precision=10.0, expected_precision=10.0)
    leaf = dict(volatility_parent=False)
    settings = {"memory": 5.0}

    def build():
        return from_feedforward(fc1, fc2, leaf_kwargs=leaf, layer_kwargs=layer)

    fused = FusedPipeline(
        DeepNetworkAdapter(build(), learning_kind="kalman", learning_kwargs=settings)
    )
    fused.step(x, y)
    reference = build()
    reference.batch_update(
        x, y, learning_kind="kalman", learning_kwargs=settings, update_precisions=False
    )
    initial = build().state.layers[1:]
    for a, b, start in zip(
        fused.state[0].layers[1:], reference.state.layers[1:], initial
    ):
        assert not np.allclose(a.weights_mean, start.weights_mean)
        np.testing.assert_allclose(a.weights_mean, b.weights_mean, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(
            a.weights_input_factor, b.weights_input_factor, rtol=1e-4, atol=1e-6
        )


def test_kalman_forgetting_keeps_the_prior_in_both_factors():
    r"""A direction of the output factor that no sample informs keeps its precision.

    A categorical layer gives no precision to the direction that adds one constant to
    every logit. With forgetting, the prior of the weights enters both factors at every
    step, and the output factor keeps an eigenvalue along that direction; with the
    forgetting of the input factor alone it decays geometrically. The two equations of
    the closest Kronecker product hold with the prior among the terms.
    """
    rng = np.random.default_rng(3)
    n_child, n_in, batch, prior, forgetting = 4, 5, 8, 0.5, 0.2
    ones = np.ones(n_child) / np.sqrt(n_child)

    with enable_x64(True):
        output, input_ = jnp.eye(n_child), prior * jnp.eye(n_in)
        for _ in range(60):
            logits = rng.normal(size=(batch, n_child))
            probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            h = rng.normal(size=(batch, n_in))
            previous = (np.asarray(output), np.asarray(input_))
            output, input_ = kalman_projection(
                output,
                input_,
                jnp.asarray(probabilities),
                jnp.asarray(probabilities),
                jnp.asarray(h),
                jnp.ones(batch),
                iterations=100,
                prior_precision=prior,
                forgetting=forgetting,
            )
    output, input_ = np.asarray(output), np.asarray(input_)
    # The uninformed direction holds a precision of the order of the prior.
    held = (ones @ output @ ones) * np.trace(input_) / n_in
    assert 0.1 * prior < held < 10 * prior

    # Stationarity of the last step, with the old belief and the prior as terms.
    old_output, old_input = previous
    terms = [
        (1 - forgetting, old_output, old_input),
        (forgetting * prior, np.eye(n_child), np.eye(n_in)),
    ] + [
        (1.0, np.diag(p_t) - np.outer(p_t, p_t), np.outer(h_t, h_t))
        for p_t, h_t in zip(probabilities, h)
    ]
    output_inverse, input_inverse = np.linalg.inv(output), np.linalg.inv(input_)
    np.testing.assert_allclose(
        n_in * output,
        sum(w * a * np.trace(input_inverse @ b) for w, a, b in terms),
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        n_child * input_,
        sum(w * b * np.trace(output_inverse @ a) for w, a, b in terms),
        rtol=1e-7,
    )


def test_kalman_curvature_bound_dominates_the_fisher_information():
    r"""The bound of a categorical layer is above its Fisher information everywhere.

    With ``curvature="bound"`` the vectors of a clamped categorical layer give
    :math:`\tfrac12 (I - \mathbf{1}\mathbf{1}^\top / K)`, which exceeds
    :math:`\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top` for every
    :math:`\mathbf{p}`; a binary layer gives :math:`1/4`.
    """
    net = _small_network(kind="categorical")
    x, y = jnp.array([0.4, -1.2]), jnp.array([0.0, 1.0])
    swept = update_sweep(prediction_sweep(net.state, x), y)
    e_fisher, d_fisher, p_fisher, h_fisher = kalman_increment_vectors(swept)[1]
    e, d, p, h = kalman_increment_vectors(swept, "bound")[1]
    np.testing.assert_array_equal(e, e_fisher)
    np.testing.assert_array_equal(h, h_fisher)
    bound = np.diag(d) - np.outer(p, p)
    np.testing.assert_allclose(
        bound, 0.5 * (np.eye(2) - np.ones((2, 2)) / 2), atol=1e-7
    )
    rng = np.random.default_rng(0)
    for _ in range(20):
        logits = 3.0 * rng.normal(size=6)
        probabilities = np.exp(logits) / np.exp(logits).sum()
        fisher = np.diag(probabilities) - np.outer(probabilities, probabilities)
        gap = 0.5 * (np.eye(6) - np.ones((6, 6)) / 6) - fisher
        assert np.linalg.eigvalsh(gap).min() > -1e-12

    binary = _small_network(kind="binary")
    swept = update_sweep(prediction_sweep(binary.state, x), jnp.array([0.0, 1.0]))
    _, d, p, _ = kalman_increment_vectors(swept, "bound")[1]
    assert p is None
    np.testing.assert_allclose(d, 0.25)


@pytest.mark.parametrize("curvature", ["fisher", "bound"])
def test_kalman_evidence_above_a_categorical_layer(curvature):
    r"""The evidence of a hidden unit starts from the curvature of the likelihood.

    Above a clamped categorical layer with the curvature :math:`C = \operatorname{diag}
    (d) - p p^\top`, the hidden unit :math:`b` receives the evidence
    :math:`\pi^y_b = A_b^2\, \mathbf{w}_b^\top C\, \mathbf{w}_b`, and its vectors are
    :math:`\hat{\pi}_b \pi^y_b / (\hat{\pi}_b + \pi^y_b)` and
    :math:`\hat{\pi}_b \pi_b \delta_b / (\hat{\pi}_b + \pi^y_b)`. With the Fisher
    information, the evidence is below the difference :math:`\pi_b - \hat{\pi}_b` that
    the update sweep leaves, which counts every unit of the layer as an observation
    of precision one.
    """
    net = (
        DeepNetwork(coupling_fn=jnp.tanh, feedforward_uncertainty=True)
        .add_layer(size=3, kind="categorical")
        .add_layer(size=4, volatility_parent=False)
        .add_layer(size=2, volatility_parent=False)
        .weight_initialisation("xavier", key=jax.random.key(3))
    )
    swept = update_sweep(
        prediction_sweep(net.state, jnp.array([0.4, -1.2])), jnp.array([0.0, 1.0, 0.0])
    )
    hidden = swept.layers[1].state
    vectors = kalman_increment_vectors(swept, curvature)
    _, d, p, _ = vectors[1]
    weights = swept.layers[1].weights_mean[:, :4]
    slope = 1.0 - jnp.tanh(hidden.expected_mean) ** 2
    evidence = slope**2 * jnp.einsum(
        "ab,ac,cb->b", weights, jnp.diag(d) - jnp.outer(p, p), weights
    )
    if curvature == "fisher":
        difference = hidden.precision - hidden.expected_precision
        assert np.all(np.asarray(evidence) < 0.8 * np.asarray(difference))

    softening = hidden.expected_precision / (hidden.expected_precision + evidence)
    e, d_hidden, p_hidden, _ = vectors[2]
    assert p_hidden is None
    np.testing.assert_allclose(d_hidden, evidence * softening, rtol=1e-5)
    np.testing.assert_allclose(
        e,
        hidden.precision * (hidden.mean - hidden.expected_mean) * softening,
        rtol=1e-5,
        atol=1e-7,
    )


def test_kalman_evidence_above_a_continuous_layer_is_that_of_the_sweep():
    """Above a continuous observed layer, the evidence is that of the update sweep.

    The difference of the two precisions of the sweep is taken in 64-bit arithmetic:
    it is the less accurate of the two forms when the evidence is small.
    """
    with enable_x64(True):
        net = _small_network()
        swept = update_sweep(
            prediction_sweep(net.state, jnp.array([0.4, -1.2])), jnp.array([0.3, -0.5])
        )
        hidden = swept.layers[1].state
        e, d, p, _ = kalman_increment_vectors(swept)[2]
        assert p is None
        np.testing.assert_allclose(
            d,
            hidden.expected_precision
            * (1.0 - hidden.expected_precision / hidden.precision),
            rtol=1e-8,
        )
        np.testing.assert_allclose(
            e,
            hidden.expected_precision * (hidden.mean - hidden.expected_mean),
            rtol=1e-10,
        )


def test_kalman_trust_region_bounds_the_step():
    """A binding trust region scales the step with its square root.

    Without a trust region the same step moves the weights further.
    """
    x = jnp.array([[0.4, -1.2], [1.0, 0.3], [-0.6, 0.9]])
    y = jnp.array([[0.7, -0.3], [0.1, 0.5], [-1.1, 0.2]])

    def moved(trust_region):
        net = _small_network()
        before = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
        net.batch_update(
            x,
            y,
            learning_kind="kalman",
            learning_kwargs={"trust_region": trust_region},
            update_precisions=False,
        )
        return [
            np.asarray(layer.weights_mean) - start
            for layer, start in zip(net.state.layers[1:], before)
        ]

    small, large, free = moved(1e-4), moved(4e-4), moved(None)
    for a, b, c in zip(small, large, free):
        # The steps are differences of single-precision weights of order 1, known to
        # about 1e-7.
        np.testing.assert_allclose(2.0 * a, b, rtol=1e-4, atol=5e-7)
        assert np.linalg.norm(c) > 10 * np.linalg.norm(b)


def test_kalman_requirements():
    """Invalid settings and unsupported networks are rejected."""
    defaults = resolve_kalman_settings()
    assert defaults.memory == 3.0
    assert defaults.prior_precision == 0.1
    assert defaults.curvature == "fisher"
    assert defaults.trust_region == 1e-3
    assert resolve_kalman_settings({"memory": float("inf")}).memory == float("inf")
    assert resolve_kalman_settings({"trust_region": None}).trust_region is None
    net = _small_network()
    x, y = jnp.zeros((1, 2)), jnp.zeros((1, 2))
    invalid = (
        ({"learning_rate": 0.1}, "Unknown learning_kwargs"),
        ({"memory": 0.5}, "memory must be at least 1"),
        ({"prior_precision": 0.0}, "prior_precision must be positive"),
        ({"iterations": 0}, "iterations must be at least 1"),
        ({"curvature": "hessian"}, "curvature must be one of"),
        ({"trust_region": -1.0}, "trust_region must be positive"),
    )
    for settings, message in invalid:
        with pytest.raises(ValueError, match=message):
            net.fit(x, y, learning_kind="kalman", learning_kwargs=settings)
    # Invalid settings leave no belief behind.
    assert all(layer.weights_prior_precision is None for layer in net.state.layers)

    # Weights that are all equal carry no variance to read a prior from.
    uniform = DeepNetwork().add_layer(size=2).add_layer(size=2)
    with pytest.raises(ValueError, match="no variance"):
        uniform.fit(
            x, y, learning_kind="kalman", learning_kwargs={"prior_precision": None}
        )
    uniform.fit(x, y, learning_kind="kalman", learning_kwargs={"prior_precision": 4.0})
    np.testing.assert_allclose(uniform.state.layers[1].weights_prior_precision, 4.0)

    one_to_one = (
        DeepNetwork()
        .add_layer(size=3)
        .add_layer(size=3, add_constant_input=False, fully_connected=False)
        .add_layer(size=3, add_constant_input=False)
    )
    with pytest.raises(NotImplementedError, match="fully connected"):
        one_to_one.install_kalman_belief(prior_precision=1.0)


def test_kalman_prior_is_read_from_the_initial_weights():
    """The default prior precision is one over the variance of the weights."""
    net = _small_network()
    net.install_kalman_belief()
    for layer in net.state.layers[1:]:
        weights = np.asarray(layer.weights_mean)
        expected = 1.0 / np.var(weights[:, :-1])
        np.testing.assert_allclose(layer.weights_prior_precision, expected, rtol=1e-5)
        np.testing.assert_allclose(
            layer.weights_input_factor, expected * np.eye(weights.shape[1]), rtol=1e-5
        )
        np.testing.assert_array_equal(
            layer.weights_output_factor, np.eye(weights.shape[0])
        )
    # A belief already installed is kept.
    kept = net.state.layers[1].weights_prior_precision
    net.install_kalman_belief(prior_precision=99.0)
    np.testing.assert_array_equal(net.state.layers[1].weights_prior_precision, kept)


@pytest.mark.parametrize("mode", ["batch", "online"])
@pytest.mark.parametrize("bottom", ["volatile", "categorical"])
def test_kalman_layer_stack_learns_as_its_unrolled_layers(bottom, mode):
    r"""A ``LayerStack`` carries one belief per slice and learns as its unrolled layers.

    The factors and the prior precision of a stack have a leading axis over its
    slices, and slice :math:`k` holds the belief of the same layer added with
    ``add_layer``. The stack sits on the observed layer, so the child of its slice 0
    is a clamped layer: continuous, or categorical, whose output term is a full
    matrix where those of the other slices are diagonal. The trust region is
    shared by the slices and by the layer above the stack.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 2))
    y = np.eye(4)[rng.integers(0, 4, size=12)]
    settings = {"prior_precision": None, "memory": 5.0}
    beliefs = []
    with enable_x64(True):
        for stacked in (True, False):
            net = DeepNetwork(
                coupling_fn=jax.nn.leaky_relu, feedforward_uncertainty=True
            )
            net.add_layer(size=4, kind=bottom, volatility_parent=False)
            if stacked:
                net.add_layer_stack([4] * 5, volatility_parent=False)
            else:
                for _ in range(5):
                    net.add_layer(size=4, volatility_parent=False)
            net.add_layer(size=2, volatility_parent=False)
            net = net.weight_initialisation("he", key=jax.random.key(3))
            assert stacked == any(
                isinstance(layer, LayerStack) for layer in net.state.layers
            )
            start = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
            if mode == "batch":
                for first in range(0, 12, 4):
                    net.batch_update(
                        x[first : first + 4],
                        y[first : first + 4],
                        learning_kind="kalman",
                        learning_kwargs=settings,
                        update_precisions=False,
                    )
            else:
                net.fit(
                    x,
                    y,
                    learning_kind="kalman",
                    learning_kwargs=settings,
                    check_gradient_health=False,
                )
            rows = []
            for layer, initial in zip(net.state.layers[1:], start):
                assert not np.allclose(layer.weights_mean, initial)
                fields = (
                    layer.weights_mean,
                    layer.weights_output_factor,
                    layer.weights_input_factor,
                    layer.weights_prior_precision,
                )
                if isinstance(layer, LayerStack):
                    assert layer.weights_output_factor.shape == (5, 4, 4)
                    assert layer.weights_input_factor.shape == (5, 5, 5)
                    # One prior precision per slice, read from its own weights.
                    assert layer.weights_prior_precision.shape == (5,)
                    assert len(np.unique(layer.weights_prior_precision)) == 5
                    rows.extend(zip(*fields))
                else:
                    rows.append(fields)
            beliefs.append([[np.asarray(field) for field in row] for row in rows])

    stacked, unrolled = beliefs
    assert len(stacked) == len(unrolled) == 6
    for row, reference in zip(stacked, unrolled):
        for field, expected in zip(row, reference):
            assert np.isfinite(field).all()
            np.testing.assert_allclose(field, expected, rtol=1e-8, atol=1e-12)
    # Under a categorical layer the output factor of slice 0 is a full matrix, and
    # those of the other slices stay diagonal.
    off_diagonal = [
        np.abs(row[1] - np.diag(np.diag(row[1]))).max() for row in stacked[:5]
    ]
    assert (off_diagonal[0] > 0) == (bottom == "categorical")
    assert max(off_diagonal[1:]) == 0


def test_kalman_projection_with_input_variances():
    r"""The variances of the inputs enter the input term as a diagonal.

    With the same output term for every sample, the sum is a Kronecker product and one
    iteration returns it, with :math:`h_t h_t^\top + \operatorname{diag}(v_t)` as the
    input term of sample :math:`t`. Variances of zero change nothing.
    """
    rng = np.random.default_rng(4)
    n_child, n_in, batch = 3, 5, 7
    h = rng.normal(size=(batch, n_in))
    v = rng.uniform(0.0, 2.0, size=(batch, n_in))
    d = np.tile(rng.uniform(0.5, 3.0, size=n_child), (batch, 1))
    output = np.diag(d[0]) * 0.8
    input_ = 1.3 * np.eye(n_in)
    with enable_x64(True):
        arguments = (
            jnp.asarray(output),
            jnp.asarray(input_),
            jnp.asarray(d),
            None,
            jnp.asarray(h),
            jnp.ones(batch),
        )
        new_output, new_input = kalman_projection(
            *arguments, iterations=1, v=jnp.asarray(v)
        )
        plain = kalman_projection(*arguments)
        zero = kalman_projection(*arguments, v=jnp.zeros((batch, n_in)))
    np.testing.assert_allclose(
        np.kron(new_output, new_input),
        np.kron(output, input_)
        + np.kron(np.diag(d[0]), h.T @ h + np.diag(v.sum(axis=0))),
        rtol=1e-9,
    )
    for a, b in zip(plain, zero):
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_kalman_posterior_beliefs_with_known_parents():
    """With known parents and observed children, both beliefs give the same step."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 5)), rng.normal(size=(6, 3))
    beliefs = []
    with enable_x64(True):
        for read in ("predicted", "posterior"):
            net = DeepNetwork(coupling_fn="identity", feedforward_uncertainty=True)
            net.add_layer(size=3, volatility_parent=False)
            net.add_layer(
                size=5, precision=1e12, expected_precision=1e12, volatility_parent=False
            )
            net = net.weight_initialisation("xavier", key=jax.random.key(1))
            net.batch_update(
                x,
                y,
                learning_kind="kalman",
                learning_kwargs={"memory": 4.0, "beliefs": read},
                update_precisions=False,
            )
            layer = net.state.layers[1]
            beliefs.append((
                layer.weights_mean,
                layer.weights_output_factor,
                layer.weights_input_factor,
            ))
    for predicted, posterior in zip(*beliefs):
        np.testing.assert_allclose(predicted, posterior, rtol=1e-8)


def test_kalman_posterior_beliefs_read_the_variational_gradient():
    r"""One step is the variational gradient under the curvature of its energy.

    The two observed units share one precision :math:`s`, so the first step of the
    weights that predict them, without forgetting, has the updated precision
    :math:`I \otimes (\pi_p I + s\, (\bar{g}\bar{g}^\top + \operatorname{diag}(v)))`,
    a Kronecker product: the step is the ascent direction of the variational
    gradient divided by it. Their parents are hidden, so the step differs from that
    of the predicted beliefs.
    """
    from pyhgf.updates.vectorised.learning.variational import (
        factorised_posterior_precisions,
        vectorised_variational_gradient,
    )

    prior = 0.3
    settings = {"memory": float("inf"), "prior_precision": prior, "trust_region": None}
    with enable_x64(True):
        x, y = jnp.array([0.4, -1.2]), jnp.array([0.7, -0.3])
        net = _small_network()
        swept = update_sweep(prediction_sweep(net.state, x), y)
        parent, child = swept.layers[1], swept.layers[0]
        ascent = -vectorised_variational_gradient(
            parent_state=parent.state,
            child_state=child.state,
            weights=parent.weights_mean,
            coupling_fn=parent.coupling_fn,
            parent_has_constant=parent.add_constant_input,
            child_is_input_layer=child.is_input_layer,
            parent_precision=factorised_posterior_precisions(swept)[1],
        )
        _, s, p, g, v = kalman_increment_vectors(swept, beliefs="posterior")[1]
        assert p is None
        assert float(v[:-1].min()) > 0
        np.testing.assert_allclose(s, s[0])
        precision = prior * jnp.eye(g.shape[0]) + s[0] * (jnp.outer(g, g) + jnp.diag(v))
        expected = jnp.linalg.solve(precision, ascent.T).T
        start = net.state.layers[1].weights_mean
        moved = {}
        for read in ("predicted", "posterior"):
            net = _small_network()
            net.fit(
                x[None],
                y[None],
                learning_kind="kalman",
                learning_kwargs={**settings, "beliefs": read},
                update_precisions=False,
                check_gradient_health=False,
            )
            moved[read] = net.state.layers[1].weights_mean - start
    np.testing.assert_allclose(moved["posterior"], expected, rtol=1e-8)
    assert not np.allclose(moved["posterior"], moved["predicted"], rtol=1e-3)


@pytest.mark.parametrize("mode", ["batch", "online"])
def test_kalman_posterior_beliefs_in_a_layer_stack(mode):
    """With the posterior beliefs, a ``LayerStack`` learns as its unrolled layers."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(12, 2)), rng.normal(size=(12, 4))
    settings = {"memory": 5.0, "beliefs": "posterior"}
    beliefs = []
    with enable_x64(True):
        for stacked in (True, False):
            net = DeepNetwork(
                coupling_fn=jax.nn.leaky_relu, feedforward_uncertainty=True
            )
            net.add_layer(size=4, volatility_parent=False)
            if stacked:
                net.add_layer_stack([4] * 5, volatility_parent=False)
            else:
                for _ in range(5):
                    net.add_layer(size=4, volatility_parent=False)
            net.add_layer(size=2, volatility_parent=False)
            net = net.weight_initialisation("he", key=jax.random.key(3))
            if mode == "batch":
                for _ in range(2):
                    net.batch_update(
                        x,
                        y,
                        learning_kind="kalman",
                        learning_kwargs=settings,
                        update_precisions=False,
                    )
            else:
                net.fit(
                    x,
                    y,
                    learning_kind="kalman",
                    learning_kwargs=settings,
                    check_gradient_health=False,
                )
            rows = []
            for layer in net.state.layers[1:]:
                fields = (
                    layer.weights_mean,
                    layer.weights_output_factor,
                    layer.weights_input_factor,
                )
                if isinstance(layer, LayerStack):
                    rows.extend(zip(*fields))
                else:
                    rows.append(fields)
            beliefs.append([[np.asarray(field) for field in row] for row in rows])
    stacked, unrolled = beliefs
    assert len(stacked) == len(unrolled) == 6
    for row, reference in zip(stacked, unrolled):
        for field, expected in zip(row, reference):
            assert np.isfinite(field).all()
            np.testing.assert_allclose(field, expected, rtol=1e-8, atol=1e-12)


def test_kalman_posterior_beliefs_requirements():
    """An unknown value is refused, and so is a categorical child."""
    with pytest.raises(ValueError, match="beliefs"):
        resolve_kalman_settings({"beliefs": "expected"})
    net = _small_network(kind="categorical")
    with pytest.raises(NotImplementedError, match="Gaussian"):
        net.fit(
            jnp.array([[0.4, -1.2]]),
            jnp.array([[1.0, 0.0]]),
            learning_kind="kalman",
            learning_kwargs={"beliefs": "posterior"},
            check_gradient_health=False,
        )


def test_projection_reads_full_terms_from_their_square_roots():
    """Square roots of the output terms and input covariances give the same factors.

    The terms with a diagonal, or a diagonal less an outer product, and with one
    variance per input are written as full matrices too, and give the factors of the
    vectors.
    """
    rng = np.random.default_rng(0)
    batch, n_child, n_in = 5, 3, 4
    probabilities = rng.dirichlet(np.ones(n_child), size=batch).astype(np.float32)
    h = rng.normal(size=(batch, n_in)).astype(np.float32)
    v = rng.uniform(0.1, 1.0, size=(batch, n_in)).astype(np.float32)
    settings = {"iterations": 3, "prior_precision": 0.5, "forgetting": 0.2}
    factors = jnp.diag(jnp.array([1.0, 2.0, 0.5])), 0.5 * jnp.eye(n_in)
    diagonal = jnp.asarray(probabilities)
    identity = np.eye(n_child, dtype=np.float32)
    for p in (None, diagonal):
        # A square root of diag(d) - p p^T: the columns are sqrt(d) times a projection.
        scale = np.sqrt(probabilities)
        roots = np.stack([
            (identity - (0.0 if p is None else np.outer(row, row))) * row
            for row in scale
        ])
        reference = kalman_projection(
            *factors, diagonal, p, h, jnp.ones(batch), v=v, **settings
        )
        full = kalman_projection(
            *factors,
            jnp.asarray(roots),
            None,
            h,
            jnp.ones(batch),
            v=jnp.asarray(np.stack([np.diag(row) for row in v])),
            **settings,
        )
        for ours, theirs in zip(full, reference, strict=True):
            np.testing.assert_allclose(ours, theirs, rtol=1e-4, atol=1e-5)
