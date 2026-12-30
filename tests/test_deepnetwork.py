# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from pyhgf.coupling import resolve_coupling_fn
from pyhgf.model import DeepNetwork, LayerConfig
from pyhgf.typing.vectorised import LayerParams, LayerStack, LayerState
from pyhgf.updates.vectorised.learning import (
    covariance_variational_vectors,
    covariance_weight_vectors,
    kalman_increment_vectors,
    kronecker_increment_vectors,
    resolve_kronecker_settings,
    synaptic_uncertainty_precision_gradients,
    synaptic_uncertainty_vectors,
    vectorised_backprop_gradient,
)
from pyhgf.updates.vectorised.volatile.covariance import posterior_factor
from pyhgf.updates.vectorised.volatile.posterior import (
    vectorised_posterior_update_precision_value_level,
)
from pyhgf.utils.vectorised_belief_propagation import (
    batch_step,
    carry_precisions,
    input_prediction_error,
    learn_sweep,
    prediction_sweep,
    update_sweep,
)


def test_fit():
    """Test that DeepNetwork produces finite fit results.

    Network: 2 targets → 2+1 hidden₁ → 2+1 hidden₂ → 1+1 input.
    Tested across all combinations of coupling function and learning-rate mode.
    """
    n_targets, n_h1, n_h2, n_input = 2, 2, 2, 1

    np.random.seed(42)
    x = np.random.randn(5, n_input)
    y = np.random.randn(5, n_targets)

    coupling_variants = [
        (None, None),  # linear (identity)
        ("tanh", (jnp.tanh,)),  # nonlinear
    ]
    # (learning_kind, lr, label) — lr is applied uniformly to all kinds.
    # "adam" triggers the Adam optimiser.
    lr_variants = [
        ("precision_weighted", 0.1, "precision_weighted lr=0.1"),
        ("precision_weighted", "adam", "precision_weighted adam"),
        ("standard", 0.1, "standard lr=0.1"),
    ]

    for coupling_name, py_coupling_fn in coupling_variants:
        for kind, lr, lr_label in lr_variants:
            label = f"coupling={coupling_name}, {lr_label}"

            dn = (
                DeepNetwork(
                    coupling_fn=py_coupling_fn[0] if py_coupling_fn else lambda x: x
                )
                .add_layer(size=n_targets)
                .add_layer(size=n_h1)
                .add_layer(size=n_h2)
                .add_layer(size=n_input)
                .weight_initialisation("xavier", key=jax.random.key(42))
            )
            optimiser = optax.adam(1e-3) if lr == "adam" else optax.sgd(lr)
            dn.fit(x=x, y=y, optimiser=optimiser, learning_kind=kind)
            preds_dn = dn.predict(np.array([[0.5]]))

            assert np.all(np.isfinite(np.asarray(preds_dn))), (
                f"{label}: DeepNetwork predictions contain NaN/Inf"
            )


def test_add_layer():
    """Test that add_layer correctly registers layers."""
    net = DeepNetwork().add_layer(size=4).add_layer(size=3).add_layer(size=2)

    assert net.n_layers == 3
    assert net.layer_sizes == [4, 3, 2]
    assert net.n_nodes == 4 + 3 + 2


def test_add_layer_stack():
    """Test building a multi-layer stack."""
    net = DeepNetwork().add_layer_stack(layer_sizes=[4, 3, 2, 1])

    assert net.n_layers == 4
    assert net.layer_sizes == [4, 3, 2, 1]
    assert net.n_nodes == 4 + 3 + 2 + 1


def test_add_layer_binary():
    """Test adding binary layers."""
    net = (
        DeepNetwork()
        .add_layer(size=3, kind="binary")
        .add_layer(size=3, add_constant_input=False, fully_connected=False)
    )
    assert net.layer_kinds == ["binary", "volatile"]
    assert net.n_layers == 2


def test_add_layer_categorical():
    """Test adding a categorical output layer (accepts the alias too)."""
    net = (
        DeepNetwork()
        .add_layer(size=3, kind="categorical")
        .add_layer(size=3, add_constant_input=False, fully_connected=False)
    )
    assert net.layer_kinds == ["categorical", "volatile"]
    assert net.n_layers == 2

    aliased = DeepNetwork().add_layer(size=3, kind="categorical-state")
    assert aliased.layer_kinds == ["categorical"]


def test_categorical_predict_is_softmax():
    """A categorical output layer returns a per-sample softmax over the K classes."""
    n_classes, n_input = 3, 2
    net = (
        DeepNetwork()
        .add_layer(size=n_classes, kind="categorical")
        .add_layer(size=8)
        .add_layer(size=n_input, add_constant_input=False)
        .weight_initialisation("he", key=jax.random.key(0))
    )
    out = np.asarray(net.predict(np.random.randn(10, n_input).astype(np.float32)))
    assert out.shape == (10, n_classes)
    # Softmax: non-negative and each row sums to one.
    assert np.all(out >= 0)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_categorical_learns_separable_classes():
    """The categorical network fits three linearly separable Gaussian blobs.

    One-hot labels are clamped on the size-K output layer; training drives the argmax
    accuracy to one.
    """
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 2.0], [-2.0, -1.0], [2.0, -1.0]], dtype=np.float32)
    labels = np.repeat([0, 1, 2], 30)
    x = (centres[labels] + rng.normal(scale=0.25, size=(90, 2))).astype(np.float32)
    y_onehot = np.eye(3, dtype=np.float32)[labels]

    net = DeepNetwork(coupling_fn=jax.nn.leaky_relu).add_layer(
        size=3, kind="categorical"
    )
    for _ in range(4):
        net.add_layer(size=16, tonic_volatility_vol=-8.0)
    net = net.add_layer(
        size=2,
        add_constant_input=False,
        coupling_fn=lambda x: x,
        expected_precision=10e9,
    ).weight_initialisation("he", key=jax.random.key(0))

    adam = optax.adam(1e-2)
    for _ in range(40):
        net.fit(
            jnp.array(x),
            jnp.array(y_onehot),
            optimiser=adam,
            learning_kind="standard",
            time_step=0.001,
        )
    preds = np.asarray(net.predict(jnp.array(x)))
    assert (preds.argmax(axis=1) == labels).mean() > 0.95


def test_predict():
    """Test predict() shape, finiteness, determinism, and trained vs untrained."""
    n_targets, n_hidden, n_predictors = 2, 3, 4

    np.random.seed(42)
    x_train = np.random.randn(5, n_predictors)
    y_train = np.random.randn(5, n_targets)
    x_test = np.random.randn(3, n_predictors)

    dn = (
        DeepNetwork()
        .add_layer(size=n_targets)
        .add_layer(size=n_hidden)
        .add_layer(size=n_predictors)
    )
    dn.fit(x=x_train, y=y_train, optimiser=optax.adam(1e-3))
    preds = dn.predict(x_test)

    assert preds.shape == (3, n_targets)
    assert np.all(np.isfinite(preds))

    # Determinism
    assert np.allclose(preds, dn.predict(x_test), atol=1e-6)

    # Untrained should differ
    dn_untrained = (
        DeepNetwork()
        .add_layer(size=n_targets)
        .add_layer(size=n_hidden)
        .add_layer(size=n_predictors)
    )
    dn_untrained.fit(x=x_train[:1], y=y_train[:1], optimiser=optax.sgd(0.0))
    assert not np.allclose(preds, dn_untrained.predict(x_test), atol=1e-3)


def _build_network_dn(n_targets=3, n_hidden=8, n_predictors=4):
    """Build a 3-layer DeepNetwork (targets → hidden → predictors)."""
    return (
        DeepNetwork()
        .add_layer(size=n_targets)
        .add_layer(size=n_hidden)
        .add_layer(size=n_predictors)
    )


def test_weight_initialisation_strategies():
    """All four strategies produce changed weights.

    The Rust ``DeepNetwork`` covers its own side in
    ``test_rs_deepnetwork.py::test_weight_initialisation``.
    """
    for strategy in ["xavier", "he", "orthogonal", "sparse"]:
        dn = _build_network_dn()
        before = np.asarray(dn.state.weights[0]).copy()
        dn.weight_initialisation(strategy, key=jax.random.key(42))
        after = np.asarray(dn.state.weights[0])
        assert not np.array_equal(before, after), (
            f"DeepNetwork/{strategy}: weights unchanged by weight_initialisation"
        )


def test_orthogonal_initialisation_survives_the_reshape():
    """Non-square matrices come out orthogonal once the caller has reshaped them.

    ``orthogonal_init`` returns a flat vector that the caller reshapes row-major
    to ``(n_children, n_parents)``. Both orientations are checked here on a network
    whose layers are deliberately unequal: one matrix has more children than parents,
    the other fewer.

    With at least as many children as parents every input direction survives, so
    ``W.T @ W = I``; with fewer, the layer is a projection and the best available is
    ``W @ W.T = I``, preserving length within the row space.
    """
    net = (
        DeepNetwork()
        .add_layer(size=6)
        .add_layer(size=3)
        .add_layer(size=8)
        .weight_initialisation("orthogonal", key=jax.random.key(0))
    )

    shapes = []
    for layer in net.state.layers[1:]:
        weights = np.asarray(layer.weights_mean)
        if layer.add_constant_input:
            # The bias column is not a connection and takes no part in the
            # orthogonality; it is zeroed by ``_init_matrix``.
            np.testing.assert_allclose(weights[:, -1], 0.0, atol=0.0)
            weights = weights[:, :-1]
        n_children, n_parents = weights.shape
        shapes.append((n_children, n_parents))
        assert n_children != n_parents, "the square case cannot detect the scramble"
        if n_children >= n_parents:
            product, size = weights.T @ weights, n_parents
        else:
            product, size = weights @ weights.T, n_children
        np.testing.assert_allclose(product, np.eye(size), atol=1e-6)

    # One matrix of each orientation, so both branches were exercised.
    assert any(c > p for c, p in shapes) and any(c < p for c, p in shapes), shapes


def test_weight_initialisation_deterministic():
    """Same seed produces identical weights."""
    nets = []
    for _ in range(2):
        dn = _build_network_dn()
        dn.weight_initialisation("xavier", key=jax.random.key(123))
        nets.append(dn)

    for w0, w1 in zip(nets[0].state.weights, nets[1].state.weights):
        assert np.array_equal(np.asarray(w0), np.asarray(w1))


@pytest.mark.parametrize("strategy", ["xavier", "he", "orthogonal", "sparse"])
def test_weight_initialisation_draws_each_layer_independently(strategy):
    """Equal-shape layers get different matrices, stacked or unrolled.

    Keys are folded per layer of the unrolled network, so a ``LayerStack`` slice still
    matches the layer it stands for.
    """
    from pyhgf.typing.vectorised import LayerStack

    def build(stacked):
        net = DeepNetwork().add_layer(4).add_layer(8)
        if stacked:
            net.add_layer_stack([8] * 6)
        else:
            for _ in range(6):
                net.add_layer(8)
        net.add_layer(3)
        return net.weight_initialisation(strategy, key=jax.random.key(0))

    def matrices(net):
        return [
            np.asarray(w)
            for e in net.state.layers
            if e.weights_mean is not None
            for w in (e.weights_mean if isinstance(e, LayerStack) else [e.weights_mean])
        ]

    scanned, unrolled = build(True), build(False)
    assert any(isinstance(e, LayerStack) for e in scanned.state.layers)

    unrolled_weights = matrices(unrolled)
    for i, wa in enumerate(unrolled_weights):
        for wb in unrolled_weights[i + 1 :]:
            # A shared stream would also make a smaller matrix a prefix of a
            # larger one, so compare the overlapping draws as well.
            n = min(wa.size, wb.size)
            assert not np.array_equal(wa.ravel()[:n], wb.ravel()[:n])

    stacked_weights = matrices(scanned)
    assert len(stacked_weights) == len(unrolled_weights)
    for wa, wb in zip(stacked_weights, unrolled_weights):
        np.testing.assert_array_equal(wa, wb)


def test_weight_initialisation_invalid_strategy():
    """Invalid strategy raises ValueError."""
    dn = _build_network_dn()
    with pytest.raises(ValueError):
        dn.weight_initialisation("nonexistent", key=jax.random.key(0))


def test_weight_initialisation_single_layer():
    """Weight init on a single-layer network is a no-op."""
    dn = DeepNetwork().add_layer(size=3)
    dn.weight_initialisation("xavier", key=jax.random.key(0))
    assert dn.state is not None
    assert len(dn.state.weights) == 0


def test_reset():
    """Test that reset clears the state."""
    dn = DeepNetwork().add_layer(size=2).add_layer(size=3)
    x = np.random.randn(5, 3)
    y = np.random.randn(5, 2)
    dn.fit(x, y, optimiser=optax.sgd(0.1))
    assert dn.state is not None
    assert dn.predictions is not None

    dn.reset()
    # After reset, the optimiser state is dropped and the network is
    # re-initialised to uniform weights. JIT caches live inside
    # ``eqx.filter_jit`` now; no instance-side bookkeeping to check.
    assert dn.opt_state is None
    assert dn._optimiser is None


def test_fully_connected_false():
    """Test one-to-one (diagonal) weight matrix."""
    dn = (
        DeepNetwork()
        .add_layer(size=3)
        .add_layer(size=3, add_constant_input=False, fully_connected=False)
    )
    # Weight matrix should be identity-like
    w = np.asarray(dn.state.weights[0])
    assert np.allclose(w, np.eye(3)), f"Expected identity weight matrix, got {w}"


def _one_to_one_network():
    """Build a 3 → 3 (one-to-one) → 3 network whose middle weights are diagonal."""
    return (
        DeepNetwork()
        .add_layer(size=3)
        .add_layer(size=3, add_constant_input=False, fully_connected=False)
        .add_layer(size=3, add_constant_input=False)
    )


def _assert_diagonal(matrix, label):
    """Assert that every off-diagonal entry is exactly zero."""
    matrix = np.asarray(matrix)
    off_diagonal = matrix[~np.eye(*matrix.shape, dtype=bool)]
    assert np.all(off_diagonal == 0.0), f"{label}: off-diagonal entries {matrix}"


@pytest.mark.parametrize(
    "optimiser",
    [
        optax.sgd(0.05),
        optax.adam(1e-2),
        # Gradient-independent transforms: masking the gradient alone would
        # still let these move the off-diagonal weights.
        optax.chain(optax.add_noise(0.1, 0.55, 0), optax.sgd(0.05)),
        optax.adamw(1e-2, weight_decay=0.1),
    ],
    ids=["sgd", "adam", "add_noise", "adamw"],
)
@pytest.mark.parametrize("method", ["fit", "batch_update"])
def test_one_to_one_stays_diagonal_under_optimisers(optimiser, method):
    """Weight learning moves only the diagonal of a one-to-one layer."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 3))
    y = rng.normal(size=(20, 3))

    dn = _one_to_one_network()
    if method == "fit":
        dn.fit(x=x, y=y, optimiser=optimiser, check_gradient_health=False)
    else:
        for _ in range(3):
            dn.batch_update(x=x, y=y, optimiser=optimiser)

    w = np.asarray(dn.state.layers[1].weights_mean)
    _assert_diagonal(w, f"{method} weights_mean")
    assert not np.allclose(np.diag(w), 1.0), "the diagonal weights did not learn"


@pytest.mark.parametrize("method", ["fit", "batch_update"])
def test_one_to_one_stays_diagonal_under_synaptic_uncertainty(method):
    """The weight-belief rule moves only the diagonal beliefs of a one-to-one layer.

    A nonzero prior mean makes the reversion pull every weight away from zero, so the
    off-diagonal weights move unless the update itself is masked.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 3))
    y = rng.normal(size=(20, 3))
    learning_kwargs = {"window": 50, "learning_rate": 0.01, "prior_mean": 0.5}

    dn = _one_to_one_network()
    if method == "fit":
        dn.fit(
            x=x,
            y=y,
            learning_kind="synaptic_uncertainty",
            learning_kwargs=learning_kwargs,
            check_gradient_health=False,
        )
    else:
        for _ in range(3):
            dn.batch_update(
                x=x,
                y=y,
                learning_kind="synaptic_uncertainty",
                learning_kwargs=learning_kwargs,
            )

    layer = dn.state.layers[1]
    _assert_diagonal(layer.weights_mean, f"{method} weights_mean")
    _assert_diagonal(layer.weights_precision_delta, f"{method} precision_delta")
    assert np.any(np.diag(np.asarray(layer.weights_precision_delta)) != 0.0)


def test_one_to_one_stack_stays_diagonal():
    """Every slice of a one-to-one ``LayerStack`` keeps diagonal weights."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(10, 3))
    y = rng.normal(size=(10, 3))
    dn = (
        DeepNetwork()
        .add_layer(size=3)
        .add_layer_stack(
            layer_sizes=[3] * 5, add_constant_input=False, fully_connected=False
        )
        .add_layer(size=3, add_constant_input=False)
    )
    dn.fit(x=x, y=y, optimiser=optax.adam(1e-2), check_gradient_health=False)

    stack = dn.state.layers[1]
    assert isinstance(stack, LayerStack)
    for k, w in enumerate(np.asarray(stack.weights_mean)):
        _assert_diagonal(w, f"slice {k}")
        assert not np.allclose(np.diag(w), 1.0), f"slice {k} did not learn"


def test_weight_initialisation_keeps_one_to_one_identity():
    """A strategy redraws the dense layers and leaves a one-to-one layer alone."""
    dn = _one_to_one_network().weight_initialisation("xavier", key=jax.random.key(0))
    np.testing.assert_array_equal(
        np.asarray(dn.state.layers[1].weights_mean), np.eye(3)
    )
    assert not np.allclose(np.asarray(dn.state.layers[2].weights_mean), 1.0)


def test_mean_field_differs_from_relaxed():
    """The flag changes the filter: relaxed and mean-field beliefs diverge."""
    np.random.seed(7)
    x = np.random.randn(5, 1)
    y = np.random.choice([0.0, 1.0], size=(5, 1))

    def run(mean_field_updates):
        dn = (
            DeepNetwork(tonic_volatility=True, mean_field_updates=mean_field_updates)
            .add_layer(size=1, kind="binary")
            .add_layer(size=1, add_constant_input=False, fully_connected=False)
            .add_layer(size=2)
            .add_layer(size=1, add_constant_input=False)
        )
        dn.fit(x=x, y=y, optimiser=optax.sgd(0.0), check_gradient_health=False)
        return dn.state.layers[2].state.precision

    assert not jnp.allclose(run(False), run(True), rtol=1e-6)


def test_mean_field_flag_guards():
    """The two incompatible configurations raise at their entry points."""
    with pytest.raises(ValueError, match="feedforward_uncertainty"):
        DeepNetwork(mean_field_updates=True, feedforward_uncertainty=True)

    dn = DeepNetwork(mean_field_updates=True).add_layer(size=2).add_layer(size=3)
    with pytest.raises(ValueError, match="synaptic_uncertainty"):
        dn.fit(
            x=np.zeros((1, 3)),
            y=np.zeros((1, 2)),
            learning_kind="synaptic_uncertainty",
        )


def test_add_layer_invalid_kind():
    """Invalid layer kind raises ValueError."""
    with pytest.raises(ValueError, match="Invalid layer kind"):
        DeepNetwork().add_layer(size=3, kind="invalid")


def test_add_layer_one_to_one_constant_input():
    """One-to-one layers cannot use add_constant_input."""
    with pytest.raises(ValueError, match="One-to-one layers.*cannot use"):
        (
            DeepNetwork()
            .add_layer(size=3)
            .add_layer(size=3, fully_connected=False, add_constant_input=True)
        )


def test_add_layer_one_to_one_size_mismatch():
    """One-to-one layers require matching sizes."""
    with pytest.raises(ValueError, match="One-to-one layers require the same size"):
        (
            DeepNetwork()
            .add_layer(size=3)
            .add_layer(size=4, fully_connected=False, add_constant_input=False)
        )


def test_fit_invalid_learning_kind():
    """Unknown ``learning_kind`` raises ``ValueError``."""
    dn = DeepNetwork().add_layer(size=2).add_layer(size=3)
    with pytest.raises(ValueError, match="Unknown kind"):
        dn.fit(
            x=np.zeros((5, 3)),
            y=np.zeros((5, 2)),
            optimiser=optax.sgd(0.1),
            learning_kind="newton",
        )


def test_predict_before_fit_works_on_uniform_weights():
    """``predict()`` succeeds even before ``fit``."""
    dn = DeepNetwork().add_layer(size=2).add_layer(size=3)
    out = dn.predict(np.zeros((5, 3)))
    assert out.shape == (5, 2)
    assert np.all(np.isfinite(out))


def test_predict_with_no_layers_raises():
    """Calling ``predict`` on an empty builder raises ``ValueError``."""
    with pytest.raises(ValueError, match="at least one layer"):
        DeepNetwork().predict(np.zeros((5, 3)))


def test_predict_1d_input():
    """Predict() with 1d input returns 1d output."""
    dn = DeepNetwork().add_layer(size=2).add_layer(size=3)
    dn.fit(x=np.random.randn(5, 3), y=np.random.randn(5, 2), optimiser=optax.sgd(0.1))
    pred = dn.predict(np.array([0.1, 0.2, 0.3]))
    assert pred.ndim == 1
    assert pred.shape == (2,)


def test_repr():
    """__repr__ contains expected info."""
    dn = DeepNetwork().add_layer(size=2).add_layer(size=3)
    r = repr(dn)
    assert "VectorisedDeepNetwork" in r
    assert "nodes=5" in r
    assert "[2, 3]" in r


def test_fit_weight_update_false_freezes_weights():
    """fit(weight_update=False) keeps weights identical to the pre-fit state."""
    np.random.seed(0)
    x = np.random.randn(10, 3).astype(np.float32)
    y = np.random.randn(10, 2).astype(np.float32)

    dn = (
        DeepNetwork()
        .add_layer(size=2)
        .add_layer(size=4)
        .add_layer(size=3)
        .weight_initialisation("xavier", key=jax.random.key(42))
    )
    weights_before = [np.asarray(w).copy() for w in dn.state.weights]

    dn.fit(x=x, y=y, optimiser=optax.sgd(0.1), weight_update=False)
    for before, after in zip(weights_before, dn.state.weights):
        assert np.array_equal(before, np.asarray(after))

    # Optimiser state must also stay frozen — opt_state is the fresh init
    # (SGD's state is just a counter; should still be 0).
    fresh = optax.sgd(0.1).init(dn.state.weights_tuple())
    assert jax.tree_util.tree_all(
        jax.tree_util.tree_map(
            lambda a, b: bool(jnp.array_equal(a, b)), dn.opt_state, fresh
        )
    )


def test_fit_weight_update_toggle_retraces():
    """Toggling weight_update across calls: frozen first, then learning.

    The second call doubles as the ``weight_update=True`` (default) coverage — it must
    actually change the weights the frozen call left untouched.
    """
    np.random.seed(0)
    x = np.random.randn(5, 3).astype(np.float32)
    y = np.random.randn(5, 2).astype(np.float32)

    dn = (
        DeepNetwork()
        .add_layer(size=2)
        .add_layer(size=4)
        .add_layer(size=3)
        .weight_initialisation("xavier", key=jax.random.key(42))
    )

    # First call with weight_update=False — weights frozen
    dn.fit(x=x, y=y, optimiser=optax.sgd(0.1), weight_update=False)
    weights_after_frozen = [np.asarray(w).copy() for w in dn.state.weights]

    # Now flip to weight_update=True — must re-trace and actually update
    dn.fit(x=x, y=y, optimiser=optax.sgd(0.1), weight_update=True)
    assert any(
        not np.array_equal(before, np.asarray(after))
        for before, after in zip(weights_after_frozen, dn.state.weights)
    )


def test_input_layer_uses_prior_precision():
    """The bottom layer's ``expected_precision`` must stay at its prior precision.

    Layer 0 is the observation layer of a DeepNetwork — it has no value children, so it
    does not undergo a Gaussian random walk between samples and the volatility
    contribution is skipped (mirroring the per-node continuous-node treatment). The
    default network allocates no value-level ``tonic_volatility``, and the input-leaf
    override would drop its contribution anyway.
    """
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 2)).astype(np.float32)
    y = rng.standard_normal((5, 1)).astype(np.float32)

    net = (
        DeepNetwork()
        .add_layer(
            size=1,
            precision=5.0,
            expected_precision=5.0,
        )
        .add_layer(size=4)
        .add_layer(size=2)
    )
    # lr=0 so weights don't drift across samples — isolates the prediction step.
    net.fit(
        x=x,
        y=y,
        optimiser=optax.sgd(0.0),
        learning_kind="standard",
        record=("expected_precision",),
    )
    expected_precision = np.asarray(net.trajectories["expected_precision"][0])

    # The bottom (input) layer's expected_precision stays at its prior precision.
    np.testing.assert_allclose(
        expected_precision,
        5.0,
        rtol=1e-5,
        err_msg=(
            "DeepNetwork bottom layer's expected_precision is not the prior "
            "precision — is_input_layer override missing"
        ),
    )


def test_constant_input_is_linearly_coupled():
    """The bias enters predictions linearly, whatever the coupling function.

    A Linear -> GELU -> Linear network with bias columns must compute
    ``W1 @ gelu(W2 @ x + b2) + b1``: the constant bias node is wired in
    linearly (``g(1) = 1``), the same convention as the weight-learning step,
    the per-node backend, and the Rust backend (both force constant-state
    nodes to identity coupling). Applying the coupling function to the
    constant node would instead scale every bias by ``gelu(1)`` (~0.84), so
    the network would learn against a different forward function than the one
    it computes.
    """
    rng = np.random.default_rng(3)
    d, h = 4, 6
    w1 = jnp.asarray(rng.normal(size=(d, h)))
    b1 = jnp.asarray(rng.normal(size=(d,)))
    w2 = jnp.asarray(rng.normal(size=(h, d)))
    b2 = jnp.asarray(rng.normal(size=(h,)))
    x = jnp.asarray(rng.normal(size=(d,)))

    net = (
        DeepNetwork()
        .add_layer(size=d)  # output layer
        .add_layer(size=h, coupling_fn=jax.nn.gelu)  # hidden, GELU coupling
        .add_layer(size=d)  # input layer
    )
    elements = list(net.state.layers)
    elements[1] = dataclasses.replace(
        elements[1], weights_mean=jnp.concatenate([w1, b1[:, None]], axis=1)
    )
    elements[2] = dataclasses.replace(
        elements[2], weights_mean=jnp.concatenate([w2, b2[:, None]], axis=1)
    )
    net.state = dataclasses.replace(net.state, layers=tuple(elements))

    expected = w1 @ jax.nn.gelu(w2 @ x + b2) + b1
    np.testing.assert_allclose(net.predict(x), expected, rtol=1e-5, atol=1e-6)


def _set_weights(net: DeepNetwork, weights: dict) -> DeepNetwork:
    """Replace ``weights_mean`` on the given layers (index -> matrix)."""
    elements = list(net.state.layers)
    for i, w in weights.items():
        elements[i] = dataclasses.replace(elements[i], weights_mean=jnp.asarray(w))
    net.state = dataclasses.replace(net.state, layers=tuple(elements))
    return net


def _norm_rel_err(a, b) -> float:
    """Relative error between two arrays, measured in the Frobenius norm."""
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def test_input_error_routes_child_error_through_weights():
    """``input_error()`` returns the child's error routed back through the weights.

    Two linear layers without bias and with default (unit) precisions: the
    precision weighting is 1, so the message at the input (top) layer reduces
    to ``W.T @ (y - W @ x)`` — the output residual multiplied back through the
    connecting weight matrix.
    """
    rng = np.random.default_rng(1)
    w = rng.normal(size=(3, 2))
    x = jnp.asarray(rng.normal(size=(2,)))
    y = jnp.asarray(rng.normal(size=(3,)))

    net = (
        DeepNetwork()
        .add_layer(size=3, add_constant_input=False)
        .add_layer(size=2, add_constant_input=False)
    )
    _set_weights(net, {1: w})
    net.prediction(x).update(y)

    expected = jnp.asarray(w).T @ (y - jnp.asarray(w) @ x)
    np.testing.assert_allclose(net.input_error(), expected, rtol=1e-5, atol=1e-6)


# Feed-forward block used by the backprop-parity tests below:
# a Linear -> GELU -> Linear network, D -> H -> D, without biases.
_FF_D, _FF_H = 8, 16


def _ff_oracle_grads(w1, w2, x, y):
    """Backprop gradients of the squared-error loss on the same forward pass.

    The forward function mirrors the DeepNetwork exactly: the top (input)
    layer predicts the hidden layer linearly, and the hidden layer predicts
    the output layer through the GELU coupling.
    """

    def loss(w1_, w2_, x_):
        return 0.5 * jnp.sum((y - w1_ @ jax.nn.gelu(w2_ @ x_)) ** 2)

    return jax.grad(loss, argnums=(0, 1, 2))(w1, w2, x)


def _ff_net(hidden_kwargs: dict, top_kwargs: dict, leaf_kwargs: dict) -> DeepNetwork:
    return (
        DeepNetwork()
        .add_layer(size=_FF_D, add_constant_input=False, **leaf_kwargs)
        .add_layer(
            size=_FF_H,
            add_constant_input=False,
            coupling_fn=jax.nn.gelu,
            **hidden_kwargs,
        )
        .add_layer(size=_FF_D, add_constant_input=False, **top_kwargs)
    )


def test_ff_block_single_sweep_matches_backprop():
    """One local learning step on Linear -> GELU -> Linear matches backprop.

    The network is configured so that the single belief-propagation sweep
    reproduces the gradients of a squared-error loss on the identical forward
    function: volatility levels frozen, high prior precision on
    the hidden and input layers so their beliefs barely move during the update
    sweep, unit precision on the observed output layer, and the
    ``"precision_weighted"`` learning mode — the hidden layer's belief shift is
    its routed error divided by its posterior precision, and the
    precision-weighted gradient multiplies that same precision back in.

    Bias columns are excluded: the prediction step applies the coupling
    function to the constant bias node while the learning step treats it as
    linear, so with biases the two sides compute different forward functions.

    Measured agreement (norm-relative): ~5e-4 on the weight gradients and
    ~2e-3 on the input error message in float32; better than 1e-5 in float64.
    """
    rng = np.random.default_rng(42)
    w1 = jnp.asarray(rng.normal(size=(_FF_D, _FF_H)) * (2.0 / _FF_H) ** 0.5)
    w2 = jnp.asarray(rng.normal(size=(_FF_H, _FF_D)) * (2.0 / _FF_D) ** 0.5)
    x = jnp.asarray(rng.normal(size=(_FF_D,)))
    y = jnp.asarray(w1 @ jax.nn.gelu(w2 @ x) + rng.normal(size=(_FF_D,)))

    g_w1, g_w2, g_x = _ff_oracle_grads(w1, w2, x, y)

    high_precision = dict(
        volatility_parent=False,
        precision=1e4,
        expected_precision=1e4,
    )
    net = _ff_net(
        hidden_kwargs=high_precision,
        top_kwargs=high_precision,
        leaf_kwargs=dict(volatility_parent=False),
    )
    _set_weights(net, {1: w1, 2: w2})

    lr = 1e-3
    net.prediction(x).update(
        y, optimiser=optax.sgd(lr), learning_kind="precision_weighted"
    )

    # The applied weight change divided by -lr is the descent gradient.
    d_w1 = -(net.state.layers[1].weights_mean - w1) / lr
    d_w2 = -(net.state.layers[2].weights_mean - w2) / lr

    assert _norm_rel_err(d_w1, g_w1) < 1e-2
    assert _norm_rel_err(d_w2, g_w2) < 1e-2
    # Prediction errors follow the observed-minus-predicted convention, so the
    # input message is the negative of the loss gradient at the input.
    assert _norm_rel_err(net.input_error(), -g_x) < 1e-2


def test_input_side_gradient_precision_cancellation():
    """The input-side weight gradient equals backprop at default settings.

    The hidden layer's posterior mean shift is its routed error divided by its posterior
    precision; the ``"precision_weighted"`` gradient multiplies the resulting prediction
    error by that same posterior precision. The division cancels exactly, so the
    gradient of the weight matrix entering the top (input) layer matches backprop at any
    precision setting — checked here with all defaults.
    """
    rng = np.random.default_rng(7)
    w1 = jnp.asarray(rng.normal(size=(_FF_D, _FF_H)) * (2.0 / _FF_H) ** 0.5)
    w2 = jnp.asarray(rng.normal(size=(_FF_H, _FF_D)) * (2.0 / _FF_D) ** 0.5)
    x = jnp.asarray(rng.normal(size=(_FF_D,)))
    y = jnp.asarray(w1 @ jax.nn.gelu(w2 @ x) + rng.normal(size=(_FF_D,)))

    _, g_w2, _ = _ff_oracle_grads(w1, w2, x, y)

    net = _ff_net(hidden_kwargs={}, top_kwargs={}, leaf_kwargs={})
    _set_weights(net, {1: w1, 2: w2})

    lr = 1e-3
    net.prediction(x).update(
        y, optimiser=optax.sgd(lr), learning_kind="precision_weighted"
    )
    d_w2 = -(net.state.layers[2].weights_mean - w2) / lr

    assert _norm_rel_err(d_w2, g_w2) < 1e-3


def _ff_net_with_weights(rng) -> tuple[DeepNetwork, jnp.ndarray, jnp.ndarray]:
    """Build a default-config feed-forward net with random weights, plus the weights."""
    w1 = jnp.asarray(rng.normal(size=(_FF_D, _FF_H)) * (2.0 / _FF_H) ** 0.5)
    w2 = jnp.asarray(rng.normal(size=(_FF_H, _FF_D)) * (2.0 / _FF_D) ** 0.5)
    net = _ff_net(hidden_kwargs={}, top_kwargs={}, leaf_kwargs={})
    _set_weights(net, {1: w1, 2: w2})
    return net, w1, w2


def test_sample_step_matches_stateful_api():
    """The pure per-sample step reproduces the stateful prediction/update path.

    From the same state template, ``sample_step`` must return (a) the same input-layer
    error as ``net.prediction(x).update(y)`` followed by ``input_error()``, (b)
    precision increments equal to the change of the carried fields (value precision and
    the volatility level), and (c) weight gradients matching the weight change one SGD
    step applies.
    """
    from pyhgf.utils.vectorised_belief_propagation import sample_step

    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.normal(size=(_FF_D,)))
    y = jnp.asarray(rng.normal(size=(_FF_D,)))

    net, w1, w2 = _ff_net_with_weights(rng)
    template = net.state

    input_error, grads, increments = sample_step(template, x, y)

    # Beliefs-only stateful pass: input error and precision increments.
    net.prediction(x).update(y)
    np.testing.assert_allclose(input_error, net.input_error(), rtol=1e-5, atol=1e-7)
    for elem_before, elem_after, inc in zip(
        template.layers, net.state.layers, increments
    ):
        for field in ("precision", "mean_vol", "precision_vol"):
            np.testing.assert_allclose(
                inc[field],
                getattr(elem_after.state, field) - getattr(elem_before.state, field),
                rtol=1e-5,
                atol=1e-6,
            )

    # Learning stateful pass: gradients match the applied weight change.
    lr = 1e-3
    net_learn = _ff_net(hidden_kwargs={}, top_kwargs={}, leaf_kwargs={})
    _set_weights(net_learn, {1: w1, 2: w2})
    net_learn.prediction(x).update(
        y, optimiser=optax.sgd(lr), learning_kind="precision_weighted"
    )
    # atol: reconstructing the gradient from a float32 weight delta of ~lr·grad
    # loses ~(weight magnitude · float32 eps) / lr of absolute precision.
    for k in (1, 2):
        implied = (
            -(net_learn.state.layers[k].weights_mean - template.layers[k].weights_mean)
            / lr
        )
        np.testing.assert_allclose(grads[k], implied, rtol=1e-3, atol=1e-4)


def test_batch_update_averages_and_is_batch_size_invariant():
    """A batch counts as one observation: averaged updates, repetition-invariant.

    ``batch_update`` must apply the batch-mean of the per-sample weight gradients in one
    optimiser step, advance the precision state by the batch-mean of the per-sample
    increments, and return per-sample input errors matching the pure per-sample step.
    Feeding the same batch twice over must produce the same step.
    """
    from pyhgf.utils.vectorised_belief_propagation import sample_step

    rng = np.random.default_rng(23)
    batch = 4
    xb = jnp.asarray(rng.normal(size=(batch, _FF_D)))
    yb = jnp.asarray(rng.normal(size=(batch, _FF_D)))

    net, w1, w2 = _ff_net_with_weights(rng)
    template = net.state

    # Per-sample reference quantities from the pure step.
    ref = [sample_step(template, xb[i], yb[i]) for i in range(batch)]
    mean_grads = {
        k: jnp.mean(jnp.stack([r[1][k] for r in ref]), axis=0) for k in (1, 2)
    }
    mean_inc = jnp.mean(
        jnp.stack([r[2][1]["precision"] for r in ref]), axis=0
    )  # hidden-layer value precision

    lr = 1e-2
    net.batch_update(xb, yb, optimiser=optax.sgd(lr))

    for k in (1, 2):
        np.testing.assert_allclose(
            net.state.layers[k].weights_mean,
            template.layers[k].weights_mean - lr * mean_grads[k],
            rtol=1e-5,
            atol=1e-6,
        )
    np.testing.assert_allclose(
        net.state.layers[1].state.precision,
        template.layers[1].state.precision + mean_inc,
        rtol=1e-5,
        atol=1e-6,
    )
    assert net.input_errors.shape == (batch, _FF_D)
    for i in range(batch):
        np.testing.assert_allclose(net.input_errors[i], ref[i][0], rtol=1e-5, atol=1e-6)

    # The same samples twice over: averaging makes the step identical.
    net_twice = _ff_net(hidden_kwargs={}, top_kwargs={}, leaf_kwargs={})
    _set_weights(net_twice, {1: w1, 2: w2})
    net_twice.batch_update(
        jnp.concatenate([xb, xb]), jnp.concatenate([yb, yb]), optimiser=optax.sgd(lr)
    )
    for k in (1, 2):
        np.testing.assert_allclose(
            net_twice.state.layers[k].weights_mean,
            net.state.layers[k].weights_mean,
            rtol=1e-5,
            atol=1e-6,
        )
    np.testing.assert_allclose(
        net_twice.state.layers[1].state.precision,
        net.state.layers[1].state.precision,
        rtol=1e-5,
        atol=1e-6,
    )


def test_batch_update_freezing_flags():
    """``update_precisions=False`` and ``optimiser=None`` freeze their targets.

    Without precision updates, the carried fields stay exactly at their template values
    while the weights still learn (the mode used for exact comparisons against
    backpropagation). Without an optimiser, the weights stay exactly fixed while the
    precisions still adapt.
    """
    rng = np.random.default_rng(31)
    xb = jnp.asarray(rng.normal(size=(4, _FF_D)))
    yb = jnp.asarray(rng.normal(size=(4, _FF_D)))

    # Precisions frozen, weights learning.
    net, w1, w2 = _ff_net_with_weights(rng)
    template = net.state
    net.batch_update(xb, yb, optimiser=optax.sgd(1e-2), update_precisions=False)
    for elem_before, elem_after in zip(template.layers, net.state.layers):
        for field in ("precision", "mean_vol", "precision_vol"):
            np.testing.assert_array_equal(
                getattr(elem_after.state, field), getattr(elem_before.state, field)
            )
    assert not np.allclose(net.state.layers[1].weights_mean, w1)

    # Weights frozen, precisions adapting.
    net_frozen = _ff_net(hidden_kwargs={}, top_kwargs={}, leaf_kwargs={})
    _set_weights(net_frozen, {1: w1, 2: w2})
    template_frozen = net_frozen.state
    net_frozen.batch_update(xb, yb)
    np.testing.assert_array_equal(net_frozen.state.layers[1].weights_mean, w1)
    assert not np.allclose(
        net_frozen.state.layers[1].state.precision,
        template_frozen.layers[1].state.precision,
    )


def test_batch_update_from_predicted_states_matches():
    """Reusing the forward sweep's states gives the same step as re-sweeping.

    ``predict_states`` + ``batch_update(predicted=...)`` must produce the same new
    weights and per-sample input errors as the plain call, which re-runs the forward
    sweep internally. The reuse changes when the computation happens, not what it
    computes, but XLA can order the operations differently in the two paths: the input
    errors are compared at the float32 tolerance of the other batch update tests.
    """
    rng = np.random.default_rng(17)
    w1 = jnp.asarray(rng.normal(size=(_FF_D, _FF_H)) * (2.0 / _FF_H) ** 0.5)
    w2 = jnp.asarray(rng.normal(size=(_FF_H, _FF_D)) * (2.0 / _FF_D) ** 0.5)
    xb = jnp.asarray(rng.normal(size=(5, _FF_D)))
    yb = jnp.asarray(rng.normal(size=(5, _FF_D)))

    def fresh():
        net = _ff_net(hidden_kwargs={}, top_kwargs={}, leaf_kwargs={})
        return _set_weights(net, {1: w1, 2: w2})

    plain = fresh()
    np.testing.assert_allclose(
        fresh().predict_states(xb)[0], plain.predict(xb), rtol=1e-6, atol=1e-7
    )
    plain.batch_update(xb, yb, optimiser=optax.sgd(1e-2))

    reused = fresh()
    _, states = reused.predict_states(xb)
    reused.batch_update(xb, yb, optimiser=optax.sgd(1e-2), predicted=states)

    for k in (1, 2):
        np.testing.assert_allclose(
            reused.state.layers[k].weights_mean,
            plain.state.layers[k].weights_mean,
            rtol=1e-6,
            atol=1e-7,
        )
    np.testing.assert_allclose(
        reused.input_errors, plain.input_errors, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        reused.state.layers[1].state.precision,
        plain.state.layers[1].state.precision,
        rtol=1e-6,
        atol=1e-7,
    )


# ---------------------------------------------------------------------------
# ``update_input_layer``: the sweeps reaching the top (input) layer
# ---------------------------------------------------------------------------


def _three_layer(update_input_layer):
    """Build a 2 -> 4 -> 2 network, identical apart from the flag under test."""
    net = DeepNetwork(update_input_layer=update_input_layer)
    return (
        net
        .add_layer(size=2, add_constant_input=False)
        .add_layer(size=4, add_constant_input=False)
        .add_layer(size=2, add_constant_input=False)
    )


def test_input_layer_frozen_by_default():
    """Off (the default), no sweep writes anything to the top layer.

    This is the behaviour the Rust backend and the nodalised ``Network`` share, so it
    has to survive the flag being added.
    """
    net = _three_layer(False)
    before = net.state.layers[-1].state
    net.prediction(jnp.array([1.0, -1.0])).update(jnp.array([0.5, 0.5]))
    after = net.state.layers[-1].state

    for field in ("precision", "expected_precision", "mean_vol", "precision_vol"):
        np.testing.assert_array_equal(
            getattr(after, field), getattr(before, field), err_msg=field
        )
    # Only the clamp itself moved: mean and expected_mean are the predictors.
    np.testing.assert_array_equal(after.mean, jnp.array([1.0, -1.0]))
    np.testing.assert_array_equal(after.value_prediction_error, jnp.zeros(2))


def test_input_layer_precision_moves_but_mean_stays_on_the_predictors():
    """On, only the top layer's precision moves — its value stays on the input.

    The predictors are observed, and the weight update reads the top layer's mean back
    to build its parent-side factor, so that mean is not the network's to revise. Its
    precision is.
    """
    x = jnp.array([1.0, -1.0])
    net = _three_layer(True)
    net.prediction(x).update(jnp.array([0.5, 0.5]))
    top = net.state.layers[-1].state

    np.testing.assert_array_equal(top.expected_mean, x)
    np.testing.assert_array_equal(top.mean, x)
    # A layer pinned to its own prediction has no residual.
    np.testing.assert_array_equal(top.value_prediction_error, jnp.zeros(2))
    # Evidence arrived, so the belief sharpened past its own prediction.
    assert np.all(np.asarray(top.precision) > np.asarray(top.expected_precision))


def test_input_layer_weight_gradient_sees_the_clamped_predictors():
    """The top weight matrix is learned against the inputs that were supplied.

    The parent-side factor of the gradient is ``coupling_fn(parent.mean)``, so a top
    layer whose mean drifted off ``x`` would train its weights against an estimate of
    the input rather than the input. Turning the flag on must not change that factor.
    """
    rng = np.random.default_rng(3)
    w = rng.normal(size=(4, 2))
    x = jnp.asarray(rng.normal(size=(2,)))
    y = jnp.asarray(rng.normal(size=(2,)))

    grads = []
    for flag in (False, True):
        net = _three_layer(flag)
        _set_weights(net, {1: np.eye(2, 4), 2: w})
        before = np.asarray(net.state.layers[-1].weights_mean).copy()
        net.prediction(x).update(y, optimiser=optax.sgd(1e-2))
        grads.append(np.asarray(net.state.layers[-1].weights_mean) - before)

    # Same parent activation, same child error on this first step: same update.
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6, atol=1e-7)


def test_input_layer_precision_equilibrates_instead_of_running_away():
    """The clamped top layer's precision settles rather than growing without bound.

    Its volatility level is deliberately not updated: with the mean clamped the
    volatility prediction error can never be positive, so a layer that did update it
    would drive its own diffusion to zero and then accumulate evidence forever. Held
    at the tonic value, the diffusion bounds the precision.
    """
    x, y = jnp.array([1.0, -1.0]), jnp.array([0.5, 0.5])
    net = _three_layer(True)

    seen = []
    for step in range(2000):
        net.prediction(x).update(y)
        if step in (0, 999, 1999):
            seen.append(
                float(np.mean(np.asarray(net.state.layers[-1].state.precision)))
            )

    early, mid, late = seen
    assert early < mid  # evidence sharpens it ...
    assert np.isfinite(late)
    assert abs(late - mid) < 0.01 * mid  # ... then it settles
    # The volatility level was never touched, which is what supplies the ceiling.
    top = net.state.layers[-1].state
    np.testing.assert_array_equal(top.mean_vol, jnp.zeros(2))
    np.testing.assert_array_equal(top.precision_vol, jnp.ones(2))


def test_input_layer_posterior_precision_is_carried_to_the_next_prediction():
    """The posterior precision written on one step shapes the next step's prediction.

    This is the whole point of the flag: without the carry, ``expected_precision``
    at the top is a constant, and the layer below inherits a constant value-coupling
    variance no matter how much evidence has accumulated.
    """
    x, y = jnp.array([1.0, -1.0]), jnp.array([0.5, 0.5])
    net = _three_layer(True)

    net.prediction(x).update(y)
    first = np.asarray(net.state.layers[-1].state.precision).copy()
    hidden_first = np.asarray(net.state.layers[1].state.expected_precision).copy()

    for _ in range(20):
        net.prediction(x).update(y)
    later = np.asarray(net.state.layers[-1].state.precision)

    assert np.all(later > first)
    # A more precise input bleeds less uncertainty into the layer below, so that
    # layer's own predicted precision rises with it.
    assert np.all(
        np.asarray(net.state.layers[1].state.expected_precision) > hidden_first
    )


def test_input_layer_updated_under_batch_and_scan():
    """``fit`` and ``batch_update`` route through the same sweeps as ``update``.

    Both carry the top layer's precision forward (it is one of ``_CARRIED_FIELDS``), so
    neither should leave it at the value ``add_layer`` gave it.
    """
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(16, 2)))
    y = jnp.asarray(rng.normal(size=(16, 2)))

    for net in (
        _three_layer(True).fit(
            x, y, optimiser=optax.sgd(1e-3), learning_kind="standard"
        ),
        _three_layer(True).batch_update(
            x, y, optimiser=optax.sgd(1e-3), learning_kind="standard"
        ),
    ):
        precision = np.asarray(net.state.layers[-1].state.precision)
        assert np.all(np.isfinite(precision))
        assert not np.allclose(precision, 1.0)


def test_input_layer_precision_tracks_the_routed_evidence_not_the_residual():
    """The clamped input's precision follows the connection, not the fit."""
    rng = np.random.default_rng(7)
    w = rng.normal(size=(2, 2))
    x = jnp.asarray(rng.normal(size=(200, 2)))

    def settle(y, weights):
        net = (
            DeepNetwork(update_input_layer=True)
            .add_layer(size=2, add_constant_input=False)
            .add_layer(size=2, add_constant_input=False)
        )
        _set_weights(net, {1: weights})
        # Weights frozen, so nothing but the beliefs can move.
        net.fit(x, y, optimiser=optax.sgd(0.0), weight_update=False)
        return float(np.mean(np.asarray(net.state.layers[-1].state.precision)))

    explained = settle(jnp.asarray(np.asarray(x) @ w.T), w)
    noise = settle(jnp.asarray(rng.normal(size=(200, 2))), w)
    assert explained == pytest.approx(noise, rel=1e-6)

    stronger = settle(jnp.asarray(np.asarray(x) @ w.T), 2.0 * w)
    assert stronger > explained


# ---------------------------------------------------------------------------
# ``feedforward_uncertainty``: withholding a parent's uncertainty
# ---------------------------------------------------------------------------


def _feedforward_net(feedforward_uncertainty):
    """Build a 2 -> 2 -> 2 chain, optionally propagating parent uncertainty."""
    net = DeepNetwork(
        coupling_fn=jax.nn.leaky_relu,
        feedforward_uncertainty=feedforward_uncertainty,
    )
    for _ in range(3):
        net.add_layer(size=2, add_constant_input=False, volatility_parent=True)
    return net


def test_feedforward_uncertainty_false_propagates_no_parent_uncertainty():
    """The default: value parents contribute nothing to a child's precision."""
    x = jnp.array([0.7, -0.4])
    local = _feedforward_net(False).prediction(x)

    for layer in local.state.layers:
        state = layer.state
        np.testing.assert_allclose(
            state.expected_precision,
            state.conditional_expected_precision,
            rtol=1e-6,
        )


def test_feedforward_uncertainty_true_propagates_parent_uncertainty():
    """With the flag on, the value-coupling variance separates the two precisions."""
    x = jnp.array([0.7, -0.4])
    coupled = _feedforward_net(True).prediction(x)

    # The top layer has no value parent, so only the layers below it can differ.
    separated = [
        not np.allclose(
            np.asarray(layer.state.expected_precision),
            np.asarray(layer.state.conditional_expected_precision),
        )
        for layer in coupled.state.layers[:-1]
    ]
    assert any(separated), "the value-coupling variance should separate the two"


def test_feedforward_uncertainty_leaves_the_conditional_precision_alone():
    """The flag governs only the parent's contribution, not the layer's own."""
    x = jnp.array([0.7, -0.4])
    off = _feedforward_net(False).prediction(x)
    on = _feedforward_net(True).prediction(x)

    for a, b in zip(off.state.layers, on.state.layers):
        np.testing.assert_allclose(
            a.state.conditional_expected_precision,
            b.state.conditional_expected_precision,
            rtol=1e-6,
        )


def test_feedforward_uncertainty_defaults_to_off():
    """Value parents do not propagate their uncertainty unless asked to."""
    assert DeepNetwork().feedforward_uncertainty is False


def test_from_dict_forwards_network_level_settings():
    """Every network-level key of the config reaches the network and its state.

    ``from_dict`` reads the accepted keys off the constructor signature, so one
    test covers every flag at once: a key that reached only the network object
    would leave the built network running the default rule while its config says
    otherwise. ``tonic_volatility`` is asserted through the parameter it
    allocates, since the state carries no copy of that flag.
    """
    net = DeepNetwork.from_dict({
        "layers": [{"size": 2}, {"size": 3}],
        "feedforward_uncertainty": True,
        "predict_precision": False,
        "update_input_layer": True,
        "tonic_volatility": True,
    })
    assert net.feedforward_uncertainty is True
    assert net.state.feedforward_uncertainty is True
    assert net.predict_precision is False
    assert net.state.predict_precision is False
    assert net.state.update_input_layer is True
    assert net.tonic_volatility is True
    assert net.state.layers[0].params.tonic_volatility is not None

    # Without the keys, every flag keeps its default.
    plain = DeepNetwork.from_dict({"layers": [{"size": 2}]})
    assert plain.state.update_input_layer is False
    assert plain.state.layers[0].params.tonic_volatility is None


def test_from_dict_ignores_keys_that_name_nothing():
    """Keys outside the constructor stay ignored, so configs may be annotated."""
    net = DeepNetwork.from_dict({"layers": [{"size": 2}, {"size": 3}], "note": "x"})
    assert net.n_layers == 2


def test_from_configs_forwards_network_level_settings():
    """``from_configs`` passes any remaining keyword to the constructor."""
    net = DeepNetwork.from_configs(
        [LayerConfig(size=2), LayerConfig(size=3)], feedforward_uncertainty=True
    )
    assert net.feedforward_uncertainty is True
    assert net.state.feedforward_uncertainty is True


# ---------------------------------------------------------------------------
# ``predict_precision``: the precision-prediction switch
# ---------------------------------------------------------------------------


def _precision_net(predict_precision, volatility_parent=True):
    """Build a 2 -> 2 -> 2 chain whose interior layer imports parent uncertainty."""
    net = DeepNetwork(
        coupling_fn=jax.nn.leaky_relu, predict_precision=predict_precision
    )
    for _ in range(3):
        net.add_layer(
            size=2, add_constant_input=False, volatility_parent=volatility_parent
        )
    return net


def test_predict_precision_false_freezes_every_predicted_precision():
    """With the flag off, prediction produces means and leaves precisions alone."""
    x = jnp.array([0.7, -0.4])
    frozen = _precision_net(False).prediction(x)

    for layer in frozen.state.layers:
        state = layer.state
        np.testing.assert_allclose(state.expected_precision, state.precision, rtol=1e-6)
        np.testing.assert_allclose(
            state.conditional_expected_precision, state.precision, rtol=1e-6
        )
        np.testing.assert_allclose(state.effective_precision, 0.0, atol=0.0)


def test_predict_precision_false_leaves_the_volatility_level_untouched():
    """The volatility level is not advanced when the value precisions are frozen."""
    x = jnp.array([0.7, -0.4])
    net = _precision_net(False)
    before = [np.asarray(layer.state.mean_vol).copy() for layer in net.state.layers]
    after = net.prediction(x).state.layers

    for start, layer in zip(before, after):
        np.testing.assert_array_equal(np.asarray(layer.state.expected_mean_vol), start)
        np.testing.assert_array_equal(
            np.asarray(layer.state.expected_precision_vol),
            np.asarray(layer.state.precision_vol),
        )


def test_predict_precision_does_not_touch_the_predicted_means():
    """The flag governs precisions only; the expected means are identical."""
    x = jnp.array([0.7, -0.4])
    on = _precision_net(True).prediction(x).state.layers
    off = _precision_net(False).prediction(x).state.layers
    for a, b in zip(on, off):
        np.testing.assert_allclose(
            np.asarray(a.state.expected_mean),
            np.asarray(b.state.expected_mean),
            rtol=1e-6,
        )


def test_predict_precision_false_freezes_the_clamped_top_layer():
    """The two flags compose: a swept top layer still gets no precision prediction.

    ``update_input_layer`` is what routes the top element through
    :func:`~pyhgf.updates.vectorised.volatile.vectorised_root_prediction` — it is the
    only layer with no parent above to predict it. With ``predict_precision`` off that
    root prediction has to freeze exactly as an interior layer does, or the top would
    keep diffusing while the rest of the hierarchy stood still.
    """
    x, y = jnp.array([1.0, -1.0]), jnp.array([0.5, 0.5])

    def top_after_a_step(predict_precision):
        net = DeepNetwork(update_input_layer=True, predict_precision=predict_precision)
        for size in (2, 4, 2):
            net.add_layer(size=size, add_constant_input=False)
        net.prediction(x).update(y)
        # A second step, so the prediction reads a posterior precision the previous
        # step wrote rather than the value ``add_layer`` built.
        return net.prediction(x).state.layers[-1].state

    frozen = top_after_a_step(False)
    np.testing.assert_allclose(frozen.expected_precision, frozen.precision, rtol=1e-6)
    np.testing.assert_allclose(
        frozen.conditional_expected_precision, frozen.precision, rtol=1e-6
    )
    np.testing.assert_allclose(frozen.effective_precision, 0.0, atol=0.0)
    # The volatility level is not advanced either.
    np.testing.assert_array_equal(frozen.expected_mean_vol, frozen.mean_vol)
    np.testing.assert_array_equal(frozen.expected_precision_vol, frozen.precision_vol)

    # With the prediction on, the diffusion damps the carried precision instead.
    live = top_after_a_step(True)
    assert np.all(np.asarray(live.expected_precision) < np.asarray(live.precision))


def test_input_layer_precision_ignores_the_constant_node():
    """A constant input node carries no evidence about the predictors' precision.

    ``_top_precision_only`` drops the bias column before reading the routed evidence:
    the constant node is not a belief the network holds about the input, so its weights
    say nothing about how precise the observed predictors are. Its column is also what
    makes ``weights_mean`` one wider than the top layer's own precision, so leaving it
    in would not even be shape-compatible.
    """
    x, y = jnp.array([1.0, -1.0]), jnp.array([0.5, 0.5])
    rng = np.random.default_rng(11)
    body = rng.normal(size=(4, 2))

    def settle(bias_column):
        net = DeepNetwork(update_input_layer=True)
        net.add_layer(size=2, add_constant_input=False)
        net.add_layer(size=4, add_constant_input=False)
        net.add_layer(size=2, add_constant_input=bias_column is not None)
        if bias_column is None:
            _set_weights(net, {2: body})
        else:
            _set_weights(net, {2: np.hstack([body, bias_column[:, None]])})
        net.prediction(x).update(y)
        return np.asarray(net.state.layers[-1].state.precision)

    plain = settle(None)
    # The top layer keeps its own node count; the constant lives in the matrix only.
    assert plain.shape == (2,)
    np.testing.assert_allclose(settle(np.zeros(4)), plain, rtol=1e-6)
    # An enormous constant weight is still not evidence about the input.
    np.testing.assert_allclose(settle(np.full(4, 50.0)), plain, rtol=1e-6)


def test_predict_precision_default_is_on():
    """The default is the ordinary filter, in which precisions do move."""
    x = jnp.array([0.7, -0.4])
    net = DeepNetwork(coupling_fn=jax.nn.leaky_relu)
    assert net.predict_precision is True
    interior = _precision_net(True).prediction(x).state.layers[1].state
    # The volatility diffusion alone lowers the predicted precision below the prior.
    assert np.all(
        np.asarray(interior.conditional_expected_precision)
        < np.asarray(interior.precision)
    )


def test_fit_update_precisions_false_pins_precisions():
    """Static-cascade mode: precisions stay at their built values across a fit."""
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(32, 2)))
    y = jnp.asarray(rng.normal(size=(32, 2)))

    def build():
        return (
            DeepNetwork(coupling_fn=jax.nn.leaky_relu)
            .add_layer(size=2, add_constant_input=False, volatility_parent=False)
            .add_layer(
                size=4,
                add_constant_input=False,
                volatility_parent=False,
                precision=3.0,
            )
            .add_layer(size=2, add_constant_input=False, volatility_parent=False)
        )

    static = build()
    before = np.asarray(static.state.layers[1].weights_mean).copy()
    static.fit(
        x,
        y,
        optimiser=optax.sgd(1e-2),
        learning_kind="standard",
        update_precisions=False,
    )
    np.testing.assert_array_equal(
        static.state.layers[1].state.precision, jnp.full(4, 3.0)
    )
    assert not np.allclose(np.asarray(static.state.layers[1].weights_mean), before)

    # The default carries, so the two modes genuinely diverge.
    dynamic = build().fit(x, y, optimiser=optax.sgd(1e-2), learning_kind="standard")
    assert not np.allclose(np.asarray(dynamic.state.layers[1].state.precision), 3.0)


# ---------------------------------------------------------------------------
# The dead-gradient health check
# ---------------------------------------------------------------------------


def _stiff_deep_net(depth=8):
    """Build a pinned-stiff deep chain that silently kills belief-side gradients."""
    net = DeepNetwork(coupling_fn=jax.nn.leaky_relu, predict_precision=False).add_layer(
        size=3, kind="categorical", volatility_parent=False
    )
    for _ in range(depth):
        net.add_layer(
            size=8,
            volatility_parent=False,
            precision=10e6,
            expected_precision=10e6,
        )
    return net.add_layer(
        size=2,
        add_constant_input=False,
        coupling_fn=lambda x: x,
        volatility_parent=False,
        precision=1e6,
        expected_precision=1e6,
    ).weight_initialisation("he", key=jax.random.key(0))


def test_fit_warns_when_only_the_head_trains():
    """A network training only its head must not fail silently.

    Under the stiff pinned configuration the belief-side gradients are exactly zero
    above the first few matrices, so ``fit`` must raise ``DeadGradientWarning``.
    """
    from pyhgf.model.deep_network import DeadGradientWarning

    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.normal(size=(24, 2)))
    y = jnp.asarray(np.eye(3, dtype=np.float32)[rng.integers(0, 3, size=24)])

    with pytest.warns(DeadGradientWarning):
        _stiff_deep_net().fit(
            x, y, optimiser=optax.adam(1e-3), learning_kind="precision_weighted"
        )


def test_optimiser_state_survives_a_fresh_optimiser_object():
    """Constructing the optimiser inside the loop must not reset its moments."""
    rng = np.random.default_rng(31)
    x = jnp.asarray(rng.normal(size=(32, _FF_D)).astype(np.float32))
    y = jnp.asarray(rng.normal(size=(32, _FF_D)).astype(np.float32))

    def run(make_optimiser, steps=5):
        net, _, _ = _ff_net_with_weights(np.random.default_rng(31))
        sizes = []
        for _ in range(steps):
            before = np.asarray(net.state.layers[2].weights_mean).copy()
            net.batch_update(x, y, optimiser=make_optimiser(), update_precisions=False)
            sizes.append(
                float(
                    np.abs(np.asarray(net.state.layers[2].weights_mean) - before).max()
                )
            )
        return net, sizes

    shared = optax.adam(1e-2)
    _, reused = run(lambda: shared)
    net, fresh = run(lambda: optax.adam(1e-2))
    np.testing.assert_allclose(fresh, reused, rtol=1e-5)
    # The moments really are accumulating, so the comparison has content.
    assert fresh[-1] > fresh[0] * (1 + 1e-3), fresh

    # A different optimiser kind rebuilds the state instead of failing.
    net.batch_update(x, y, optimiser=optax.sgd(1e-2), update_precisions=False)

    # A rate change keeps the moments: the step scales with the new rate.
    net2, sizes = run(lambda: optax.adam(1e-2), steps=3)
    before = np.asarray(net2.state.layers[2].weights_mean).copy()
    net2.batch_update(x, y, optimiser=optax.adam(1e-1), update_precisions=False)
    scaled = float(np.abs(np.asarray(net2.state.layers[2].weights_mean) - before).max())
    assert 8.0 < scaled / sizes[-1] < 12.0, (scaled, sizes[-1])


# ---------------------------------------------------------------------------
# LayerStack directly above the observation layer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["volatile", "binary", "categorical"])
def test_stack_on_observed_leaf_matches_unrolled(kind):
    """A stack sitting directly on the observation layer matches the unrolled net.

    The bottom-up sweeps peel the stack's boundary slice so the clamped leaf child is
    handled with ``child_is_input_layer=True`` (and, in the learning factors, with its
    own kind): a leaf never moves its posterior precision, so treating it as an interior
    child would zero the evidence entering the whole stack.
    """
    from pyhgf.typing.vectorised import LayerStack

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.normal(size=(8, 2)).astype(np.float32))
    if kind == "volatile":
        y = rng.normal(size=(8, 4)).astype(np.float32)
    elif kind == "binary":
        y = rng.integers(0, 2, size=(8, 4)).astype(np.float32)
    else:
        y = np.eye(4, dtype=np.float32)[rng.integers(0, 4, size=8)]
    y = jnp.asarray(y)

    def build(stacked):
        net = DeepNetwork().add_layer(4, kind=kind)
        if stacked:
            net.add_layer_stack([4] * 6)
        else:
            for _ in range(6):
                net.add_layer(4)
        # sgd(0.05) diverges on some draws of this narrow network; this one keeps
        # every kind bounded, so the parity compares finite weights.
        return net.add_layer(2).weight_initialisation("xavier", key=jax.random.key(2))

    scanned, unrolled = build(True), build(False)
    # The auto-collapse no longer refuses a leaf of any kind directly below.
    stack_idx = next(
        i for i, e in enumerate(scanned.state.layers) if isinstance(e, LayerStack)
    )

    # Belief sweeps: every slice state matches the unrolled layer it stands for.
    for net in (scanned, unrolled):
        net.fit(
            x,
            y,
            optimiser=optax.sgd(0.05),
            weight_update=False,
            check_gradient_health=False,
        )
    stack = scanned.state.layers[stack_idx]
    for k in range(6):
        for field in ("mean", "precision", "expected_mean", "value_prediction_error"):
            np.testing.assert_allclose(
                np.asarray(getattr(stack.state, field)[k]),
                np.asarray(getattr(unrolled.state.layers[stack_idx + k].state, field)),
                atol=1e-6,
                err_msg=f"{kind}: slice {k} field {field}",
            )

    # Weight learning: the boundary slice's factors carry the leaf's evidence
    # and kind, so the learned weights match too.
    scanned, unrolled = build(True), build(False)
    for net in (scanned, unrolled):
        net.fit(x, y, optimiser=optax.sgd(0.05), check_gradient_health=False)
    stacked_weights = [
        np.asarray(w)
        for e in scanned.state.layers
        if e.weights_mean is not None
        for w in (e.weights_mean if isinstance(e, LayerStack) else [e.weights_mean])
    ]
    unrolled_weights = [
        np.asarray(e.weights_mean)
        for e in unrolled.state.layers
        if e.weights_mean is not None
    ]
    for wa, wb in zip(stacked_weights, unrolled_weights):
        np.testing.assert_allclose(wa, wb, atol=1e-5, err_msg=kind)


# ---------------------------------------------------------------------------
# Value-level tonic volatility (network flag, off by default)
# ---------------------------------------------------------------------------

_TONIC_D = 3


def _tonic_data(rng):
    x = jnp.asarray(rng.normal(size=(8, 2)).astype(np.float32))
    y = jnp.asarray(rng.normal(size=(8, _TONIC_D)).astype(np.float32))
    return x, y


def _tonic_net(**layer_kwargs_and_flag):
    """Build a 3-layer net; ``flag`` sets the network flag, the rest go per layer."""
    flag = layer_kwargs_and_flag.pop("flag", False)
    kw = layer_kwargs_and_flag
    return (
        DeepNetwork(tonic_volatility=flag)
        .add_layer(_TONIC_D, **kw)
        .add_layer(3, **kw)
        .add_layer(2, **kw)
        .weight_initialisation("xavier")
    )


def test_tonic_volatility_off_leaves_the_parameter_out():
    """Without the flag the field is structurally absent, and overrides raise."""
    net = DeepNetwork().add_layer(4).add_layer(3)
    assert all(layer.params.tonic_volatility is None for layer in net.state.layers)
    with pytest.raises(ValueError, match="tonic_volatility=True"):
        DeepNetwork().add_layer(4, tonic_volatility=-2.0)


def test_tonic_volatility_on_allocates_the_parameter():
    """The flag allocates ω at −4 by default, overridable per layer."""
    net = (
        DeepNetwork(tonic_volatility=True)
        .add_layer(4)
        .add_layer(3, tonic_volatility=-2.0)
    )
    np.testing.assert_allclose(net.state.layers[0].params.tonic_volatility, -4.0)
    np.testing.assert_allclose(net.state.layers[1].params.tonic_volatility, -2.0)


def test_tonic_volatility_zero_is_exactly_neutral():
    """Confirm that ω = 0 reproduces the flag-off network bit for bit.

    ω enters the log-volatility exponent additively, so the flag's default
    (off) is not a third behaviour but the ω = 0 point of the same family.
    """
    x, y = _tonic_data(np.random.default_rng(7))

    off = _tonic_net(flag=False)
    zero = _tonic_net(flag=True, tonic_volatility=0.0)
    for net in (off, zero):
        net.fit(x, y, optimiser=optax.sgd(0.1), check_gradient_health=False)

    assert np.array_equal(np.asarray(off.predict(x)), np.asarray(zero.predict(x)))
    for l_off, l_zero in zip(off.state.layers, zero.state.layers):
        assert np.array_equal(
            np.asarray(l_off.state.expected_precision),
            np.asarray(l_zero.state.expected_precision),
        )


def test_tonic_volatility_default_changes_the_filter():
    """Confirm ω = −4 (the restored default) adds diffusion flag-off lacks."""
    x, y = _tonic_data(np.random.default_rng(7))

    off = _tonic_net(flag=False)
    on = _tonic_net(flag=True)
    for net in (off, on):
        net.fit(x, y, optimiser=optax.sgd(0.1), check_gradient_health=False)

    assert not np.array_equal(np.asarray(off.predict(x)), np.asarray(on.predict(x)))


def test_tonic_volatility_diffuses_a_layer_without_volatility_parent():
    """Confirm ω alone drives a random walk when no volatility parent exists.

    The layer's predicted precision falls below the frozen (no-source) case.
    """
    x, y = _tonic_data(np.random.default_rng(7))

    def middle_precision(flag, **kw):
        net = (
            DeepNetwork(tonic_volatility=flag)
            .add_layer(_TONIC_D)
            .add_layer(3, volatility_parent=False, **kw)
            .add_layer(2)
            .weight_initialisation("xavier")
        )
        net.fit(x, y, optimiser=optax.sgd(0.1), check_gradient_health=False)
        return np.asarray(net.state.layers[1].state.expected_precision)

    frozen = middle_precision(False)
    diffusing = middle_precision(True, tonic_volatility=0.0)
    assert (diffusing < frozen).all(), (diffusing, frozen)


def test_tonic_volatility_reaches_the_scanned_layer_stack():
    """Confirm a collapsed ``LayerStack`` carries ω through its stacked params.

    Scanned-vs-unrolled parity is covered by
    ``test_stack_on_observed_leaf_matches_unrolled``; here ω only has to land in the
    stacked params and thread through the scan without breaking the sweeps.
    """
    from pyhgf.typing.vectorised import LayerStack

    net = (
        DeepNetwork(tonic_volatility=True)
        .add_layer(4)
        .add_layer_stack([4] * 6, tonic_volatility=-2.0)
        .add_layer(2)
        # sgd(0.1) diverges on some draws of this narrow network, with or without
        # ω; this draw stays finite.
        .weight_initialisation("xavier", key=jax.random.key(2))
    )
    stack = next(e for e in net.state.layers if isinstance(e, LayerStack))
    np.testing.assert_allclose(stack.params.tonic_volatility, -2.0)

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.normal(size=(8, 2)).astype(np.float32))
    y = jnp.asarray(rng.normal(size=(8, 4)).astype(np.float32))
    net.fit(x, y, optimiser=optax.sgd(0.1), check_gradient_health=False)
    assert np.isfinite(np.asarray(net.predict(x))).all()


def test_tonic_volatility_through_configs_and_dict():
    """The per-layer ω value survives the config path.

    The network-level flag itself is covered with the other constructor flags in
    ``test_from_dict_forwards_network_level_settings``.
    """
    config = {
        "layers": [
            {"size": _TONIC_D},
            {"size": 3, "tonic_volatility": -2.0},
            {"size": 2},
        ],
        "tonic_volatility": True,
    }
    net = DeepNetwork.from_dict(config)
    np.testing.assert_allclose(net.state.layers[1].params.tonic_volatility, -2.0)
    np.testing.assert_allclose(net.state.layers[0].params.tonic_volatility, -4.0)

    # A per-layer value without the network flag is rejected, not dropped.
    with pytest.raises(ValueError, match="tonic_volatility=True"):
        DeepNetwork.from_configs([
            LayerConfig(size=2),
            LayerConfig(size=2, tonic_volatility=-2.0),
        ])


# ---------------------------------------------------------------------------
# Posterior-step relaxation with a curved coupling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("relaxed_prediction", [True, False])
def test_relaxed_precision_curved_value_coupling(relaxed_prediction):
    r"""The relaxed precision update weights the first-order term of each child.

    With a tanh coupling, each interior value child :math:`a` contributes

    .. math::

        \frac{\bar{\pi}_a \, \pi_y}{\bar{\pi}_a + \pi_y} \, \alpha^2 g'^2, \qquad
        \pi_y = \pi_a - \hat{\pi}_a,

    to the parent's posterior precision, with the derivative taken at the parent's
    expected mean. Without the prediction-step relaxation
    (:math:`\bar{\pi}_a = \hat{\pi}_a`, the ``feedforward_uncertainty=False``
    default) the weight is :math:`\hat{\pi}_a \, \pi_y / \pi_a`.
    """
    alpha = np.array([0.8, -0.5])
    pi_a = np.array([3.0, 2.4])
    pi_hat_a = np.array([2.0, 1.5])
    pi_bar_a = np.array([2.5, 1.8]) if relaxed_prediction else pi_hat_a
    delta_a = np.array([0.4, -0.7])

    layer = dataclasses.replace(
        LayerState.create(1, has_volatility_parent=False),
        expected_mean=jnp.array([0.3]),
        expected_precision=jnp.array([1.2]),
    )
    child = dataclasses.replace(
        LayerState.create(2, has_volatility_parent=False),
        precision=jnp.asarray(pi_a),
        expected_precision=jnp.asarray(pi_hat_a),
        conditional_expected_precision=jnp.asarray(pi_bar_a),
        value_prediction_error=jnp.asarray(delta_a),
    )
    precision = vectorised_posterior_update_precision_value_level(
        layer, child, jnp.asarray(alpha[:, None]), jnp.tanh
    )

    g_prime = float(jax.grad(jnp.tanh)(0.3))
    pi_y = pi_a - pi_hat_a
    increment = pi_bar_a * pi_y / (pi_bar_a + pi_y) * alpha**2 * g_prime**2
    np.testing.assert_allclose(precision, [1.2 + increment.sum()], rtol=1e-5)

    if not relaxed_prediction:
        canonical = pi_hat_a * pi_y / pi_a * alpha**2 * g_prime**2
        np.testing.assert_allclose(precision, [1.2 + canonical.sum()], rtol=1e-5)


@pytest.mark.parametrize("volatility_updates", ["unbounded", "eHGF", "standard"])
def test_curved_network_volatility_levels_stay_bounded(volatility_updates):
    """The volatility levels of a tanh network stay bounded on unit-variance noise.

    With fixed weights and standard normal predictors and targets, the mean of the
    hidden layer's volatility level stays finite and of order one. With the second-order
    term of the coupling function in the value posterior precision, it grows by orders
    of magnitude within tens of samples.
    """
    rng = np.random.default_rng(201)
    weights = [rng.normal(scale=0.5, size=(2, 5)), rng.normal(scale=0.5, size=(4, 4))]
    x = rng.normal(size=(60, 3))
    y = rng.normal(size=(60, 2))

    net = DeepNetwork(volatility_updates=volatility_updates, coupling_fn=jnp.tanh)
    for size in (2, 4, 3):
        net = net.add_layer(size=size)
    layers = list(net.state.layers)
    for i, w in enumerate(weights, start=1):
        layers[i] = dataclasses.replace(layers[i], weights_mean=jnp.asarray(w))
    net.state = dataclasses.replace(net.state, layers=tuple(layers))
    net.fit(
        x,
        y,
        optimiser=optax.sgd(0.0),
        weight_update=False,
        record=("mean", "mean_vol"),
        check_gradient_health=False,
    )

    for field in ("mean", "mean_vol"):
        for trajectory in net.trajectories[field][:2]:
            assert np.isfinite(np.asarray(trajectory)).all()
    assert np.abs(np.asarray(net.trajectories["mean_vol"][1])).max() < 2.0


@pytest.mark.parametrize("volatility_updates", ["eHGF", "unbounded"])
def test_feedforward_uncertainty_counts_as_known_variance(volatility_updates):
    r"""The value parents' variance enters the volatility update as known variance.

    Moving that variance :math:`T = 1/\hat{\pi} - 1/\bar{\pi}` from the predicted
    precisions into the conditional predicted precision leaves the update unchanged.
    """
    from pyhgf.updates.vectorised.volatile.prediction_error import (
        vectorised_layer_prediction_error,
    )

    # Predicted precisions built from a carried variance, the predicted volatility
    # of the layer (no tonic volatility) and the value parents' variance.
    expected_mean_vol = jnp.array([0.3, -0.2])
    expected_precision_vol = jnp.array([1.2, 0.9])
    volatility = jnp.exp(expected_mean_vol)
    carried_variance = jnp.array([0.8, 0.5])
    value_coupling_variance = jnp.array([1.5, 0.3])
    conditional = 1.0 / (carried_variance + volatility)
    marginal = 1.0 / (carried_variance + volatility + value_coupling_variance)
    layer = dataclasses.replace(
        LayerState.create(2, has_volatility_parent=True),
        mean=jnp.array([0.6, -0.4]),
        expected_mean=jnp.array([0.1, 0.2]),
        precision=jnp.array([2.0, 1.6]),
        expected_precision=marginal,
        conditional_expected_precision=conditional,
        expected_mean_vol=expected_mean_vol,
        expected_precision_vol=expected_precision_vol,
    )
    params = LayerParams.create(2)

    def update(layer, feedforward_uncertainty):
        return vectorised_layer_prediction_error(
            layer,
            params,
            volatility_updates,
            time_step=1.0,
            feedforward_uncertainty=feedforward_uncertainty,
        )

    with_parents = update(layer, feedforward_uncertainty=True)
    moved = update(
        dataclasses.replace(layer, conditional_expected_precision=marginal),
        feedforward_uncertainty=False,
    )
    np.testing.assert_allclose(with_parents.mean_vol, moved.mean_vol, rtol=1e-5)
    np.testing.assert_allclose(
        with_parents.precision_vol, moved.precision_vol, rtol=1e-5
    )
    # Without that variance, the volatility level reads the layer as more volatile.
    without = update(layer, feedforward_uncertainty=False)
    assert not np.allclose(with_parents.precision_vol, without.precision_vol)


# ---------------------------------------------------------------------------
# ``carry_precision``: what a volatile layer carries from one sample to the next
# ---------------------------------------------------------------------------


def _carry_net(carry_precision, feedforward_uncertainty=False):
    """Build a 2 -> 3 -> 2 chain with a hidden layer of prior precision 3."""
    return (
        DeepNetwork(
            coupling_fn=jax.nn.leaky_relu,
            carry_precision=carry_precision,
            feedforward_uncertainty=feedforward_uncertainty,
        )
        .add_layer(size=2, add_constant_input=False)
        .add_layer(size=3, add_constant_input=False, precision=3.0)
        .add_layer(size=2, add_constant_input=False)
        .weight_initialisation("xavier", key=jax.random.key(0))
    )


def test_carry_precision_sets_the_volatility_parent_default():
    """Without carried precision, volatile layers have no volatility parent."""
    assert DeepNetwork().carry_precision is True
    on = DeepNetwork().add_layer(size=2, kind="binary").add_layer(size=3)
    off = (
        DeepNetwork(carry_precision=False)
        .add_layer(size=2, kind="binary")
        .add_layer(size=3)
    )
    assert [layer.has_volatility_parent for layer in on.state.layers] == [True, True]
    assert [layer.has_volatility_parent for layer in off.state.layers] == [True, False]
    with pytest.raises(ValueError, match="carry_precision=True"):
        DeepNetwork(carry_precision=False).add_layer(size=2).add_layer(
            size=3, volatility_parent=True
        )


def test_without_carry_every_sample_starts_from_the_prior_precision():
    """Each sample is predicted from the prior precision, not the last posterior."""
    rng = np.random.default_rng(0)
    x = jnp.tile(jnp.asarray(rng.normal(size=(1, 2))), (4, 1))
    y = jnp.tile(jnp.asarray(rng.normal(size=(1, 2))), (4, 1))

    net = _carry_net(carry_precision=False).fit(
        x,
        y,
        optimiser=optax.sgd(0.0),
        record=("precision", "expected_precision"),
        check_gradient_health=False,
    )
    # The posterior moves within each sample, the next sample starts again from 3.
    assert not np.allclose(net.trajectories["precision"][1], 3.0)
    np.testing.assert_array_equal(net.state.layers[1].state.precision, jnp.full(3, 3.0))
    # Identical samples and frozen weights: every sample sees the same prediction.
    expected = np.asarray(net.trajectories["expected_precision"][1])
    np.testing.assert_allclose(expected, np.broadcast_to(expected[0], expected.shape))


@pytest.mark.parametrize("feedforward_uncertainty", [False, True])
def test_carried_precision_is_the_conditional_posterior(feedforward_uncertainty):
    r"""A volatile layer carries :math:`\pi + \bar{\pi} - \hat{\pi}` to the next sample.

    Without feedforward uncertainty the two predicted precisions coincide and the
    posterior precision is carried unchanged.
    """
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.normal(size=(1, 2)))
    y = jnp.asarray(rng.normal(size=(1, 2)))
    fields = ("precision", "expected_precision", "conditional_expected_precision")
    net = _carry_net(True, feedforward_uncertainty).fit(
        x, y, optimiser=optax.sgd(0.0), record=fields, check_gradient_health=False
    )
    posterior, marginal, conditional = (
        np.asarray(net.trajectories[field][1][0]) for field in fields
    )
    if feedforward_uncertainty:
        assert np.all(conditional > marginal)
    else:
        np.testing.assert_array_equal(conditional, marginal)
    np.testing.assert_allclose(
        net.state.layers[1].state.precision,
        posterior + conditional - marginal,
        rtol=1e-6,
    )


@pytest.mark.parametrize("carry_precision", [False, True])
def test_manual_api_carries_once_at_the_next_prediction(carry_precision):
    """``update`` keeps the posterior; the next sweep starts from the carried precision.

    ``input_error`` reads the posterior left by ``update``, and predicting twice in a
    row carries the precision once.
    """
    rng = np.random.default_rng(2)
    x = jnp.asarray(rng.normal(size=(2,)))
    y = jnp.asarray(rng.normal(size=(2,)))
    net = _carry_net(carry_precision, feedforward_uncertainty=True)

    net.prediction(x).update(y)
    state = net.state.layers[1].state
    posterior = np.asarray(state.precision)
    carried = (
        posterior + state.conditional_expected_precision - state.expected_precision
        if carry_precision
        else np.full(3, 3.0)
    )
    assert not np.allclose(posterior, 3.0)
    np.testing.assert_allclose(
        net.input_error(), input_prediction_error(net.state), rtol=1e-6
    )

    net.prediction(x)
    np.testing.assert_allclose(net.state.layers[1].state.precision, carried, rtol=1e-6)
    second = np.asarray(net.state.layers[1].state.expected_precision)
    net.prediction(x)
    np.testing.assert_allclose(net.state.layers[1].state.precision, carried, rtol=1e-6)
    np.testing.assert_array_equal(net.state.layers[1].state.expected_precision, second)


@pytest.mark.parametrize("carry_precision", [False, True])
def test_batch_update_averages_the_carried_precision(carry_precision):
    """The batch template moves to the mean of the precisions the samples carry."""
    rng = np.random.default_rng(3)
    xb = jnp.asarray(rng.normal(size=(5, 2)))
    yb = jnp.asarray(rng.normal(size=(5, 2)))
    net = _carry_net(carry_precision, feedforward_uncertainty=True)
    template = net.state

    carried = []
    for xi, yi in zip(xb, yb):
        state = update_sweep(prediction_sweep(template, xi), yi).layers[1].state
        carried.append(
            state.precision
            + state.conditional_expected_precision
            - state.expected_precision
        )

    net.batch_update(xb, yb)
    expected = np.mean(carried, axis=0) if carry_precision else np.full(3, 3.0)
    np.testing.assert_allclose(net.state.layers[1].state.precision, expected, rtol=1e-5)


def _small_network():
    return (
        DeepNetwork(feedforward_uncertainty=True)
        .add_layer(1, add_constant_input=False, volatility_parent=False)
        .add_layer(2, add_constant_input=False, volatility_parent=False)
        .add_layer(2, add_constant_input=False, volatility_parent=False)
    )


def _weighted_batch_update(x, y, sample_weight, kind="precision_weighted"):
    """Leaves of the small network's state after one weighted batch update."""
    net = _small_network()
    learning = (
        {"optimiser": optax.sgd(0.1)}
        if kind == "precision_weighted"
        else {"learning_kwargs": {"window": 100.0}}
    )
    net.batch_update(x, y, learning_kind=kind, sample_weight=sample_weight, **learning)
    return jax.tree_util.tree_leaves(net.state)


@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_batch_update_sample_weight_is_normalised(scale):
    """Weights act through their proportions, and zero-weight rows count as absent."""
    x = jnp.array([[0.2, -0.5], [9.0, 8.0], [-0.7, 0.4], [-7.0, 6.0]])
    y = jnp.array([[0.6], [3.0], [0.1], [-2.0]])
    weighted = _weighted_batch_update(x, y, scale * jnp.array([0.02, 0.0, 0.05, 0.0]))
    reference = _weighted_batch_update(x[::2], y[::2], jnp.array([2.0, 5.0]))
    for actual, expected in zip(weighted, reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7)


def test_batch_update_sample_weight_counts_observations_under_synaptic_uncertainty():
    """The weight-belief rule sums the samples: a weight is a number of observations.

    Zero-weight rows count as absent, and a sample of weight two counts as the same
    sample seen twice.
    """
    kind = "synaptic_uncertainty"
    x = jnp.array([[0.2, -0.5], [9.0, 8.0], [-0.7, 0.4], [-7.0, 6.0]])
    y = jnp.array([[0.6], [3.0], [0.1], [-2.0]])
    weighted = _weighted_batch_update(x, y, jnp.array([1.0, 0.0, 2.0, 0.0]), kind)
    reference = _weighted_batch_update(
        x[jnp.array([0, 2, 2])], y[jnp.array([0, 2, 2])], jnp.ones(3), kind
    )
    for actual, expected in zip(weighted, reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7)


def test_batch_update_zero_total_weight_contributes_no_data():
    """With SGD, a batch whose weights sum to zero leaves every belief unchanged."""
    x, y = jnp.array([[0.2, -0.5], [1.3, 0.8]]), jnp.array([[0.6], [-0.3]])
    initial = jax.tree_util.tree_leaves(_small_network().state)
    updated = _weighted_batch_update(x, y, jnp.zeros(2))
    for actual, expected in zip(updated, initial, strict=True):
        np.testing.assert_array_equal(actual, expected)


# ------------------------------------------------------------ covariance within layers


def _linear_network(
    width,
    layer_covariance,
    seed=0,
    input_precision=1e12,
    n_outputs=3,
    observation_precision=1.0,
):
    """Build a random linear network of three hidden layers, 2 inputs and no biases.

    The top layer, clamped to the predictors, has the precision ``input_precision``.
    Returns the network state with the weights installed, and the weights, the
    conditional precisions of the hidden layers and a point ``(x, y)``.
    """
    rng = np.random.default_rng(seed)
    sizes = (n_outputs, width, width, width, 2)
    weights = [
        rng.normal(size=(sizes[k - 1], sizes[k])) / np.sqrt(sizes[k])
        for k in range(1, 5)
    ]
    own = [rng.uniform(5.0, 50.0, size=width) for _ in range(3)]
    x, y = rng.normal(size=2), 2.0 * rng.normal(size=n_outputs)
    net = DeepNetwork(
        coupling_fn=lambda v: v,
        tonic_volatility=True,
        feedforward_uncertainty=True,
        layer_covariance=layer_covariance,
    )
    layer = {
        "volatility_parent": False,
        "tonic_volatility": -40.0,
        "add_constant_input": False,
    }
    net.add_layer(size=n_outputs, precision=observation_precision, **layer)
    for precision in own:
        net.add_layer(size=width, precision=precision, **layer)
    net.add_layer(
        size=2,
        precision=input_precision,
        expected_precision=input_precision,
        conditional_expected_precision=input_precision,
        **layer,
    )
    layers = list(net.state.layers)
    for k in range(1, 5):
        layers[k] = dataclasses.replace(
            layers[k], weights_mean=jnp.asarray(weights[k - 1])
        )
    state = dataclasses.replace(net.state, layers=tuple(layers))
    return state, weights, own, x, y


def _linear_network_moments(weights, own, x, observation_precision=1.0):
    """Prior mean and covariance of (h1, h2, h3, y) given x, h1 at the bottom."""
    w1, w2, w3, w4 = weights
    n_outputs, width = w1.shape
    blocks = [np.diag(1 / own[2]), np.diag(1 / own[1]), np.diag(1 / own[0])]
    blocks.append(np.eye(n_outputs) / observation_precision)
    maps = [w4 @ x]
    # Each layer as a linear function of the independent noises of the layers above.
    a3 = [np.eye(width), 0, 0, 0]
    a2 = [w3, np.eye(width), 0, 0]
    a1 = [w2 @ w3, w2, np.eye(width), 0]
    ay = [w1 @ w2 @ w3, w1 @ w2, w1, np.eye(n_outputs)]
    rows = []
    for row in (a1, a2, a3, ay):
        rows.append(
            np.hstack([
                block if not np.isscalar(block) else np.zeros((row[0].shape[0], n))
                for block, n in zip(row, (width, width, width, n_outputs))
            ])
        )
    a = np.vstack(rows)
    noise = np.zeros((3 * width + n_outputs, 3 * width + n_outputs))
    for i, block in enumerate(blocks):
        n = block.shape[0]
        start = i * width
        noise[start : start + n, start : start + n] = block
    cov = a @ noise @ a.T
    m3 = maps[0]
    mean = np.concatenate([w2 @ w3 @ m3, w3 @ m3, m3, w1 @ w2 @ w3 @ m3])
    return mean, cov


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
def test_layer_covariance_is_exact_on_linear_layers(coupling_moments):
    """With a covariance per layer, one sweep gives the exact Gaussian posterior.

    On a linear network three units wide, every hidden layer's posterior mean and
    marginal precision, and the predictive precision of the outputs, match exact
    conditioning of the joint Gaussian of the hidden layers and the outputs. A linear
    coupling function leaves no residual, so both coupling moments give this posterior.
    """
    width = 3
    state, weights, own, x, y = _linear_network(width, layer_covariance=True)
    state = dataclasses.replace(state, coupling_moments=coupling_moments)
    mean, cov = _linear_network_moments(weights, own, x)
    n = 3 * width
    predicted = prediction_sweep(state, jnp.asarray(x))
    np.testing.assert_allclose(
        predicted.layers[0].state.expected_precision,
        1 / np.diag(cov[n:, n:]),
        rtol=1e-4,
    )
    swept = update_sweep(predicted, jnp.asarray(y))
    gain = cov[:n, n:] @ np.linalg.inv(cov[n:, n:])
    post_mean = mean[:n] + gain @ (y - mean[n:])
    post_var = np.diag(cov[:n, :n] - gain @ cov[n:, :n])
    for k in (1, 2, 3):
        block = slice((k - 1) * width, k * width)
        np.testing.assert_allclose(
            swept.layers[k].state.mean, post_mean[block], rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            swept.layers[k].state.precision, 1 / post_var[block], rtol=1e-4
        )


@pytest.mark.parametrize("n_outputs", [2, 6])
def test_layer_covariance_is_exact_under_precise_observations(n_outputs):
    """The posterior stays exact when the evidence is large against the predictions.

    Four hidden units per layer, below and above the number of outputs, with an
    observation precision of 1e6 in single precision. The evidence matrix then has
    entries that differ by more than single precision resolves.
    """
    width = 4
    settings = {"n_outputs": n_outputs, "observation_precision": 1e6}
    state, weights, own, x, y = _linear_network(width, True, **settings)
    mean, cov = _linear_network_moments(weights, own, x, 1e6)
    n = 3 * width
    swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
    gain = np.linalg.solve(cov[n:, n:], cov[n:, :n]).T
    post_mean = mean[:n] + gain @ (y - mean[n:])
    post_var = np.diag(cov[:n, :n] - gain @ cov[n:, :n])
    for k in (1, 2, 3):
        block = slice((k - 1) * width, k * width)
        np.testing.assert_allclose(
            swept.layers[k].state.mean, post_mean[block], rtol=1e-3, atol=1e-3
        )
        np.testing.assert_allclose(
            swept.layers[k].state.precision, 1 / post_var[block], rtol=1e-3
        )


@pytest.mark.parametrize("n_rows, n_columns", [(2, 5), (7, 5), (2, 3), (3, 9)])
def test_posterior_factor_is_the_gaussian_posterior(n_rows, n_columns):
    """The square root and the gain give the Gaussian posterior of five nodes.

    The square root of the prediction has fewer, as many or more columns than the nodes,
    and the evidence fewer or more rows. In single precision, the posterior variance of
    a node that the evidence determines about a million times better than the prediction
    keeps a relative error below 2e-6, which a square root formed as the predicted one
    minus a correction exceeds.
    """
    rng = np.random.default_rng(n_rows * 10 + n_columns)
    n = 5
    prior_root = rng.normal(size=(n, n_columns))
    evidence_root = rng.normal(size=(n_rows, n))
    evidence_root[0] = 0.0
    evidence_root[0, 0] = 1e3 / np.linalg.norm(prior_root[0])
    prior_root = prior_root.astype(np.float32).astype(np.float64)
    evidence_root = evidence_root.astype(np.float32).astype(np.float64)
    predicted = prior_root @ prior_root.T
    crossing = evidence_root @ predicted
    covariance = predicted - crossing.T @ np.linalg.solve(
        np.eye(n_rows) + crossing @ evidence_root.T, crossing
    )
    root, gain = posterior_factor(
        jnp.asarray(prior_root, jnp.float32), jnp.asarray(evidence_root, jnp.float32)
    )
    assert root.shape == (n, n_columns + n_rows)
    variance = np.sum(np.asarray(root, np.float64) ** 2, axis=1)
    assert np.diag(predicted)[0] / covariance[0, 0] > 5e5
    np.testing.assert_allclose(variance, np.diag(covariance), rtol=2e-6)
    np.testing.assert_allclose(gain, covariance @ evidence_root.T, rtol=1e-4, atol=1e-6)


def test_layer_covariance_carries_the_precision_given_the_parents():
    """Every hidden layer carries its posterior precision given its value parents.

    The reference conditions the joint Gaussian of a linear network on the outputs and
    on the layer above. The top hidden layer has the clamped predictors as parents.
    """
    width = 3
    state, weights, own, x, y = _linear_network(width, layer_covariance=True)
    _, cov = _linear_network_moments(weights, own, x)
    n = 3 * width
    swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
    carried = carry_precisions(swept)
    for k in (1, 2, 3):
        layer = np.arange((k - 1) * width, k * width)
        above = np.arange(k * width, (k + 1) * width) if k < 3 else np.array([], int)
        given = np.concatenate([above, np.arange(n, n + 3)])
        explained = cov[np.ix_(layer, given)] @ np.linalg.solve(
            cov[np.ix_(given, given)], cov[np.ix_(given, layer)]
        )
        variance = np.diag(cov[np.ix_(layer, layer)] - explained)
        np.testing.assert_allclose(
            carried.layers[k].state.precision, 1 / variance, rtol=1e-4
        )


@pytest.mark.parametrize("max_posterior_precision", [1e10, 20.0])
def test_layer_covariance_learns_from_the_error_sent_to_each_unit(
    max_posterior_precision,
):
    """The weights predicting a hidden layer follow the message each unit received.

    One gradient step at a rate of one moves them by the outer product of the message
    and the posterior mean of the parents, with the message formed here from the weights
    and the precisions. The lower cap is one the posterior precisions reach.
    """
    state, weights, own, x, y = _linear_network(3, layer_covariance=True)
    state = dataclasses.replace(state, max_posterior_precision=max_posterior_precision)
    swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
    optimiser = optax.sgd(1.0)
    opt_state = optimiser.init(swept.weights_tuple())
    learned, _ = learn_sweep(swept, opt_state, optimiser, "precision_weighted")
    evidence = weights[0].T @ weights[0]
    message = weights[0].T @ (y - np.linalg.multi_dot(weights) @ x)
    for k in (2, 3, 4):
        step = learned.layers[k].weights_mean - swept.layers[k].weights_mean
        np.testing.assert_allclose(
            step, np.outer(message, swept.layers[k].state.mean), rtol=1e-3, atol=1e-5
        )
        if k < 4:
            relaxed = np.diag(own[k - 2]) @ np.linalg.inv(
                np.diag(own[k - 2]) + evidence
            )
            message = weights[k - 1].T @ relaxed @ message
            evidence = weights[k - 1].T @ relaxed @ evidence @ weights[k - 1]


@pytest.mark.parametrize("input_precision", [1.0, 1e12])
@pytest.mark.parametrize("n_outputs", [2, 6])
def test_layer_covariance_input_error_is_the_gradient_at_the_predictors(
    n_outputs, input_precision
):
    """The input error is the gradient of the log density of the observations.

    The reference takes the predictors of a linear network as known, so it does not
    depend on the precision of the input layer.
    """
    state, weights, own, x, y = _linear_network(
        4, True, n_outputs=n_outputs, input_precision=input_precision
    )
    mean, cov = _linear_network_moments(weights, own, x)
    n = 3 * 4
    swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
    gradient = np.linalg.multi_dot(weights).T @ np.linalg.solve(
        cov[n:, n:], y - mean[n:]
    )
    np.testing.assert_allclose(
        input_prediction_error(swept), gradient, rtol=1e-4, atol=1e-5
    )


def test_layer_covariance_input_error_without_hidden_layers():
    """The input error reads the weights that predicted, not the ones learned after.

    With no hidden layer it is the precision-weighted prediction error routed back
    through the weights and the slope of the coupling function.
    """
    net = DeepNetwork(
        coupling_fn=jnp.tanh, feedforward_uncertainty=True, layer_covariance=True
    )
    net.add_layer(size=3, precision=2.0, volatility_parent=False).add_layer(size=2)
    net = net.weight_initialisation("orthogonal", key=jax.random.key(0))
    weights = np.asarray(net.state.layers[1].weights_mean)
    x, y = np.array([0.4, -1.1]), np.array([1.0, 0.0, -0.5])
    net.prediction(x).update(y, optimiser=optax.sgd(0.5))
    assert np.abs(np.asarray(net.state.layers[1].weights_mean) - weights).max() > 0.1
    error = y - weights[:, :2] @ np.tanh(x) - weights[:, 2]
    np.testing.assert_allclose(
        net.input_error(),
        (1 - np.tanh(x) ** 2) * (weights[:, :2].T @ (2.0 * error)),
        rtol=1e-5,
    )


def test_layer_covariance_leaves_a_unit_without_evidence_alone():
    """A unit the observations do not depend on keeps its precision and its weights.

    Two units share a value parent whose variance stays large. The outputs read the
    first unit alone, which tells about the parent, and through it about the second.
    """
    net = DeepNetwork(
        coupling_fn=lambda v: v,
        tonic_volatility=True,
        feedforward_uncertainty=True,
        layer_covariance=True,
    )
    layer = {"volatility_parent": False, "add_constant_input": False}
    net.add_layer(size=2, precision=10.0, tonic_volatility=-40.0, **layer)
    net.add_layer(size=2, precision=1.0, tonic_volatility=-40.0, **layer)
    net.add_layer(size=1, precision=0.05, tonic_volatility=0.0, **layer)
    net.add_layer(size=1, precision=1e10, tonic_volatility=-40.0, **layer)
    layers = list(net.state.layers)
    layers[1] = dataclasses.replace(
        layers[1], weights_mean=jnp.array([[1.0, 0.0], [2.0, 0.0]])
    )
    net.state = dataclasses.replace(net.state, layers=tuple(layers))
    x, y = np.full((200, 1), 0.3), np.ones((200, 2))
    net.fit(x, y, weight_update=False, optimiser=optax.sgd(1e-2))
    first, second = net.state.layers[1].state.precision
    np.testing.assert_allclose(second, 1.0, rtol=1e-3)
    np.testing.assert_allclose(first, 1.0 + 200 * 50.0, rtol=1e-3)
    before = np.asarray(net.state.layers[2].weights_mean)
    net.fit(x[:1], y[:1], optimiser=optax.sgd(1e-2), check_gradient_health=False)
    after = np.asarray(net.state.layers[2].weights_mean)
    assert after[0, 0] != before[0, 0]
    assert after[1, 0] == before[1, 0]


@pytest.mark.parametrize(
    "coupling_moments, volatility_parent", [("taylor", True), ("exact", False)]
)
def test_layer_covariance_stays_finite_with_undetermined_units(
    coupling_moments, volatility_parent
):
    """Hidden layers wider than the outputs keep finite beliefs over many samples.

    Three outputs leave most directions of sixteen hidden units without evidence, and
    the volatility parents let the variance along them grow. With the exact moments, the
    predicted mean of a layer grows with the variance of its value parents, with or
    without the covariance, so the means are bounded without volatility parents only.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 2))
    y = np.tanh(x @ rng.normal(size=(2, 3)))
    net = DeepNetwork(
        coupling_fn=jax.nn.leaky_relu,
        feedforward_uncertainty=True,
        layer_covariance=True,
        coupling_moments=coupling_moments,
    )
    net.add_layer(size=3, precision=1.0, volatility_parent=False)
    for _ in range(2):
        net.add_layer(size=16, volatility_parent=volatility_parent)
    net.add_layer(size=2, precision=1e4, volatility_parent=False)
    net = net.weight_initialisation("orthogonal", key=jax.random.key(0))
    net.fit(x, y, optimiser=optax.adam(1e-3), record=("mean", "precision"))
    for k in (1, 2):
        assert np.isfinite(np.asarray(net.trajectories["precision"][k])).all()
        assert np.abs(np.asarray(net.trajectories["mean"][k])).max() < 100


def test_layer_covariance_with_one_unit_matches_the_diagonal_updates():
    """With one unit per layer, the covariance updates are the diagonal ones."""
    for layer_covariance in (False, True):
        state, *_ = _linear_network(1, layer_covariance=layer_covariance)
        x, y = jnp.array([0.4, -1.1]), jnp.array([1.0, 0.0, -0.5])
        swept = update_sweep(prediction_sweep(state, x), y)
        if layer_covariance:
            covariance_states = swept.layers
        else:
            diagonal_states = swept.layers
    for a, b in zip(diagonal_states[:-1], covariance_states[:-1]):
        np.testing.assert_allclose(a.state.mean, b.state.mean, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(a.state.precision, b.state.precision, rtol=1e-5)


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
@pytest.mark.parametrize("volatility_updates", ["eHGF", "standard", "unbounded"])
def test_layer_covariance_with_one_unit_learns_the_same_volatility(
    volatility_updates, coupling_moments
):
    """With one unit per layer, the beliefs match the diagonal ones over many samples.

    The hidden layers have volatility parents, whose updates read the precisions that
    the covariance updates write.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 1))
    y = np.tanh(1.5 * x) + 0.1 * rng.normal(size=(100, 1))
    fields = ("mean", "precision", "expected_precision", "mean_vol", "precision_vol")
    trajectories = []
    for layer_covariance in (False, True):
        net = DeepNetwork(
            coupling_fn=jax.nn.leaky_relu,
            feedforward_uncertainty=True,
            layer_covariance=layer_covariance,
            volatility_updates=volatility_updates,
            coupling_moments=coupling_moments,
        )
        net.add_layer(size=1, precision=2.0, volatility_parent=False)
        for _ in range(2):
            net.add_layer(size=1)
        net.add_layer(size=1, precision=100.0, volatility_parent=False)
        net.fit(x, y, optimiser=optax.sgd(1e-3), record=fields)
        trajectories.append(net.trajectories)
    diagonal, covariance = trajectories
    for k in (1, 2):
        assert np.ptp(np.asarray(diagonal["mean_vol"][k])) > 0.1
        for name in fields:
            np.testing.assert_allclose(
                covariance[name][k], diagonal[name][k], rtol=1e-3, atol=1e-4
            )


def test_layer_covariance_carries_the_observation_precision_unchanged():
    """The observed layer keeps its precision from one sample to the next.

    Its expected precision is that of the predictive distribution, below the conditional
    one. Carrying the difference as evidence would raise the observation precision at
    every sample, and with it the evidence every hidden layer receives.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2))
    y = x @ rng.normal(size=(2, 3)) + rng.normal(size=(200, 3))
    for volatility_parent in (False, True):
        net = DeepNetwork(
            coupling_fn=lambda v: v, feedforward_uncertainty=True, layer_covariance=True
        )
        net.add_layer(size=3, precision=1.0, volatility_parent=False)
        for _ in range(2):
            net.add_layer(size=4, precision=1.0, volatility_parent=volatility_parent)
        net.add_layer(size=2, precision=1e4, volatility_parent=False)
        net.fit(x, y, weight_update=False, optimiser=optax.sgd(1e-2))
        np.testing.assert_array_equal(net.state.layers[0].state.precision, 1.0)
        for layer in net.state.layers[1:-1]:
            assert np.isfinite(np.asarray(layer.state.precision)).all()


def test_input_layer_precision_sets_its_expected_precision():
    """The precision of the input layer is also its expected precision.

    An explicit expected precision takes over, and a layer stops being the input layer
    when another one is added above it.
    """
    net = DeepNetwork().add_layer(size=2).add_layer(size=3, precision=5.0)
    state = net.state.layers[-1].state
    np.testing.assert_array_equal(state.precision, 5.0)
    np.testing.assert_array_equal(state.expected_precision, 5.0)
    np.testing.assert_array_equal(state.conditional_expected_precision, 5.0)

    net.add_layer(size=2, precision=4.0, expected_precision=0.5)
    hidden, top = (layer.state for layer in net.state.layers[1:])
    np.testing.assert_array_equal(hidden.precision, 5.0)
    np.testing.assert_array_equal(hidden.expected_precision, 1.0)
    np.testing.assert_array_equal(hidden.conditional_expected_precision, 1.0)
    np.testing.assert_array_equal(top.precision, 4.0)
    np.testing.assert_array_equal(top.expected_precision, 0.5)
    np.testing.assert_array_equal(top.conditional_expected_precision, 0.5)


@pytest.mark.parametrize("layer_covariance", [False, True])
@pytest.mark.parametrize("precision", [0.1, 1e4])
def test_input_layer_precision_reaches_the_layer_below(layer_covariance, precision):
    """The input layer propagates the variance its precision gives, at every sample.

    Its precision stays the one it was given, below as above the default of one.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 2))
    y = 0.1 * x
    net = DeepNetwork(
        coupling_fn=lambda v: v,
        feedforward_uncertainty=True,
        layer_covariance=layer_covariance,
    )
    for size in (2, 3):
        net.add_layer(size=size, volatility_parent=False)
    net.add_layer(size=2, precision=precision, volatility_parent=False)
    predicted = prediction_sweep(net.state, jnp.asarray(x[0]))
    hidden, top = predicted.layers[1:]
    variance = 1.0 / np.asarray(hidden.state.conditional_expected_precision)
    np.testing.assert_allclose(
        1.0 / np.asarray(hidden.state.expected_precision),
        variance + np.sum(top.weights_mean[:, :2] ** 2, axis=1) / precision,
        rtol=1e-5,
    )
    net.fit(x, y, optimiser=optax.sgd(1e-3), check_gradient_health=False)
    top = net.state.layers[-1].state
    np.testing.assert_allclose(top.precision, precision, rtol=1e-6)
    np.testing.assert_allclose(top.expected_precision, precision, rtol=1e-6)


@pytest.mark.parametrize("kind", ["binary", "categorical", "continuous"])
@pytest.mark.parametrize("n_below", [0, 1])
def test_layer_covariance_accepts_volatile_layers_only(kind, n_below):
    """Adding a layer of another kind raises, at the bottom and above a layer."""
    net = DeepNetwork(feedforward_uncertainty=True, layer_covariance=True)
    for _ in range(n_below):
        net.add_layer(size=2)
    with pytest.raises(ValueError, match=f"every layer to be volatile, not '{kind}'"):
        net.add_layer(size=2, kind=kind)
    assert net.layer_sizes == [2] * n_below


def test_layer_covariance_sweep_rejects_unsupported_states():
    """The sweeps check a state assembled without the ``DeepNetwork`` checks."""
    state, *_ = _linear_network(2, layer_covariance=True)
    x = jnp.array([0.4, -1.1])
    layers = list(state.layers)
    layers[2] = dataclasses.replace(layers[2], kind="binary")
    with pytest.raises(NotImplementedError, match="every layer to be volatile"):
        prediction_sweep(dataclasses.replace(state, layers=tuple(layers)), x)
    with pytest.raises(NotImplementedError, match="predict_precision=True"):
        prediction_sweep(dataclasses.replace(state, predict_precision=False), x)
    with pytest.raises(NotImplementedError, match="feedforward_uncertainty=True"):
        prediction_sweep(dataclasses.replace(state, feedforward_uncertainty=False), x)


def test_layer_covariance_requirements():
    """``layer_covariance`` needs the predicted precisions that parents propagate."""
    with pytest.raises(ValueError, match="feedforward_uncertainty=True"):
        DeepNetwork(layer_covariance=True)
    with pytest.raises(ValueError, match="update_input_layer=False"):
        DeepNetwork(
            feedforward_uncertainty=True, layer_covariance=True, update_input_layer=True
        )
    with pytest.raises(ValueError, match="predict_precision=True"):
        DeepNetwork(
            feedforward_uncertainty=True, layer_covariance=True, predict_precision=False
        )
    for coupling_moments in ("taylor", "exact"):
        net = (
            DeepNetwork(
                coupling_fn=jax.nn.leaky_relu,
                feedforward_uncertainty=True,
                layer_covariance=True,
                coupling_moments=coupling_moments,
            )
            .add_layer(size=2)
            .add_layer(size=3)
            .add_layer(size=2)
        )
        x = jnp.array([[0.2, -0.5], [1.3, 0.8]])
        y = jnp.array([[0.6, 0.1], [-0.3, 0.4]])
        net.fit(x, y, optimiser=optax.sgd(1e-2))
        assert all(
            np.isfinite(np.asarray(layer.weights_mean)).all()
            for layer in net.state.layers[1:]
        )


@pytest.mark.parametrize("n_outputs", [2, 6])
@pytest.mark.parametrize("coupling_fn", ["relu", "tanh"])
@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
def test_layer_covariance_matches_the_matrix_equations(
    coupling_moments, coupling_fn, n_outputs
):
    r"""The sweeps give the matrix form of the updates for curved coupling functions.

    The reference forms the covariances and the evidence matrices as dense matrices, in
    double precision. With :math:`c`, :math:`A` and :math:`R` the value, the slope and
    the residual variance of each linearised coupling function, a layer is predicted
    with the mean :math:`W c` and the covariance :math:`\bar{P}^{-1} + W (A \hat{\Sigma}
    A + R) W^\top`, and the evidence about an activation crosses :math:`R`, then
    :math:`A`. There are four hidden units per layer, more than the outputs in one case
    and fewer in the other.
    """
    rng = np.random.default_rng(3)
    sizes = (n_outputs, 4, 4, 4, 3)
    coupling = resolve_coupling_fn(coupling_fn)
    own = [np.full(n_outputs, 0.5)] + [rng.uniform(0.1, 0.8, size=4) for _ in range(3)]
    x, y = rng.normal(size=3), 1.5 * rng.normal(size=n_outputs)
    with enable_x64(True):
        net = DeepNetwork(
            coupling_fn=coupling_fn,
            feedforward_uncertainty=True,
            layer_covariance=True,
            coupling_moments=coupling_moments,
        )
        for size in sizes[:-1]:
            net.add_layer(size=size, volatility_parent=False)
        net.add_layer(size=3, precision=2.0, volatility_parent=False)
        layers = list(net.state.layers)
        weights = [None]
        for k in range(1, 5):
            weights.append(rng.normal(size=(sizes[k - 1], sizes[k] + 1)))
            layers[k] = dataclasses.replace(
                layers[k], weights_mean=jnp.asarray(weights[k])
            )
        for k in range(4):
            layers[k] = dataclasses.replace(
                layers[k],
                state=dataclasses.replace(
                    layers[k].state, precision=jnp.asarray(1 / own[k])
                ),
            )
        state = dataclasses.replace(net.state, layers=tuple(layers))
        swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
        carried = carry_precisions(swept)
        input_error = np.asarray(input_prediction_error(swept))
        # NumPy arrays keep the double precision outside of this context.
        states, carried = (
            [
                jax.tree_util.tree_map(np.asarray, layer.state)
                for layer in network.layers
            ]
            for network in (swept, carried)
        )

        # Top down: mean and covariance of every layer.
        mean, covariance = x, np.eye(3) / 2.0
        means, covariances, slopes, residuals = {}, {}, {}, {}
        for k in range(4, 0, -1):
            value, slope, residual = (
                np.asarray(moment)
                for moment in coupling.linearise(
                    jnp.asarray(mean),
                    jnp.asarray(np.diag(covariance)),
                    coupling_moments,
                )
            )
            slopes[k], residuals[k] = np.diag(slope), np.diag(residual)
            w = weights[k][:, :-1]
            mean = w @ value + weights[k][:, -1]
            covariance = (
                np.diag(own[k - 1])
                + w @ (slopes[k] @ covariance @ slopes[k] + residuals[k]) @ w.T
            )
            means[k - 1], covariances[k - 1] = mean, covariance

    for k in range(4):
        np.testing.assert_allclose(states[k].expected_mean, means[k], rtol=1e-9)
        np.testing.assert_allclose(
            1 / states[k].expected_precision, np.diag(covariances[k]), rtol=1e-9
        )
        np.testing.assert_allclose(
            1 / states[k].conditional_expected_precision, own[k], rtol=1e-9
        )
    if coupling_moments == "exact":
        assert min(np.diag(residual).max() for residual in residuals.values()) > 1e-3

    # Bottom up: evidence and information about the prediction of the layer below.
    evidence = np.diag(1 / own[0])
    information = (y - means[0]) / own[0]
    for k in range(1, 5):
        w, identity = weights[k][:, :-1], np.eye(sizes[k])
        evidence, information = w.T @ evidence @ w, w.T @ information
        crossing = slopes[k] @ np.linalg.inv(identity + evidence @ residuals[k])
        evidence, information = crossing @ evidence @ slopes[k], crossing @ information
        if k == 4:
            break
        root = states[k].expected_covariance_root
        np.testing.assert_allclose(root @ root.T, covariances[k], rtol=1e-8, atol=1e-10)
        posterior = np.linalg.inv(np.linalg.inv(covariances[k]) + evidence)
        np.testing.assert_allclose(
            states[k].mean, means[k] + posterior @ information, rtol=1e-7
        )
        np.testing.assert_allclose(
            1 / states[k].precision, np.diag(posterior), rtol=1e-7
        )
        np.testing.assert_allclose(states[k].routed_error, information, rtol=1e-7)
        # The carried precision leaves out all that the value parents add.
        given_parents = np.linalg.inv(np.diag(1 / own[k]) + evidence)
        np.testing.assert_allclose(
            1 / carried[k].precision, np.diag(given_parents), rtol=1e-7
        )
        gain = np.linalg.inv(identity + evidence @ np.diag(own[k]))
        evidence, information = gain @ evidence, gain @ information
    np.testing.assert_allclose(input_error, information, rtol=1e-7)


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
def test_layer_covariance_stores_what_the_sweeps_read(coupling_moments):
    """Each layer holds the fields that a later step reads, and no other.

    The hidden layers hold the square root of their predicted covariance, the precision
    they carry and the message they received; the input layer holds its message alone,
    and the observed layer none of them. The structure is the same before and after the
    sweeps.
    """
    net = _deep_covariance_network(True, coupling_moments=coupling_moments)
    x, y = jnp.linspace(-1.0, 1.0, 4), jnp.array([0.3, -0.2, 0.8])
    swept = update_sweep(prediction_sweep(net.state, x), y)
    fields = (
        "expected_covariance_root",
        "conditional_precision",
        "routed_error",
        "residual_variance",
    )
    hidden = [(6, 6), (6,), (6,), None]
    stack = [(5, 6, 6), (5, 6), (5, 6), None]
    expected = ([None] * 4, hidden, stack, [None, None, (4,), None])
    for network in (net.state, swept):
        for layer, shapes in zip(network.layers, expected, strict=True):
            values = [getattr(layer.state, name) for name in fields]
            assert [None if v is None else v.shape for v in values] == shapes


@pytest.mark.parametrize("stacked", [False, True])
def test_layer_covariance_exact_moments_predict_like_the_training_sweep(stacked):
    """The forward pass gives the prediction that the next training step makes.

    With the exact moments, the predicted means depend on the predicted covariances: a
    network without the covariance predicts another mean from the same weights.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4)).astype(np.float32)
    y = np.tanh(x @ rng.normal(size=(4, 3))).astype(np.float32)
    net, diagonal = (
        _deep_covariance_network(stacked, layer_covariance=c, coupling_moments="exact")
        for c in (True, False)
    )
    predicted = np.asarray(net.predict(x[:1]))
    assert np.abs(predicted - np.asarray(diagonal.predict(x[:1]))).max() > 1e-4
    net.fit(x, y, optimiser=optax.sgd(1e-2), check_gradient_health=False)
    np.testing.assert_allclose(net.predictions[:1], predicted, rtol=1e-5)


def _deep_covariance_network(
    stacked, width=6, layer_covariance=True, coupling_moments="taylor"
):
    """Build a network of six identical hidden layers with a covariance per layer.

    With ``stacked``, the five hidden layers above the first form one ``LayerStack``.
    Returns the network with 4 inputs, 3 outputs and orthogonal weights.
    """
    net = DeepNetwork(
        coupling_fn=jax.nn.leaky_relu,
        feedforward_uncertainty=True,
        layer_covariance=layer_covariance,
        coupling_moments=coupling_moments,
    )
    net.add_layer(size=3, volatility_parent=False).add_layer(size=width)
    if stacked:
        net.add_layer_stack([width] * 5)
    else:
        for _ in range(5):
            net.add_layer(size=width)
    net.add_layer(size=4, precision=1e4, volatility_parent=False)
    return net.weight_initialisation("orthogonal", key=jax.random.key(0))


_LEARNING_KINDS = [
    ("standard", {"optimiser": optax.sgd(1e-2)}),
    ("precision_weighted", {"optimiser": optax.sgd(1e-2)}),
    ("synaptic_uncertainty", {"learning_kwargs": {"window": 100}}),
    (
        "synaptic_uncertainty",
        {"learning_kwargs": {"window": 100, "precision_gradient": True}},
    ),
    ("kronecker", {"learning_kwargs": {"gradient": "variational"}}),
    ("kronecker", {"learning_kwargs": {"gradient": "precision_weighted"}}),
    ("kronecker", {"learning_kwargs": {"gradient": "backprop"}}),
    ("kalman", {"learning_kwargs": {"beliefs": "predicted"}}),
    ("kalman", {"learning_kwargs": {"beliefs": "posterior"}}),
]


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
@pytest.mark.parametrize("learning_kind, learning", _LEARNING_KINDS)
def test_layer_covariance_stack_matches_the_unrolled_layers(
    learning_kind, learning, coupling_moments
):
    """A stack of hidden layers gives the beliefs and the weights of unrolled layers.

    The sweeps scan the five slices of the stack. After twenty online samples, every
    slice holds the state and the weights of the layer it stands for, under every
    learning kind.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 4)).astype(np.float32)
    y = np.tanh(x @ rng.normal(size=(4, 3))).astype(np.float32)
    unrolled, scanned = (
        _deep_covariance_network(stacked, coupling_moments=coupling_moments)
        for stacked in (False, True)
    )
    assert [type(element).__name__ for element in scanned.state.layers] == [
        "Layer",
        "Layer",
        "LayerStack",
        "Layer",
    ]
    for net in (unrolled, scanned):
        net.fit(x, y, learning_kind=learning_kind, **learning)
    stack = scanned.state.layers[2]
    fields = (
        "mean",
        "precision",
        "expected_precision",
        "expected_covariance_root",
        "conditional_precision",
        "routed_error",
        "mean_vol",
    )
    for k in range(5):
        layer = unrolled.state.layers[2 + k]
        np.testing.assert_allclose(
            stack.weights_mean[k], layer.weights_mean, rtol=1e-3, atol=1e-5
        )
        for name in fields:
            np.testing.assert_allclose(
                getattr(stack.state, name)[k],
                getattr(layer.state, name),
                rtol=1e-3,
                atol=1e-5,
                err_msg=f"slice {k}, {name}",
            )
    for k in (1, 3):
        np.testing.assert_allclose(
            scanned.state.layers[k].weights_mean,
            unrolled.state.layers[k if k == 1 else 7].weights_mean,
            rtol=1e-3,
            atol=1e-5,
        )


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
@pytest.mark.parametrize("learning_kind, learning", _LEARNING_KINDS)
def test_layer_covariance_with_one_unit_learns_the_same_weights(
    learning_kind, learning, coupling_moments
):
    """With one node per layer, every learning kind gives the diagonal weights.

    The error message a node received is then its prediction error times its posterior
    precision, which the diagonal updates learn from.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 1))
    y = np.tanh(1.5 * x) + 0.1 * rng.normal(size=(100, 1))
    weights = []
    for layer_covariance in (False, True):
        net = DeepNetwork(
            coupling_fn=jax.nn.leaky_relu,
            feedforward_uncertainty=True,
            layer_covariance=layer_covariance,
            coupling_moments=coupling_moments,
        )
        net.add_layer(size=1, precision=2.0, volatility_parent=False)
        for _ in range(2):
            net.add_layer(size=1)
        net.add_layer(size=1, precision=100.0, volatility_parent=False)
        net.fit(x, y, learning_kind=learning_kind, **learning)
        weights.append([layer.weights_mean for layer in net.state.layers[1:]])
    diagonal, covariance = weights
    for k in range(3):
        assert np.abs(np.asarray(diagonal[k]) - 1.0).max() > 1e-3
        np.testing.assert_allclose(covariance[k], diagonal[k], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize(
    "learning_kind, learning",
    [
        (kind, learning)
        for kind, learning in _LEARNING_KINDS[1:]
        if learning.get("learning_kwargs", {}).get("gradient") != "backprop"
        and "precision_gradient" not in learning.get("learning_kwargs", {})
    ],
)
def test_layer_covariance_batch_of_one_is_the_online_step(
    learning_kind, learning, stacked, coupling_moments
):
    """A batch update on one sample gives the weights of one online step.

    The precisions that the layers carry match too, and a batch of several samples
    leaves finite weights.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 4)).astype(np.float32)
    y = np.tanh(x @ rng.normal(size=(4, 3))).astype(np.float32)
    online, batched = (
        _deep_covariance_network(stacked, coupling_moments=coupling_moments)
        for _ in range(2)
    )
    initial = [np.asarray(layer.weights_mean) for layer in online.state.layers[1:]]
    learning = {"learning_kind": learning_kind, **learning}
    online.fit(x[:1], y[:1], check_gradient_health=False, **learning)
    batched.batch_update(x[:1], y[:1], **learning)
    layers = zip(online.state.layers[1:], batched.state.layers[1:], initial)
    for a, b, start in layers:
        assert np.abs(np.asarray(b.weights_mean) - start).max() > 1e-6
        np.testing.assert_allclose(b.weights_mean, a.weights_mean, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(b.state.precision, a.state.precision, rtol=1e-5)
    batched.batch_update(x, y, **learning)
    for layer in batched.state.layers[1:]:
        assert np.isfinite(np.asarray(layer.weights_mean)).all()


@pytest.mark.parametrize("gradient", ["variational", "precision_weighted", "backprop"])
def test_layer_covariance_kronecker_forms_the_messages_once(gradient):
    """The gradient and the factors of the Kronecker belief share one message pass.

    A pass takes two singular value decompositions per hidden layer, one for its
    posterior and one for the message it sends: one pass in the learning step, and one
    more in the update sweep that a batch step also runs.
    """
    net = _deep_covariance_network(False)
    net.install_kronecker_belief()
    x, y = jnp.ones((2, 4)), jnp.ones((2, 3))
    settings = resolve_kronecker_settings({"gradient": gradient})

    def decompositions(jaxpr):
        count = 0
        for equation in jaxpr.eqns:
            count += equation.primitive.name == "svd"
            for value in jax.tree_util.tree_leaves(
                equation.params, is_leaf=lambda v: hasattr(v, "eqns")
            ):
                inner = getattr(value, "jaxpr", value)
                if hasattr(inner, "eqns"):
                    count += decompositions(inner)
        return count

    n_hidden = len(net.state.layers) - 2
    swept = update_sweep(prediction_sweep(net.state, x[0]), y[0])
    learning, _, _ = eqx.filter_make_jaxpr(learn_sweep)(
        swept, None, None, gradient, settings
    )
    assert decompositions(learning.jaxpr) == 2 * n_hidden
    if gradient != "backprop":
        batch, _, _ = eqx.filter_make_jaxpr(batch_step)(
            net.state, None, x, y, None, gradient, belief_settings=settings
        )
        assert decompositions(batch.jaxpr) == 4 * n_hidden


@pytest.mark.parametrize("n_outputs", [2, 6])
def test_layer_covariance_weight_vectors_are_exact_on_linear_layers(n_outputs):
    """On linear layers, the weight beliefs read derivatives of the log density.

    The reference differentiates the log density of the outputs given the predictors,
    through their predicted mean and through their predicted covariance, with four hidden
    units per layer, above and below the number of outputs. At the predicted beliefs,
    ``synaptic_uncertainty`` and ``kalman`` read the gradient and the Fisher information
    of the predicted mean, and the precision gradient is the derivative through the
    predicted covariance. At the posterior beliefs, the expected derivative of the joint
    log density is the sum of both derivatives: ``kronecker`` descends it with the
    ``"variational"`` gradient, and ``kalman`` reads it with ``beliefs="posterior"``.
    """
    with enable_x64(True):
        state, weights, own, x, y = _linear_network(4, True, n_outputs=n_outputs)

        def moments(matrices):
            mean, covariance = jnp.asarray(x), jnp.zeros((x.size, x.size))
            for k in range(3, -1, -1):
                noise = 1.0 / own[k - 1] if k > 0 else np.ones(y.size)
                mean = matrices[k] @ mean
                covariance = (
                    jnp.diag(jnp.asarray(noise))
                    + matrices[k] @ covariance @ matrices[k].T
                )
            return mean, covariance

        def log_density(mean, covariance):
            error = y - mean
            return -0.5 * (
                error @ jnp.linalg.solve(covariance, error)
                + jnp.linalg.slogdet(covariance)[1]
            )

        matrices = tuple(jnp.asarray(w) for w in weights)
        mean, covariance = moments(matrices)
        through_mean = jax.grad(lambda m: log_density(moments(m)[0], covariance))(
            matrices
        )
        through_covariance = jax.grad(lambda m: log_density(mean, moments(m)[1]))(
            matrices
        )
        jacobian = jax.jacobian(lambda m: moments(m)[0])(matrices)

        def predict(matrices):
            layers = [
                dataclasses.replace(layer, weights_mean=matrix)
                for layer, matrix in zip(state.layers[1:], matrices, strict=True)
            ]
            network = dataclasses.replace(state, layers=(state.layers[0], *layers))
            return prediction_sweep(network, jnp.asarray(x))

        swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
        read = {
            "synaptic": synaptic_uncertainty_vectors(swept),
            "precision": synaptic_uncertainty_precision_gradients(swept, predict),
            "predicted": kalman_increment_vectors(swept),
            "posterior": kalman_increment_vectors(swept, beliefs="posterior"),
            "kronecker": kronecker_increment_vectors(swept),
            "variational": covariance_variational_vectors(swept),
        }
        # NumPy arrays keep the double precision outside of this context.
        read, through_mean, through_covariance, jacobian, precision = (
            jax.tree_util.tree_map(
                np.asarray,
                (
                    read,
                    through_mean,
                    through_covariance,
                    jacobian,
                    jnp.linalg.inv(covariance),
                ),
            )
        )
    for k in range(4):
        fisher = np.einsum("kij,kl,lij->ij", jacobian[k], precision, jacobian[k])
        e, s, h = read["synaptic"][k + 1]
        np.testing.assert_allclose(np.outer(e, h), through_mean[k], rtol=1e-8)
        np.testing.assert_allclose(np.outer(s, h**2), fisher, rtol=1e-8)
        # The predictors are known, so the topmost weights leave the covariance alone.
        np.testing.assert_allclose(
            -read["precision"][k + 1], through_covariance[k], rtol=1e-7, atol=1e-9
        )
        e, root, p, h = read["predicted"][k + 1]
        assert p is None
        np.testing.assert_allclose(np.outer(e, h), through_mean[k], rtol=1e-8)
        curvature = np.outer(np.diag(root.T @ root), h**2)
        np.testing.assert_allclose(curvature, fisher, rtol=1e-8)

        reference = through_mean[k] + through_covariance[k]
        u, g, root, projected = read["variational"][k + 1]
        np.testing.assert_allclose(
            np.outer(u, g) - root.T @ projected, reference, rtol=1e-7, atol=1e-9
        )
        u, root, p, g, covariance = read["posterior"][k + 1]
        assert p is None
        ascent = np.outer(u, g) - root.T @ root @ weights[k] @ covariance
        np.testing.assert_allclose(ascent, reference, rtol=1e-7, atol=1e-9)
        for ours, theirs in zip(
            read["kronecker"][k + 1], (root, None, g, covariance), strict=True
        ):
            np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("coupling_fn", ["relu", "tanh"])
@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
def test_layer_covariance_weight_belief_matches_the_matrix_equations(
    coupling_moments, coupling_fn
):
    r"""The variance of the weights enters the matrix form of the updates.

    The reference is formed with dense matrices, in double precision. The variance
    :math:`V_a = \sum_b \mathrm{E}[g(x_b)^2] / \pi_{W_{ab}}` of the incoming weights
    adds to the conditional variance of every unit. What a sample says about the
    weights counts it, and the precision that a layer carries leaves it out. With the
    exact moments, the activations of a hidden layer have the posterior of the linear
    function of its units and its residual, read jointly.
    """
    rng = np.random.default_rng(5)
    sizes = (3, 4, 4, 2)
    coupling = resolve_coupling_fn(coupling_fn)
    own = [np.full(3, 0.5)] + [rng.uniform(0.1, 0.8, size=4) for _ in range(2)]
    x, y = rng.normal(size=2), 1.5 * rng.normal(size=3)
    with enable_x64(True):
        net = DeepNetwork(
            coupling_fn=coupling_fn,
            feedforward_uncertainty=True,
            layer_covariance=True,
            coupling_moments=coupling_moments,
        )
        for size in sizes[:-1]:
            net.add_layer(size=size, volatility_parent=False)
        net.add_layer(size=2, precision=2.0, volatility_parent=False)
        net.install_weight_belief(prior_variance=0.2)
        layers = list(net.state.layers)
        weights, weights_variance = [None], [None]
        for k in range(1, 4):
            shape = (sizes[k - 1], sizes[k] + 1)
            weights.append(rng.normal(size=shape))
            delta = rng.uniform(0.0, 20.0, size=shape)
            weights_variance.append(1.0 / (5.0 + delta))
            layers[k] = dataclasses.replace(
                layers[k],
                weights_mean=jnp.asarray(weights[k]),
                weights_precision_delta=jnp.asarray(delta),
            )
        for k in range(3):
            layers[k] = dataclasses.replace(
                layers[k],
                state=dataclasses.replace(
                    layers[k].state, precision=jnp.asarray(1 / own[k])
                ),
            )
        state = dataclasses.replace(net.state, layers=tuple(layers))
        swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
        carried = carry_precisions(swept)
        read = {
            beliefs: jax.tree_util.tree_map(
                np.asarray, covariance_weight_vectors(swept, beliefs)
            )
            for beliefs in ("predicted", "posterior")
        }

        def linearise(mean, variance):
            moments = coupling.linearise(
                jnp.asarray(mean), jnp.asarray(variance), coupling_moments
            )
            return [np.asarray(moment) for moment in moments]

        # Top down: mean, conditional variance and covariance of every layer.
        mean, covariance = x, np.eye(2) / 2.0
        means, values, noises, covariances, slopes, residuals = ({} for _ in range(6))
        covariances[3] = covariance
        for k in range(3, 0, -1):
            value, slope, residual = linearise(mean, np.diag(covariance))
            values[k] = value
            slopes[k], residuals[k] = np.diag(slope), np.diag(residual)
            second_moment = np.append(
                value**2 + slope**2 * np.diag(covariance) + residual, 1.0
            )
            noises[k - 1] = own[k - 1] + weights_variance[k] @ second_moment
            w = weights[k][:, :-1]
            mean = w @ value + weights[k][:, -1]
            covariance = (
                np.diag(noises[k - 1])
                + w @ (slopes[k] @ covariance @ slopes[k] + residuals[k]) @ w.T
            )
            means[k - 1], covariances[k - 1] = mean, covariance
        states = [jax.tree_util.tree_map(np.asarray, l.state) for l in swept.layers]
        carried = [np.asarray(layer.state.precision) for layer in carried.layers]

        # Bottom up: the evidence about the prediction of every layer.
        evidence = np.diag(1 / noises[0])
        information = (y - means[0]) / noises[0]
        for k in range(1, 4):
            w, identity = weights[k][:, :-1], np.eye(sizes[k])
            relaxed, sent = evidence, information
            predicted = slopes[k] @ covariances[k] @ slopes[k] + residuals[k]
            spread = w @ predicted @ w.T
            # The evidence has the rank of the outputs at most, so it is not inverted.
            precision = relaxed @ np.linalg.inv(np.eye(len(w)) + spread @ relaxed)
            e, root, h = read["predicted"][k]
            np.testing.assert_allclose(root.T @ root, precision, rtol=1e-7, atol=1e-9)
            error = np.linalg.solve(np.eye(len(w)) + relaxed @ spread, sent)
            np.testing.assert_allclose(e, error, rtol=1e-7, atol=1e-12)
            np.testing.assert_allclose(h, np.append(values[k], 1.0), rtol=1e-9)
            evidence, information = w.T @ evidence @ w, w.T @ information
            crossing = slopes[k] @ np.linalg.inv(identity + evidence @ residuals[k])
            evidence = crossing @ evidence @ slopes[k]
            information = crossing @ information
            if k < 3:
                posterior = np.linalg.inv(np.linalg.inv(covariances[k]) + evidence)
                posterior_mean = means[k] + posterior @ information
                np.testing.assert_allclose(
                    states[k].mean, posterior_mean, rtol=1e-7, atol=1e-12
                )
                given_parents = np.linalg.inv(np.diag(1 / own[k]) + evidence)
                np.testing.assert_allclose(
                    1 / carried[k], np.diag(given_parents), rtol=1e-7
                )
            else:
                posterior, posterior_mean = np.zeros((2, 2)), x
            if coupling_moments == "exact" and k < 3:
                spread = np.linalg.inv(np.linalg.inv(predicted) + w.T @ relaxed @ w)
                activation = values[k] + spread @ w.T @ sent
            else:
                activation, slope, _ = linearise(posterior_mean, np.diag(posterior))
                spread = slope[:, None] * posterior * slope
            u, root, g, covariance = read["posterior"][k]
            np.testing.assert_allclose(root.T @ root, relaxed, rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(g, np.append(activation, 1.0), rtol=1e-7)
            np.testing.assert_allclose(
                covariance[:-1, :-1], spread, rtol=1e-7, atol=1e-10
            )
            assert not covariance[-1].any() and not covariance[:, -1].any()
            np.testing.assert_allclose(
                u, sent - relaxed @ w @ (activation - values[k]), rtol=1e-6, atol=1e-9
            )
            if k < 3:
                gain = np.linalg.inv(identity + evidence @ np.diag(noises[k]))
                evidence, information = gain @ evidence, gain @ information


# ----------------------------------------------------------------- variational learning


def _variational_gradients(swept):
    """Return the variational gradient of every weight matrix of a swept network.

    One entry per element, ``None`` for the observed layer, each from
    :func:`~pyhgf.updates.vectorised.learning.variational.vectorised_variational_gradient`
    with the precisions of
    :func:`~pyhgf.updates.vectorised.learning.variational.factorised_posterior_precisions`,
    as the learning sweep assembles them.
    """
    from pyhgf.updates.vectorised.elements import _volatile_coupling_moments
    from pyhgf.updates.vectorised.learning import (
        factorised_posterior_precisions,
        vectorised_variational_gradient,
    )

    layers = swept.layers
    precisions = factorised_posterior_precisions(swept)
    return (None,) + tuple(
        vectorised_variational_gradient(
            parent_state=parent.state,
            child_state=child.state,
            weights=parent.weights_mean,
            coupling_fn=parent.coupling_fn,
            parent_has_constant=parent.add_constant_input,
            child_is_input_layer=child.is_input_layer,
            mean_field_updates=swept.mean_field_updates,
            parent_precision=precision,
            coupling_moments=_volatile_coupling_moments(swept),
        )
        for parent, child, precision in zip(layers[1:], layers[:-1], precisions[1:])
    )


def test_variational_gradient_matches_the_exact_expectation():
    """On a linear chain, the variational gradient is the exact M-step gradient.

    For the edge from parent b to child a, the derivative of the expected
    log-likelihood is pi_a (E[x_a x_b] - w E[x_b^2]), with the moments taken under the
    exact Gaussian posterior (the observed y is known exactly).
    """
    # A linear chain of single units, input -> h3 -> h2 -> h1 -> y.
    weights = {1: 1.3, 2: -0.8, 3: 1.6, 4: 0.9}
    own = {1: 2.0, 2: 0.5, 3: 4.0}
    observation = 3.0
    net = DeepNetwork(
        coupling_fn=lambda v: v,
        tonic_volatility=True,
        feedforward_uncertainty=True,
    )
    layer = {
        "volatility_parent": False,
        "tonic_volatility": -40.0,
        "add_constant_input": False,
    }
    net.add_layer(size=1, precision=observation, **layer)
    for k in (1, 2, 3):
        net.add_layer(size=1, precision=own[k], **layer)
    net.add_layer(
        size=1,
        precision=1e12,
        expected_precision=1e12,
        conditional_expected_precision=1e12,
        **layer,
    )
    layers = list(net.state.layers)
    for k in (1, 2, 3, 4):
        layers[k] = dataclasses.replace(
            layers[k], weights_mean=jnp.array([[weights[k]]])
        )
    state = dataclasses.replace(net.state, layers=tuple(layers))

    x, y = 0.7, 2.5
    swept = update_sweep(prediction_sweep(state, jnp.array([x])), jnp.array([y]))
    grads = _variational_gradients(swept)

    # The exact Gaussian posterior of (h3, h2, h1) given x and y.
    a = np.array([
        [1, 0, 0, 0],
        [weights[3], 1, 0, 0],
        [weights[2] * weights[3], weights[2], 1, 0],
        [weights[1] * weights[2] * weights[3], weights[1] * weights[2], weights[1], 1],
    ])
    joint = a @ np.diag([1 / own[3], 1 / own[2], 1 / own[1], 1 / observation]) @ a.T
    m3 = weights[4] * x
    prior_mean = np.array([m3, weights[3] * m3, weights[2] * weights[3] * m3])
    prior_mean = np.append(prior_mean, weights[1] * prior_mean[2])
    gain = joint[:3, 3] / joint[3, 3]
    post_mean = prior_mean[:3] + gain * (y - prior_mean[3])
    post_cov = joint[:3, :3] - np.outer(gain, joint[:3, 3])

    mean = {3: post_mean[0], 2: post_mean[1], 1: post_mean[2]}
    cov = {(3, 3): post_cov[0, 0], (2, 2): post_cov[1, 1], (1, 1): post_cov[2, 2]}
    cov[(1, 2)] = post_cov[2, 1]
    cov[(2, 3)] = post_cov[1, 0]
    # matrix 1: y from h1
    expected = observation * (y * mean[1] - weights[1] * (mean[1] ** 2 + cov[(1, 1)]))
    np.testing.assert_allclose(-grads[1][0, 0], expected, rtol=1e-5)
    # matrix 2: h1 from h2; matrix 3: h2 from h3
    for k, (child, parent) in ((2, (1, 2)), (3, (2, 3))):
        moment = mean[child] * mean[parent] + cov[(child, parent)]
        second = mean[parent] ** 2 + cov[(parent, parent)]
        expected = own[child] * (moment - weights[k] * second)
        np.testing.assert_allclose(-grads[k][0, 0], expected, rtol=1e-5)


def test_weight_learning_reads_a_clamped_top_layer_as_known():
    """A top layer that the sweeps do not update carries no variance into learning.

    The sweeps clamp it to the predictors and never read its posterior precision, so
    the variational gradient and the input increment of the Kronecker-factored weight
    belief give it a variance of zero: a top layer that sets only its expected
    precision learns as one whose posterior precision is set as well.
    """
    from pyhgf.updates.vectorised.learning import (
        factorised_posterior_precisions,
        kronecker_increment_vectors,
    )

    def swept(top_precision):
        net = DeepNetwork(coupling_fn=jnp.tanh)
        net.add_layer(size=2, precision=4.0, expected_precision=4.0)
        net.add_layer(size=3, volatility_parent=False)
        net.add_layer(
            size=2,
            coupling_fn="identity",
            precision=top_precision,
            expected_precision=1e9,
        )
        net = net.weight_initialisation("xavier", key=jax.random.key(0))
        return update_sweep(
            prediction_sweep(net.state, jnp.array([0.4, -1.1])), jnp.array([0.3, 0.8])
        )

    default, known = swept(1.0), swept(1e12)
    assert np.all(np.isinf(factorised_posterior_precisions(default)[2]))
    for low, high in zip(
        _variational_gradients(default)[1:], _variational_gradients(known)[1:]
    ):
        np.testing.assert_allclose(low, high, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(kronecker_increment_vectors(default)[2][3], 0.0)


@pytest.mark.parametrize("feedforward_uncertainty", [False, True])
def test_weight_learning_reads_the_factorised_posterior_of_the_parents(
    feedforward_uncertainty,
):
    r"""The variances of the parents in weight learning are those of a factorised belief.

    With the top layer clamped to the predictors, the units of the hidden layer are
    independent before the observation, and a linear observed layer gives them the
    exact posterior precision
    :math:`\Lambda = \operatorname{diag}(\hat{\pi}_b) + W^\top
    \operatorname{diag}(\pi_a) W`. The belief that factorises over the hidden units
    has the precisions of its diagonal, which the variational gradient and the input
    increment of the Kronecker-factored weight belief read, whether or not the update
    sweep integrates the other parents of each child. With ``feedforward_uncertainty``
    the sweep stores lower precisions, the marginal ones. Summed over the observed
    units, the variance of their predictions is then further from its value under
    the exact posterior with a diagonal of the marginal variances than with the
    factorised belief.
    """
    from pyhgf.updates.vectorised.learning import (
        factorised_posterior_precisions,
        kronecker_increment_vectors,
    )

    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(0)
        n_hidden, n_observed = 5, 4
        w1 = rng.normal(size=(n_observed, n_hidden)) / np.sqrt(n_hidden)
        w2 = rng.normal(size=(n_hidden, 2))
        hidden_precision = rng.uniform(0.5, 2.0, size=n_hidden)
        observed_precision = rng.uniform(0.5, 3.0, size=n_observed)
        x, y = rng.normal(size=2), rng.normal(size=n_observed)

        net = DeepNetwork(
            coupling_fn=lambda v: v,
            tonic_volatility=True,
            feedforward_uncertainty=feedforward_uncertainty,
        )
        layer = {
            "volatility_parent": False,
            "tonic_volatility": -40.0,
            "add_constant_input": False,
        }
        net.add_layer(size=n_observed, precision=observed_precision, **layer)
        net.add_layer(size=n_hidden, precision=hidden_precision, **layer)
        net.add_layer(
            size=2,
            precision=1e12,
            expected_precision=1e12,
            conditional_expected_precision=1e12,
            **layer,
        )
        layers = list(net.state.layers)
        layers[1] = dataclasses.replace(layers[1], weights_mean=jnp.asarray(w1))
        layers[2] = dataclasses.replace(layers[2], weights_mean=jnp.asarray(w2))
        state = dataclasses.replace(net.state, layers=tuple(layers))
        swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))

        # The exact posterior of the hidden layer given the predictors and y.
        joint_precision = (
            np.diag(hidden_precision) + w1.T @ np.diag(observed_precision) @ w1
        )
        exact_covariance = np.linalg.inv(joint_precision)
        factorised = np.diag(joint_precision)

        precisions = factorised_posterior_precisions(swept)
        np.testing.assert_allclose(precisions[1], factorised, rtol=1e-6)
        # The top layer is clamped to the predictors, which are known.
        assert np.all(np.isinf(precisions[2]))

        stored = np.asarray(swept.layers[1].state.precision)
        if feedforward_uncertainty:
            # Each child is conditioned on one parent at a time: marginal precisions.
            assert np.all(stored < factorised * (1 - 1e-3))
            # Variance of the predictions of the observed units under the posterior.
            exact = np.einsum("ab,bc,ac->a", w1, exact_covariance, w1)
            factorised_error = np.abs(w1**2 @ (1 / factorised) - exact).sum()
            stored_error = np.abs(w1**2 @ (1 / stored) - exact).sum()
            assert factorised_error < 0.5 * stored_error
        else:
            np.testing.assert_allclose(stored, factorised, rtol=1e-6)

        # The input increment of the Kronecker-factored weight belief.
        _, _, activation, variance = kronecker_increment_vectors(swept)[1]
        mean = np.asarray(swept.layers[1].state.mean)
        np.testing.assert_allclose(activation, mean, rtol=1e-6)
        np.testing.assert_allclose(variance, 1 / factorised, rtol=1e-6)

        # The variational gradient of the weights predicting the observed layer.
        expected = observed_precision[:, None] * (
            np.outer(y - w1 @ mean, mean) - w1 / factorised[None, :]
        )
        np.testing.assert_allclose(
            -_variational_gradients(swept)[1], expected, rtol=1e-6, atol=1e-9
        )
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize("gradient", ["variational", "backprop"])
def test_variational_and_backprop_are_kronecker_gradients(gradient):
    """Neither is a learning kind of its own, and batches take the variational one."""
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu)
        .add_layer(size=2)
        .add_layer(size=3)
        .add_layer(size=2)
    )
    x = jnp.array([[0.2, -0.5], [1.3, 0.8]])
    y = jnp.array([[0.6, 0.1], [-0.3, 0.4]])
    with pytest.raises(ValueError, match="Unknown kind"):
        net.fit(x, y, optimiser=optax.sgd(1e-2), learning_kind=gradient)
    net.fit(x, y, learning_kind="kronecker", learning_kwargs={"gradient": gradient})
    assert all(
        np.isfinite(np.asarray(layer.weights_mean)).all()
        for layer in net.state.layers[1:]
    )
    if gradient == "backprop":
        with pytest.raises(NotImplementedError, match="online learning"):
            net.batch_update(
                x, y, learning_kind="kronecker", learning_kwargs={"gradient": gradient}
            )
    else:
        before = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
        net.batch_update(
            x, y, learning_kind="kronecker", learning_kwargs={"gradient": gradient}
        )
        after = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
        assert all(np.isfinite(a).all() for a in after)
        assert any(not np.allclose(a, b) for a, b in zip(after, before))


def _leaky(x):
    """Return the leaky rectified linear activation with slope 0.3 below zero."""
    return jax.nn.leaky_relu(x, negative_slope=0.3)


def test_backprop_gradient_is_the_forward_pass_gradient():
    """The ``"backprop"`` gradient differentiates the forward pass's squared error.

    It equals the gradient, written out here layer by layer, of half the squared error,
    weighted by the observation precision, of the network run forward from the clamped
    input, whatever the hidden layers' precisions. As those precisions grow, the
    variational gradient, which reads the inferred hidden beliefs, tends to it.
    """
    from pyhgf.updates.vectorised.learning import vectorised_backprop_gradient

    jax.config.update("jax_enable_x64", True)
    try:
        x, y = jnp.array([0.7, -1.3]), jnp.array([1.0, -0.5])
        pinned = {"volatility_parent": False}
        gaps = []
        for hidden_precision in (1.0, 1e2, 1e6):
            # Two leaky hidden layers with fixed precisions and biases.
            net = DeepNetwork(coupling_fn=_leaky, feedforward_uncertainty=True)
            net.add_layer(size=2, precision=1.0, expected_precision=1.0, **pinned)
            for _ in range(2):
                net.add_layer(
                    size=3,
                    precision=hidden_precision,
                    expected_precision=hidden_precision,
                    **pinned,
                )
            net.add_layer(
                size=2,
                coupling_fn=lambda v: v,
                precision=1e10,
                expected_precision=1e10,
                **pinned,
            )
            net = net.weight_initialisation("he", key=jax.random.key(4))
            swept = update_sweep(prediction_sweep(net.state, x), y)
            grads = vectorised_backprop_gradient(swept)
            layers = swept.layers
            precision = layers[0].state.conditional_expected_precision

            def loss(weights, layers=layers, precision=precision):
                value = x
                for i, coupling in ((3, lambda v: v), (2, _leaky)):
                    value = (
                        weights[i - 1][:, :-1] @ coupling(value) + weights[i - 1][:, -1]
                    )
                value = weights[0][:, :-1] @ _leaky(value) + weights[0][:, -1]
                return 0.5 * jnp.sum(precision * (y - value) ** 2)

            expected = jax.grad(loss)(tuple(layer.weights_mean for layer in layers[1:]))
            for got, want in zip(grads[1:], expected):
                np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
            variational = _variational_gradients(swept)
            gaps.append([
                float(jnp.linalg.norm(v - b) / jnp.linalg.norm(b))
                for v, b in zip(variational[1:], grads[1:])
            ])
        gaps = np.array(gaps)
        assert np.all(np.diff(gaps, axis=0) < 0)
        assert np.all(gaps[0] > 0.1)
        assert np.all(gaps[-1] < 1e-3)
    finally:
        jax.config.update("jax_enable_x64", False)


# ------------------------------------------------------- kronecker-factored weight belief


def _kronecker_step(width, **settings):
    """Take one Kronecker step on one sample of a random linear network.

    The network, 3 <- width <- width <- width <- 2 without biases, is drawn from a fixed
    seed with identity Kronecker factors, and its top layer, clamped to the predictors,
    has the precision 1e12. Returns the swept and the learned states, the weights, the
    conditional precisions of the hidden layers and the point ``(x, y)``.
    """
    from pyhgf.updates.vectorised.learning import resolve_kronecker_settings
    from pyhgf.utils.vectorised_belief_propagation import _learn_sweep

    rng = np.random.default_rng(0)
    sizes = (3, width, width, width, 2)
    weights = [
        rng.normal(size=(sizes[k - 1], sizes[k])) / np.sqrt(sizes[k])
        for k in range(1, 5)
    ]
    own = [rng.uniform(5.0, 50.0, size=width) for _ in range(3)]
    x, y = rng.normal(size=2), 2.0 * rng.normal(size=3)
    net = DeepNetwork(
        coupling_fn=lambda v: v,
        tonic_volatility=True,
        feedforward_uncertainty=True,
    )
    layer = {
        "volatility_parent": False,
        "tonic_volatility": -40.0,
        "add_constant_input": False,
    }
    net.add_layer(size=3, precision=1.0, **layer)
    for precision in own:
        net.add_layer(size=width, precision=precision, **layer)
    net.add_layer(
        size=2,
        precision=1e12,
        expected_precision=1e12,
        conditional_expected_precision=1e12,
        **layer,
    )
    layers = list(net.state.layers)
    for k in range(1, 5):
        layers[k] = dataclasses.replace(
            layers[k],
            weights_mean=jnp.asarray(weights[k - 1]),
            weights_output_factor=jnp.eye(sizes[k - 1]),
            weights_input_factor=jnp.eye(sizes[k]),
        )
    state = dataclasses.replace(net.state, layers=tuple(layers))

    swept = update_sweep(prediction_sweep(state, jnp.asarray(x)), jnp.asarray(y))
    learned, _ = _learn_sweep(
        swept,
        None,
        None,
        "variational",
        belief_settings=resolve_kronecker_settings(settings),
    )
    return swept, learned, weights, own, x, y


def test_kronecker_factors_are_the_fisher_and_the_posterior_moments():
    """With a memory of one step, the factors are exact on a linear chain of units.

    With one unit per hidden layer the diagonal updates are exact Gaussian inference.
    The output factor of the weights predicting hidden layer a is then the information
    the observations carry about that prediction, A_a^T C_a^{-1} A_a, with A_a the map
    from layer a to the observations and C_a the covariance of the observations given
    the layer above a. The input factor is the posterior second moment of the layer
    above. Both are computed here by conditioning the joint Gaussian. The diagonal
    output factor reads the evidence as the difference of two precisions, which loses
    digits in single precision, so the comparison runs in double.
    """
    jax.config.update("jax_enable_x64", True)
    try:
        width = 1
        _, learned, weights, own, x, y = _kronecker_step(width, memory=1.0)

        w1, w2, w3, w4 = weights
        maps = [np.eye(3), w1, w1 @ w2, w1 @ w2 @ w3]
        given_above = np.eye(3)
        for k in range(1, 4):
            given_above = given_above + maps[k] @ np.diag(1 / own[k - 1]) @ maps[k].T
            fisher = maps[k].T @ np.linalg.solve(given_above, maps[k])
            np.testing.assert_allclose(
                learned.layers[k + 1].weights_output_factor, fisher, rtol=1e-6
            )
        np.testing.assert_allclose(learned.layers[1].weights_output_factor, np.eye(3))

        # Prior mean and covariance of (h1, h2, h3, y) given x, h1 at the bottom, each
        # layer a linear function of the independent noises of the layers above.
        blocks = [
            np.diag(1 / own[2]),
            np.diag(1 / own[1]),
            np.diag(1 / own[0]),
            np.eye(3),
        ]
        a3 = [np.eye(width), 0, 0, 0]
        a2 = [w3, np.eye(width), 0, 0]
        a1 = [w2 @ w3, w2, np.eye(width), 0]
        ay = [w1 @ w2 @ w3, w1 @ w2, w1, np.eye(3)]
        rows = []
        for row in (a1, a2, a3, ay):
            rows.append(
                np.hstack([
                    block if not np.isscalar(block) else np.zeros((row[0].shape[0], n))
                    for block, n in zip(row, (width, width, width, 3))
                ])
            )
        a = np.vstack(rows)
        noise = np.zeros((3 * width + 3, 3 * width + 3))
        for i, block in enumerate(blocks):
            n = block.shape[0]
            start = i * width
            noise[start : start + n, start : start + n] = block
        cov = a @ noise @ a.T
        m3 = w4 @ x
        mean = np.concatenate([w2 @ w3 @ m3, w3 @ m3, m3, w1 @ w2 @ w3 @ m3])

        n = 3 * width
        gain = cov[:n, n:] @ np.linalg.inv(cov[n:, n:])
        post_mean = mean[:n] + gain @ (y - mean[n:])
        post_cov = cov[:n, :n] - gain @ cov[n:, :n]
        for k in (1, 2, 3):
            block = slice((k - 1) * width, k * width)
            moment = (
                np.outer(post_mean[block], post_mean[block]) + post_cov[block, block]
            )
            np.testing.assert_allclose(
                learned.layers[k].weights_input_factor, moment, rtol=1e-6, atol=1e-9
            )
        np.testing.assert_allclose(
            learned.layers[4].weights_input_factor, np.outer(x, x), atol=1e-9
        )
    finally:
        jax.config.update("jax_enable_x64", False)


def test_kronecker_step_is_the_preconditioned_gradient_in_its_trust_region():
    """The step is -c eta Omega~^{-1} grad Gamma~^{-1}, with c set by the trust region.

    With a trust region that does not bind, c = 1. With one that binds, the squared
    length of the step under the damped factors, summed over the weight matrices,
    equals the bound.
    """
    jax.config.update("jax_enable_x64", True)
    try:
        rate, damping = 0.05, 0.1

        def damped(factor):
            n = factor.shape[0]
            return factor + damping * np.trace(factor) / n * np.eye(n)

        swept, free, *_ = _kronecker_step(
            3, learning_rate=rate, damping=damping, trust_region=1e9
        )
        grads = _variational_gradients(swept)
        for k in range(1, 5):
            output = damped(np.asarray(free.layers[k].weights_output_factor))
            inputs = damped(np.asarray(free.layers[k].weights_input_factor))
            direction = np.linalg.solve(output, np.asarray(grads[k])) @ np.linalg.inv(
                inputs
            )
            np.testing.assert_allclose(
                free.layers[k].weights_mean,
                swept.layers[k].weights_mean - rate * direction,
                rtol=1e-8,
                atol=1e-12,
            )

        bound = 1e-6
        _, bounded, *_ = _kronecker_step(
            3, learning_rate=rate, damping=damping, trust_region=bound
        )
        length = 0.0
        for k in range(1, 5):
            step = np.asarray(
                bounded.layers[k].weights_mean - swept.layers[k].weights_mean
            )
            output = damped(np.asarray(bounded.layers[k].weights_output_factor))
            inputs = damped(np.asarray(bounded.layers[k].weights_input_factor))
            length += np.sum(step * (output @ step @ inputs))
        np.testing.assert_allclose(length, bound, rtol=1e-8)
    finally:
        jax.config.update("jax_enable_x64", False)


def test_kronecker_learning():
    """``fit`` trains with the Kronecker rule and keeps its factors across calls.

    ``batch_update`` defaults to the precision-weighted gradient and refuses the
    backprop gradient.
    """
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu, feedforward_uncertainty=True)
        .add_layer(size=2)
        .add_layer(size=3)
        .add_layer(size=2)
    )
    x = jnp.array([[0.2, -0.5], [1.3, 0.8]])
    y = jnp.array([[0.6, 0.1], [-0.3, 0.4]])
    net.fit(x, y, learning_kind="kronecker", learning_kwargs={"memory": 2.0})
    factors = [np.asarray(layer.weights_input_factor) for layer in net.state.layers[1:]]
    assert all(
        np.isfinite(np.asarray(layer.weights_mean)).all()
        for layer in net.state.layers[1:]
    )
    assert not np.allclose(factors[0], np.eye(factors[0].shape[0]))
    net.install_kronecker_belief()
    for layer, factor in zip(net.state.layers[1:], factors):
        np.testing.assert_array_equal(layer.weights_input_factor, factor)
    net.fit(
        x,
        y,
        learning_kind="kronecker",
        learning_kwargs={"gradient": "precision_weighted"},
        check_gradient_health=False,
    )
    assert all(
        np.isfinite(np.asarray(layer.weights_mean)).all()
        for layer in net.state.layers[1:]
    )
    before = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
    net.batch_update(x, y, learning_kind="kronecker")
    after = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
    assert all(np.isfinite(a).all() for a in after)
    assert any(not np.allclose(a, b) for a, b in zip(after, before))
    with pytest.raises(NotImplementedError, match="online learning"):
        net.batch_update(
            x,
            y,
            learning_kind="kronecker",
            learning_kwargs={"gradient": "backprop"},
        )


def test_kronecker_requirements():
    """Invalid settings and unsupported networks are rejected."""
    net = DeepNetwork().add_layer(size=2).add_layer(size=2)
    x, y = jnp.zeros((1, 2)), jnp.zeros((1, 2))
    with pytest.raises(ValueError, match="Unknown learning_kwargs"):
        net.fit(x, y, learning_kind="kronecker", learning_kwargs={"window": 10})
    with pytest.raises(ValueError, match="gradient must be one of"):
        net.fit(x, y, learning_kind="kronecker", learning_kwargs={"gradient": "x"})
    with pytest.raises(ValueError, match="memory must be at least 1"):
        net.fit(x, y, learning_kind="kronecker", learning_kwargs={"memory": 0.5})
    with pytest.raises(ValueError, match="infinite memory requires bias_correction"):
        net.fit(
            x,
            y,
            learning_kind="kronecker",
            learning_kwargs={"memory": float("inf")},
        )
    with pytest.raises(NotImplementedError, match="fully connected"):
        _one_to_one_network().install_kronecker_belief()


@pytest.mark.parametrize("gradient", ["precision_weighted", "variational"])
def test_kronecker_batch_of_one_is_the_online_step(gradient):
    """A batch of one sample advances weights and factors as the online step does."""
    settings = {"gradient": gradient, "memory": 4.0, "trust_region": 1e9}

    def build():
        net = (
            DeepNetwork(coupling_fn=jax.nn.leaky_relu, feedforward_uncertainty=True)
            .add_layer(size=2, volatility_parent=False)
            .add_layer(size=3, volatility_parent=False)
            .add_layer(size=2, volatility_parent=False)
        )
        return net.weight_initialisation("he", key=jax.random.key(3))

    online, batch = build(), build()
    x = jnp.array([[0.4, -1.2]])
    y = jnp.array([[0.7, -0.3]])
    online.fit(
        x,
        y,
        learning_kind="kronecker",
        learning_kwargs=settings,
        check_gradient_health=False,
    )
    batch.batch_update(x, y, learning_kind="kronecker", learning_kwargs=settings)
    for a, b in zip(online.state.layers[1:], batch.state.layers[1:]):
        np.testing.assert_allclose(a.weights_mean, b.weights_mean, rtol=1e-5)
        np.testing.assert_allclose(
            a.weights_output_factor, b.weights_output_factor, rtol=1e-5
        )
        np.testing.assert_allclose(
            a.weights_input_factor, b.weights_input_factor, rtol=1e-5, atol=1e-7
        )


def test_kronecker_batch_factors_average_the_active_samples():
    """The batch increments are the means over the samples that carry an error.

    A sample whose observation equals the network's prediction moves no weight, so it
    is left out of both factors. With a memory of one step the factors are the
    increments themselves: at the categorical observed layer the mean of
    diag(p) - p p^T over the active samples, and at the clamped input layer the mean of
    h h^T, with no posterior variance.
    """
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu)
        .add_layer(size=3, kind="categorical", volatility_parent=False)
        .add_layer(size=2, volatility_parent=False)
    )
    net = net.weight_initialisation("he", key=jax.random.key(5))
    x = jnp.array([[0.3, -0.8], [1.1, 0.2], [-0.5, 0.9], [0.0, 1.4]])
    predicted = np.asarray(net.predict(x))
    y = np.eye(3)[[0, 2, 1, 0]]
    y[1] = predicted[1]  # an inactive sample: no error
    active = np.array([0, 2, 3])
    net.batch_update(
        x,
        jnp.asarray(y),
        learning_kind="kronecker",
        learning_kwargs={"gradient": "precision_weighted", "memory": 1.0},
    )
    p = predicted[active]
    fisher = np.mean([np.diag(q) - np.outer(q, q) for q in p], axis=0)
    np.testing.assert_allclose(
        net.state.layers[1].weights_output_factor, fisher, rtol=1e-5, atol=1e-7
    )
    activation = np.asarray(jax.nn.leaky_relu(x))[active]
    h = np.concatenate([activation, np.ones((3, 1))], axis=1)
    np.testing.assert_allclose(
        net.state.layers[1].weights_input_factor, h.T @ h / 3, rtol=1e-5, atol=1e-7
    )


def test_kronecker_batch_variational_gradient_averages_the_samples():
    """The batch step descends the mean of the variational gradients of its samples.

    The mean runs over every sample of the batch, with a sample whose observation
    equals the prediction of the network counting for zero: its gradient would
    otherwise shrink the weights by the variances of its hidden units, with no
    prediction error. The factors take the mean over the active samples.
    """
    from pyhgf.updates.vectorised.learning import (
        kronecker_increment_vectors,
        resolve_kronecker_settings,
        vectorised_kronecker_update,
    )

    kwargs = {"gradient": "variational", "memory": 4.0}
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu, feedforward_uncertainty=True)
        .add_layer(size=2, volatility_parent=False)
        .add_layer(size=3, volatility_parent=False)
        .add_layer(size=2, volatility_parent=False)
    )
    net = net.weight_initialisation("he", key=jax.random.key(3))
    net.install_kronecker_belief()
    x = jnp.array([[0.4, -1.2], [1.1, 0.2], [-0.5, 0.9]])
    y = np.array([[0.7, -0.3], [0.0, 0.0], [-0.2, 0.6]])
    y[1] = np.asarray(net.predict(x))[1]  # an inactive sample: no error
    y = jnp.asarray(y)
    active = [0, 2]

    template = net.state
    swept = [update_sweep(prediction_sweep(template, x[i]), y[i]) for i in active]
    gradients = [_variational_gradients(sample) for sample in swept]
    mean_gradients = (None,) + tuple(
        sum(sample[i] for sample in gradients) / x.shape[0]
        for i in range(1, len(template.layers))
    )
    vectors = jax.tree_util.tree_map(
        lambda *arrays: jnp.stack(arrays),
        *[kronecker_increment_vectors(sample) for sample in swept],
    )
    expected = vectorised_kronecker_update(
        template,
        mean_gradients,
        resolve_kronecker_settings(kwargs, batch=True),
        vectors,
        jnp.full(len(active), 1.0 / len(active)),
    )

    net.batch_update(x, y, learning_kind="kronecker", learning_kwargs=kwargs)
    for a, b, before in zip(
        net.state.layers[1:], expected.layers[1:], template.layers[1:]
    ):
        np.testing.assert_allclose(a.weights_mean, b.weights_mean, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(
            a.weights_input_factor, b.weights_input_factor, rtol=1e-5, atol=1e-7
        )
        assert not np.allclose(a.weights_mean, before.weights_mean)


def test_kronecker_update_reads_full_increments_from_their_square_roots():
    """Full increments that are diagonal move the factors and weights as vectors do.

    With ``layer_covariance``, the output increment comes as a square root with one row
    per observed unit, and the input increment holds a covariance matrix.
    """
    from pyhgf.updates.vectorised.learning import (
        resolve_kronecker_settings,
        vectorised_kronecker_update,
    )

    net = DeepNetwork().add_layer(size=4).add_layer(size=4)
    net.add_layer_stack([4] * 5).add_layer(size=4)
    assert any(isinstance(element, LayerStack) for element in net.state.layers)
    net.install_kronecker_belief()
    rng = np.random.default_rng(0)
    vectors, full, gradients = [None], [None], [None]
    for element in net.state.layers[1:]:
        gradients.append(jnp.asarray(rng.normal(size=element.weights_mean.shape)))
        lead = (3,) + element.weights_mean.shape[:-2]
        d, h, v = (
            jnp.asarray(rng.uniform(0.1, 1.0, size=(*lead, n))) for n in (4, 5, 5)
        )
        vectors.append((d, None, h, v))
        full.append((
            jnp.sqrt(d)[..., None] * jnp.eye(4),
            None,
            h,
            v[..., None] * jnp.eye(5),
        ))
    settings = resolve_kronecker_settings({"memory": 4.0}, batch=True)
    ours, theirs = (
        vectorised_kronecker_update(
            net.state, tuple(gradients), settings, tuple(terms), jnp.full(3, 1 / 3)
        )
        for terms in (full, vectors)
    )
    for a, b, before in zip(ours.layers[1:], theirs.layers[1:], net.state.layers[1:]):
        assert np.abs(np.asarray(b.weights_mean - before.weights_mean)).max() > 1e-3
        for name in ("weights_mean", "weights_output_factor", "weights_input_factor"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-4)


@pytest.mark.parametrize("coupling_moments", ["taylor", "exact"])
def test_kronecker_learning_reads_the_coupling_moments_of_the_sweeps(coupling_moments):
    r"""The increments and the variational gradient linearise as the sweeps do.

    The Kronecker-factored weight belief and the variational gradient read the same
    means and variances of the activations. With the first-order expansion, these are
    :math:`g(\mu_b)` and :math:`g'(\mu_b)^2 / \pi_b`. With the exact coupling moments,
    they are the posterior of the linear function of the parent and its residual, whose
    predicted variance is :math:`C_b = A_b^2 / \hat{\pi}_b + R_b`: the reference
    conditions each output on one activation at a time for the mean, and on both for
    the variance.
    """
    from pyhgf.coupling import Coupling
    from pyhgf.updates.vectorised.learning import (
        factorised_posterior_precisions,
        kronecker_increment_vectors,
        variational_gradient_vectors,
    )

    jax.config.update("jax_enable_x64", True)
    try:
        net = (
            DeepNetwork(
                coupling_fn=jax.nn.leaky_relu,
                feedforward_uncertainty=True,
                coupling_moments=coupling_moments,
            )
            .add_layer(size=2, volatility_parent=False)
            .add_layer(size=3, volatility_parent=False)
            .add_layer(size=2, volatility_parent=False)
        )
        net = net.weight_initialisation("he", key=jax.random.key(3))
        x, y = jnp.array([0.04, -0.12]), jnp.array([0.7, -0.3])
        swept = update_sweep(prediction_sweep(net.state, x), y)
        observed, hidden = swept.layers[0], swept.layers[1]

        precision = factorised_posterior_precisions(swept)[1]
        coupling = Coupling.from_callable(jax.nn.leaky_relu)
        taylor = np.asarray(coupling(hidden.state.mean))
        if coupling_moments == "exact":
            expected, slope, residual = (
                np.asarray(moment)
                for moment in coupling.linearise(
                    hidden.state.expected_mean,
                    1.0 / hidden.state.expected_precision,
                    "exact",
                )
            )
            assert np.all(residual > 0)
            matrix = np.asarray(hidden.weights_mean)[:, :-1]
            predicted = slope**2 / np.asarray(hidden.state.expected_precision)
            predicted = predicted + residual
            error = np.asarray(y - observed.state.expected_mean)
            noise = 1.0 / np.asarray(observed.state.precision)
            value, variance = np.zeros(3), np.zeros(3)
            for b in range(3):
                others = np.delete(matrix**2 * predicted, b, axis=1).sum(axis=1)
                column = matrix[:, b]
                given_one = 1 / predicted[b] + np.sum(column**2 / (noise + others))
                shift = np.sum(column * error / (noise + others)) / given_one
                value[b] = expected[b] + shift
                variance[b] = 1.0 / (1 / predicted[b] + np.sum(column**2 / noise))
            assert not np.allclose(value, taylor, rtol=1e-3)
        else:
            value = taylor
            variance = np.asarray(coupling.df(hidden.state.mean)) ** 2 / precision

        _, _, activation, spread = kronecker_increment_vectors(swept)[1]
        np.testing.assert_allclose(activation, np.append(value, 1.0), rtol=1e-10)
        np.testing.assert_allclose(spread, np.append(variance, 0.0), rtol=1e-10)

        weights = hidden.weights_mean
        noise, coupled, shrink, coupled_variance = variational_gradient_vectors(
            parent_state=hidden.state,
            child_state=observed.state,
            weights=weights,
            coupling_fn=hidden.coupling_fn,
            parent_has_constant=hidden.add_constant_input,
            child_is_input_layer=True,
            parent_precision=precision,
            coupling_moments=coupling_moments,
        )
        np.testing.assert_allclose(coupled, activation, rtol=1e-10)
        np.testing.assert_allclose(coupled_variance, spread, rtol=1e-10)
        # Given the activations, the observed layer has the precision of its noise.
        conditional = np.asarray(observed.state.precision)
        np.testing.assert_allclose(shrink, conditional, rtol=1e-10)
        np.testing.assert_allclose(
            noise,
            conditional * (np.asarray(y) - np.asarray(weights) @ np.append(value, 1.0)),
            rtol=1e-8,
        )
        np.testing.assert_allclose(
            _variational_gradients(swept)[1],
            -(
                np.outer(noise, coupled)
                - np.asarray(weights) * np.outer(shrink, coupled_variance)
            ),
            rtol=1e-10,
        )
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize("coupling_fn", ["relu", "leaky_relu", "tanh"])
@pytest.mark.parametrize("width, layer_covariance", [(4, True), (1, True), (1, False)])
def test_exact_variational_gradient_has_no_bias_at_the_generating_weights(
    width, layer_covariance, coupling_fn
):
    r"""The gradient is zero on average over the observations that the network predicts.

    With one hidden layer and exact coupling moments, the predicted mean and covariance
    of the observations are those of the generative model. The gradient is quadratic in
    the observations, so its mean depends on these two moments only, and the average
    over the points :math:`\hat{\mu} \pm \sqrt{n} L_i`, with :math:`L L^\top` the
    predicted covariance, is exact.
    """
    n, rng = 5, np.random.default_rng(7)
    with enable_x64(True):
        net = DeepNetwork(
            coupling_fn=coupling_fn,
            feedforward_uncertainty=True,
            layer_covariance=layer_covariance,
            coupling_moments="exact",
        )
        net.add_layer(size=n, precision=10.0, volatility_parent=False)
        variances = rng.uniform(0.3, 1.5, size=width)
        net.add_layer(size=width, precision=1.0 / variances, volatility_parent=False)
        net.add_layer(
            size=2, precision=1e14, coupling_fn="identity", volatility_parent=False
        )
        bottom, hidden, top = net.state.layers
        weights = jnp.asarray(rng.normal(size=(n, width + 1)))
        hidden = dataclasses.replace(hidden, weights_mean=weights)
        weights = jnp.asarray(rng.normal(size=(width, 3)))
        top = dataclasses.replace(top, weights_mean=weights)
        state = dataclasses.replace(net.state, layers=(bottom, hidden, top))
        x = jnp.array([0.3, -0.8])
        predicted = prediction_sweep(state, x)
        hidden = predicted.layers[1]
        _, variance, _ = hidden.coupling_fn.moments(
            hidden.state.expected_mean, 1.0 / hidden.state.expected_precision
        )
        matrix = hidden.weights_mean[:, :-1]
        covariance = (matrix * variance) @ matrix.T + 0.1 * jnp.eye(n)
        steps = np.sqrt(n) * np.linalg.cholesky(np.asarray(covariance)).T
        gradients = []
        for step in np.concatenate([steps, -steps]):
            y = predicted.layers[0].state.expected_mean + step
            swept = update_sweep(predicted, y)
            if layer_covariance:
                u, g, root, projected = covariance_variational_vectors(swept)[1]
                gradients.append(jnp.outer(u, g) - root.T @ projected)
            else:
                gradients.append(_variational_gradients(swept)[1])
        gradients = np.asarray(gradients)
    assert np.abs(gradients).max() > 0.1
    np.testing.assert_allclose(gradients.mean(axis=0), 0.0, atol=1e-8)


def test_exact_variational_gradient_is_that_of_the_linearised_log_density():
    r"""At any depth, the gradient differentiates the log density of the sweeps.

    The reference is the log density of the observations given the predictors when every
    coupling function is replaced by the linear function and the residual that the
    prediction sweep read. These are held fixed, and the density is differentiated for
    every weight matrix through its mean and its covariance.
    """
    sizes, rng = (3, 4, 5, 4, 2), np.random.default_rng(7)
    with enable_x64(True):
        net = DeepNetwork(
            coupling_fn="tanh",
            feedforward_uncertainty=True,
            layer_covariance=True,
            coupling_moments="exact",
        )
        for size in sizes[:-1]:
            precision = 1.0 / rng.uniform(0.3, 1.5, size=size)
            net.add_layer(size=size, precision=precision, volatility_parent=False)
        net.add_layer(
            size=2, precision=1e14, coupling_fn="identity", volatility_parent=False
        )
        layers = list(net.state.layers)
        for k in range(1, len(sizes)):
            weights = jnp.asarray(rng.normal(size=(sizes[k - 1], sizes[k] + 1)))
            layers[k] = dataclasses.replace(layers[k], weights_mean=weights)
        state = dataclasses.replace(net.state, layers=tuple(layers))
        x, y = jnp.array([0.3, -0.8]), jnp.array([0.9, -0.4, 1.3])
        swept = update_sweep(prediction_sweep(state, x), y)
        linear = [
            layer.coupling_fn.linearise(
                layer.state.expected_mean, 1.0 / layer.state.expected_precision, "exact"
            )
            for layer in swept.layers[1:]
        ]
        centres = [layer.state.expected_mean for layer in swept.layers[1:]]
        noises = [1.0 / layer.state.precision for layer in state.layers]

        def log_density(matrices):
            mean, covariance = x, jnp.zeros((2, 2))
            for k in range(len(sizes) - 2, -1, -1):
                value, slope, residual = linear[k]
                matrix = matrices[k][:, :-1]
                activation = value + slope * (mean - centres[k])
                spread = slope[:, None] * covariance * slope
                if k < len(sizes) - 2:
                    spread = spread + jnp.diag(residual)
                mean = matrix @ activation + matrices[k][:, -1]
                covariance = matrix @ spread @ matrix.T + jnp.diag(noises[k])
            error = y - mean
            return -0.5 * (
                error @ jnp.linalg.solve(covariance, error)
                + jnp.linalg.slogdet(covariance)[1]
            )

        reference = jax.grad(log_density)([l.weights_mean for l in state.layers[1:]])
        vectors = covariance_variational_vectors(swept)[1:]
        for (u, g, root, projected), expected in zip(vectors, reference, strict=True):
            np.testing.assert_allclose(
                np.asarray(jnp.outer(u, g) - root.T @ projected),
                np.asarray(expected),
                rtol=1e-6,
                atol=1e-7,
            )


@pytest.mark.parametrize("kind", ["binary", "categorical"])
def test_exact_activations_below_a_binary_or_categorical_layer(kind):
    r"""The posterior activations take the precisions that the update sweep takes.

    The predicted precision of a binary or categorical child holds neither the variance
    of its parents nor the residuals of their coupling functions, and the sweep treats
    the other parents as known.
    """
    with enable_x64(True):
        net = DeepNetwork(
            coupling_fn="leaky_relu",
            feedforward_uncertainty=True,
            coupling_moments="exact",
        )
        net.add_layer(size=3, kind=kind)
        net.add_layer(size=4, volatility_parent=False)
        net.add_layer(size=2, volatility_parent=False)
        net = net.weight_initialisation("he", key=jax.random.key(2))
        x, y = jnp.array([0.4, -0.7]), jnp.array([0.0, 1.0, 0.0])
        swept = update_sweep(prediction_sweep(net.state, x), y)
        child, parent = swept.layers[0].state, swept.layers[1]
        _, _, activation, variance = kronecker_increment_vectors(swept)[1]
        value, slope, residual = parent.coupling_fn.linearise(
            parent.state.expected_mean, 1.0 / parent.state.expected_precision, "exact"
        )
        predicted = slope**2 / parent.state.expected_precision + residual
        matrix = parent.weights_mean[:, :-1]
        precision = 1.0 / predicted + child.expected_precision @ matrix**2
        message = matrix.T @ (child.expected_precision * child.value_prediction_error)
        np.testing.assert_allclose(variance[:-1], 1.0 / precision, rtol=1e-9)
        np.testing.assert_allclose(
            activation[:-1], value + message / precision, rtol=1e-9
        )


@pytest.mark.parametrize("weight_belief", [False, True])
def test_exact_moments_count_the_coupling_residuals_once(weight_belief):
    r"""The precision that the weights are learned with leaves the residuals out.

    With the exact moments, the prediction adds the variance :math:`\sum_b W_{ab}^2 R_b`
    of the residuals of the coupling functions to the conditional variance of every
    unit. The Kronecker-factored and the Kalman weight beliefs count :math:`R_b` in the
    variance of the activations, so their output increments and the errors of the
    gradients are formed from the own variance of the unit alone, plus that of uncertain
    weights. A ``LayerStack`` reads the same terms.
    """
    size, depth = 4, 5
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=size), rng.normal(size=size)
    terms = {}
    with enable_x64(True):
        for stacked in (False, True):
            net = DeepNetwork(
                coupling_fn="relu",
                feedforward_uncertainty=True,
                coupling_moments="exact",
            )
            net.add_layer(size=size, precision=2.0, volatility_parent=False)
            if stacked:
                net.add_layer_stack([size] * depth, volatility_parent=False)
            else:
                for _ in range(depth):
                    net.add_layer(size=size, volatility_parent=False)
            net.add_layer(size=size, precision=5.0, volatility_parent=False)
            net = net.weight_initialisation("he", key=jax.random.key(1))
            if weight_belief:
                net.install_weight_belief(prior_variance=0.1)
            assert isinstance(net.state.layers[1], LayerStack) == stacked
            swept = update_sweep(
                prediction_sweep(net.state, jnp.asarray(x)), jnp.asarray(y)
            )
            terms[stacked] = jax.tree_util.tree_map(
                np.asarray,
                (
                    kronecker_increment_vectors(swept),
                    kalman_increment_vectors(swept, beliefs="posterior"),
                    vectorised_backprop_gradient(swept),
                ),
            )
            if not stacked:
                before, after = net.state.layers, swept.layers

        relu = resolve_coupling_fn("relu")
        for k in range(1, depth + 2):
            child, parent = after[k - 1].state, after[k].state
            weights = np.asarray(after[k].weights_mean)
            value, slope, residual = relu.linearise(
                parent.expected_mean, 1.0 / parent.expected_precision, "exact"
            )
            variance = 1.0 / np.asarray(before[k - 1].state.precision)
            if weight_belief:
                second_moment = (
                    value**2 + slope**2 / parent.expected_precision + residual
                )
                variance = variance + 0.1 * (np.sum(second_moment) + 1.0)
            residuals = weights[:, :-1] ** 2 @ np.asarray(residual)
            assert np.all(residuals > 0.0)
            np.testing.assert_allclose(
                1.0 / child.conditional_expected_precision,
                variance + residuals,
                rtol=1e-6,
            )
            expected = 1.0 / variance
            if k > 1:
                evidence = np.asarray(child.precision - child.expected_precision)
                expected = expected * evidence / (expected + evidence)
            kronecker, kalman, backprop = (term[k] for term in terms[False])
            np.testing.assert_allclose(kronecker[0], expected, rtol=1e-6)
            np.testing.assert_allclose(kalman[1], expected, rtol=1e-6)
            if k == 1:
                noise = y - weights @ kalman[3]
                np.testing.assert_allclose(kalman[0], expected * noise, rtol=1e-6)
                forward = x
                for layer in after[:1:-1]:
                    matrix = np.asarray(layer.weights_mean)
                    forward = matrix @ np.append(np.maximum(forward, 0.0), 1.0)
                activation = np.append(np.maximum(forward, 0.0), 1.0)
                error = expected * (y - weights @ activation)
                np.testing.assert_allclose(
                    backprop, -np.outer(error, activation), rtol=1e-6, atol=1e-12
                )

    # The stack has one entry per slice, the top layer its own.
    for unrolled, stacked in zip(terms[False], terms[True], strict=True):
        for k in range(1, depth + 2):
            entry = stacked[2]
            if k <= depth:
                entry = jax.tree_util.tree_map(lambda a, k=k: a[k - 1], stacked[1])
            jax.tree_util.tree_map(
                lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-10),
                entry,
                unrolled[k],
            )


def test_kronecker_variational_gradient_warns_under_mean_field_updates():
    """The variational gradient of the Kronecker belief warns under mean-field updates.

    The mean-field posterior has no covariance between layers, so the gradient shrinks
    each weight by the conditional expected precision of its child. The warning is
    raised by online and batch learning, and neither under the relaxed updates nor for
    another gradient.
    """
    import warnings

    x = jnp.array([[0.2, -0.5], [1.3, 0.8]])
    y = jnp.array([[0.6, 0.1], [-0.3, 0.4]])

    def build(mean_field_updates):
        return (
            DeepNetwork(
                coupling_fn=jax.nn.leaky_relu, mean_field_updates=mean_field_updates
            )
            .add_layer(size=2)
            .add_layer(size=3)
            .add_layer(size=2)
        )

    variational = {"gradient": "variational"}
    with pytest.warns(UserWarning, match="under mean_field_updates"):
        build(True).fit(x, y, learning_kind="kronecker", check_gradient_health=False)
    with pytest.warns(UserWarning, match="under mean_field_updates"):
        build(True).batch_update(
            x, y, learning_kind="kronecker", learning_kwargs=variational
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*under mean_field_updates.*")
        build(False).fit(x, y, learning_kind="kronecker", check_gradient_health=False)
        build(True).fit(
            x,
            y,
            learning_kind="kronecker",
            learning_kwargs={"gradient": "precision_weighted"},
            check_gradient_health=False,
        )
        build(True).batch_update(x, y, learning_kind="kronecker")


def test_kronecker_bias_correction_averages_the_increments():
    """Bias-corrected factors are the means of the increments mixed in so far.

    With an infinite memory, the input factor divided by its mass is the plain mean
    over the batches of each batch's mean of h h^T, from the first batch on; a batch
    with no active sample leaves the factors and the mass unchanged. A finite memory
    gives the mean weighted by (1 - 1/N) per later batch.
    """
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu)
        .add_layer(size=2, volatility_parent=False)
        .add_layer(size=2, volatility_parent=False)
    )
    net = net.weight_initialisation("he", key=jax.random.key(2))
    settings = {
        "gradient": "precision_weighted",
        "memory": float("inf"),
        "bias_correction": True,
        "learning_rate": 1e-12,
    }
    batches = [
        jnp.array([[0.3, -0.8], [1.1, 0.2]]),
        jnp.array([[-0.5, 0.9], [0.0, 1.4], [0.7, 0.7]]),
    ]
    targets = [jnp.ones((2, 2)), -jnp.ones((3, 2))]
    for x, y in zip(batches, targets):
        net.batch_update(x, y, learning_kind="kronecker", learning_kwargs=settings)
    layer = net.state.layers[1]
    means = []
    for x in batches:
        h = np.concatenate([np.asarray(jax.nn.leaky_relu(x)), np.ones((len(x), 1))], 1)
        means.append(h.T @ h / len(x))
    np.testing.assert_allclose(
        layer.weights_input_factor / layer.weights_factor_mass,
        np.mean(means, axis=0),
        rtol=1e-4,
        atol=1e-6,
    )
    before = (layer.weights_input_factor, layer.weights_factor_mass)
    silent = jnp.asarray(net.predict(batches[0]))
    net.batch_update(
        batches[0], silent, learning_kind="kronecker", learning_kwargs=settings
    )
    np.testing.assert_array_equal(net.state.layers[1].weights_input_factor, before[0])
    np.testing.assert_array_equal(net.state.layers[1].weights_factor_mass, before[1])

    memory = 3.0
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu)
        .add_layer(size=2, volatility_parent=False)
        .add_layer(size=2, volatility_parent=False)
    )
    net = net.weight_initialisation("he", key=jax.random.key(2))
    for x, y in zip(batches, targets):
        net.batch_update(
            x,
            y,
            learning_kind="kronecker",
            learning_kwargs={**settings, "memory": memory},
        )
    layer = net.state.layers[1]
    weights = np.array([1.0 - 1.0 / memory, 1.0])
    np.testing.assert_allclose(
        layer.weights_input_factor / layer.weights_factor_mass,
        np.tensordot(weights, means, 1) / weights.sum(),
        rtol=1e-4,
        atol=1e-6,
    )


def test_kronecker_anchor_slow_mean_is_least_squares():
    r"""The slow mean of one linear layer is the least-squares fit of every batch.

    With a continuous observed layer, the bracket of the slow-mean update does not
    depend on the weights the gradient was read at, so after any number of batches the
    slow mean is :math:`(\sum_t B_t)(\sum_t Q_t)^{-1}`, with :math:`Q_t` the batch mean
    of :math:`h h^\top` and :math:`B_t` that of :math:`y h^\top`, whichever step size
    and anchor moved the weights, provided the slow mean counts no evidence for the
    initial weights (``anchor_prior`` 0). With an anchor of 1 the weights equal the slow
    mean after every step.
    """
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(4)
        batches = [jnp.asarray(rng.normal(size=(5, 2))) for _ in range(3)]
        targets = [jnp.asarray(rng.normal(size=(5, 2))) for _ in range(3)]
        settings = {
            "gradient": "precision_weighted",
            "memory": float("inf"),
            "bias_correction": True,
            "damping": 1e-10,
            "trust_region": 1e9,
            "learning_rate": 0.3,
        }

        def build():
            net = (
                DeepNetwork(coupling_fn=jax.nn.leaky_relu)
                .add_layer(size=2, volatility_parent=False)
                .add_layer(size=2, volatility_parent=False)
            )
            return net.weight_initialisation("he", key=jax.random.key(6))

        moments, products = [], []
        for x, y in zip(batches, targets):
            h = np.concatenate(
                [np.asarray(jax.nn.leaky_relu(x)), np.ones((len(x), 1))], axis=1
            )
            moments.append(h.T @ h / len(x))
            products.append(np.asarray(y).T @ h / len(x))
        expected = sum(products) @ np.linalg.inv(sum(moments))

        for anchor in (0.5, 1.0):
            net = build()
            for x, y in zip(batches, targets):
                net.batch_update(
                    x,
                    y,
                    learning_kind="kronecker",
                    learning_kwargs={**settings, "anchor": anchor},
                )
                layer = net.state.layers[1]
                if anchor == 1.0:
                    np.testing.assert_allclose(
                        layer.weights_mean, layer.weights_anchor_mean, atol=1e-12
                    )
            np.testing.assert_allclose(
                net.state.layers[1].weights_anchor_mean, expected, rtol=1e-6
            )

        net = build()
        net.batch_update(
            batches[0], targets[0], learning_kind="kronecker", learning_kwargs=settings
        )
        assert net.state.layers[1].weights_anchor_mean is None
    finally:
        jax.config.update("jax_enable_x64", False)


def test_backprop_gradient_runs_online_only():
    """``fit`` steps the Kronecker rule on the backprop gradient; a batch refuses it."""
    # Two leaky hidden layers with fixed precisions and biases.
    pinned = {"volatility_parent": False}
    net = DeepNetwork(coupling_fn=_leaky, feedforward_uncertainty=True)
    net.add_layer(size=2, precision=1.0, expected_precision=1.0, **pinned)
    for _ in range(2):
        net.add_layer(size=3, precision=10.0, expected_precision=10.0, **pinned)
    net.add_layer(
        size=2,
        coupling_fn=lambda v: v,
        precision=1e10,
        expected_precision=1e10,
        **pinned,
    )
    net = net.weight_initialisation("he", key=jax.random.key(4))
    x = jnp.array([[0.2, -0.5], [1.3, 0.8]])
    y = jnp.array([[0.6, 0.1], [-0.3, 0.4]])
    before = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
    net.fit(
        x,
        y,
        learning_kind="kronecker",
        learning_kwargs={"gradient": "backprop"},
        check_gradient_health=False,
    )
    after = [np.asarray(layer.weights_mean) for layer in net.state.layers[1:]]
    assert all(np.isfinite(a).all() for a in after)
    assert any(not np.allclose(a, b) for a, b in zip(after, before))
    with pytest.raises(NotImplementedError, match="online learning"):
        net.batch_update(
            x,
            y,
            learning_kind="kronecker",
            learning_kwargs={"gradient": "backprop"},
        )


def test_kronecker_anchor_requirements():
    """An anchor outside 0 to 1, or without bias correction, is rejected."""
    from pyhgf.updates.vectorised.learning import resolve_kronecker_settings

    with pytest.raises(ValueError, match="anchor must be between 0 and 1"):
        resolve_kronecker_settings({"anchor": 1.5, "bias_correction": True})
    with pytest.raises(ValueError, match="anchor requires bias_correction"):
        resolve_kronecker_settings({"anchor": 0.5})
    with pytest.raises(ValueError, match="anchor_prior must be zero or positive"):
        resolve_kronecker_settings({"anchor_prior": -1.0})
    assert resolve_kronecker_settings({}).anchor == 0.0


def test_kronecker_replaces_factors_of_another_kind():
    """Installed factors are kept only by a call that reads them as the same kind.

    Factors started at the identity are running means, and bias-corrected factors are
    decayed sums beside a mass, so a call that switches ``bias_correction`` installs
    fresh factors, and an ``anchor`` then finds the mass it requires. The factors of a
    Kalman weight belief hold a precision, so a Kronecker-factored belief replaces them
    and removes the prior precision, and a Kalman weight belief replaces Kronecker
    factors with their mass and slow mean.
    """
    net = (
        DeepNetwork(coupling_fn=jax.nn.leaky_relu)
        .add_layer(size=2, volatility_parent=False)
        .add_layer(size=3, volatility_parent=False)
    )
    net = net.weight_initialisation("he", key=jax.random.key(1))
    x = jnp.array([[0.2, -0.5, 1.0], [1.3, 0.8, -0.4]])
    y = jnp.array([[0.6, 0.1], [-0.3, 0.4]])
    h = np.concatenate([np.asarray(jax.nn.leaky_relu(x)), np.ones((2, 1))], axis=1)
    plain = {"gradient": "precision_weighted"}
    corrected = {**plain, "bias_correction": True, "memory": float("inf")}

    def fit(settings):
        net.fit(
            x,
            y,
            learning_kind="kronecker",
            learning_kwargs=settings,
            check_gradient_health=False,
        )
        return net.state.layers[1]

    assert fit(plain).weights_factor_mass is None
    # Bias-corrected factors start at zero: with an infinite memory they are the sums
    # of the increments of this call alone.
    layer = fit(corrected)
    np.testing.assert_allclose(layer.weights_factor_mass, 2.0)
    np.testing.assert_allclose(
        layer.weights_input_factor, h.T @ h, rtol=1e-5, atol=1e-6
    )
    # Factors of the same kind are kept, and an anchor finds the mass it requires.
    layer = fit({**corrected, "anchor": 0.5})
    np.testing.assert_allclose(layer.weights_factor_mass, 4.0)
    assert layer.weights_anchor_mean is not None
    # Factors started at the identity replace them, without a mass or a slow mean.
    layer = fit(plain)
    assert layer.weights_factor_mass is None
    assert layer.weights_anchor_mean is None

    fit({**corrected, "anchor": 0.5})
    net.install_kalman_belief(prior_precision=2.0)
    layer = net.state.layers[1]
    np.testing.assert_array_equal(layer.weights_input_factor, 2.0 * np.eye(4))
    assert layer.weights_factor_mass is None
    assert layer.weights_anchor_mean is None
    net.install_kronecker_belief()
    layer = net.state.layers[1]
    np.testing.assert_array_equal(layer.weights_input_factor, np.eye(4))
    assert layer.weights_prior_precision is None


@pytest.mark.parametrize(
    ("bottom", "batch", "gradient", "anchored"),
    [
        ("volatile", False, "variational", False),
        ("volatile", False, "backprop", True),
        ("volatile", True, "precision_weighted", False),
        ("categorical", False, "variational", True),
        ("categorical", True, "variational", True),
        ("categorical", True, "precision_weighted", False),
    ],
)
def test_kronecker_layer_stack_learns_as_its_unrolled_layers(
    bottom, batch, gradient, anchored
):
    r"""A ``LayerStack`` carries one belief per slice and learns as its unrolled layers.

    The factors, the mass and the slow mean of a stack have a leading axis over its
    slices, and slice :math:`k` holds the belief of the same layer added with
    ``add_layer``. The stack sits on the observed layer, so the child of its slice 0
    is a clamped layer: continuous, or categorical, whose output increment is a full
    matrix where those of the other slices are diagonal. The trust region is shared
    by the slices and by the layer above the stack.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 2))
    y = np.eye(4)[rng.integers(0, 4, size=12)]
    settings = {"gradient": gradient, "memory": 5.0}
    if anchored:
        settings.update(bias_correction=True, anchor=0.1, anchor_prior=2.0)
    beliefs = []
    jax.config.update("jax_enable_x64", True)
    try:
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
            if batch:
                for first in range(0, 12, 4):
                    net.batch_update(
                        x[first : first + 4],
                        y[first : first + 4],
                        learning_kind="kronecker",
                        learning_kwargs=settings,
                        update_precisions=False,
                    )
            else:
                net.fit(
                    x,
                    y,
                    learning_kind="kronecker",
                    learning_kwargs=settings,
                    check_gradient_health=False,
                )
            rows = []
            for layer, initial in zip(net.state.layers[1:], start):
                assert not np.allclose(layer.weights_mean, initial)
                assert layer.weights_prior_precision is None
                fields = [
                    layer.weights_mean,
                    layer.weights_output_factor,
                    layer.weights_input_factor,
                ]
                if anchored:
                    fields += [layer.weights_factor_mass, layer.weights_anchor_mean]
                else:
                    assert layer.weights_factor_mass is None
                    assert layer.weights_anchor_mean is None
                if isinstance(layer, LayerStack):
                    assert layer.weights_output_factor.shape == (5, 4, 4)
                    assert layer.weights_input_factor.shape == (5, 5, 5)
                    if anchored:
                        assert layer.weights_factor_mass.shape == (5,)
                        assert layer.weights_anchor_mean.shape == (5, 4, 5)
                    rows.extend(zip(*fields))
                else:
                    rows.append(fields)
            beliefs.append([[np.asarray(field) for field in row] for row in rows])

        # The belief of another kind replaces that of every slice.
        net = DeepNetwork().add_layer(size=4).add_layer_stack([4] * 5).add_layer(size=2)
        net.install_kronecker_belief(bias_correction=True, anchor=True)
        net.install_kalman_belief(prior_precision=2.0)
        stack = net.state.layers[1]
        assert isinstance(stack, LayerStack)
        np.testing.assert_array_equal(stack.weights_prior_precision, np.full(5, 2.0))
        assert stack.weights_factor_mass is None
        assert stack.weights_anchor_mean is None
        net.install_kronecker_belief()
        stack = net.state.layers[1]
        assert stack.weights_prior_precision is None
        np.testing.assert_array_equal(
            stack.weights_input_factor, np.broadcast_to(np.eye(5), (5, 5, 5))
        )
    finally:
        jax.config.update("jax_enable_x64", False)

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
