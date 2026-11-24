# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

"""Equinox PyTree types for the vectorised deep network."""

from __future__ import annotations

from typing import Callable, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import field
from jax import Array


class LayerState(eqx.Module):
    r"""Vectorised per-layer state, as an ``eqx.Module``.

    Each field is an array with one entry per node in the layer, except
    ``expected_covariance_root``, a matrix.

    Parameters
    ----------
    mean :
        The posterior mean of the value level.
    precision :
        The posterior precision of the value level.
    expected_mean :
        The predicted (expected) mean of the value level.
    expected_precision :
        The marginal predicted precision :math:`\hat{\pi}_a` of the value level:
        the inverse of the predictive variance after marginalising over the
        value parents' beliefs.
    conditional_expected_precision :
        The conditional predicted precision :math:`\bar{\pi}_a` of the value
        level: the predicted precision given the value parents' states, used by
        the posterior-step relaxation (structured-Gaussian update). It coincides
        with :math:`\hat{\pi}_a` when no value-parent uncertainty is propagated.
    effective_precision :
        The effective precision of the value-level prediction.
    value_prediction_error :
        The value prediction error of the value level.
    mean_vol :
        The posterior mean of the volatility level.
    precision_vol :
        The posterior precision of the volatility level.
    expected_mean_vol :
        The predicted (expected) mean of the volatility level.
    expected_precision_vol :
        The marginal predicted precision of the volatility level.
    effective_precision_vol :
        The effective precision of the volatility-level prediction.
    volatility_prediction_error :
        The volatility prediction error of the volatility level.
    expected_covariance_root :
        The lower triangular square root :math:`\hat{L}` of the predicted covariance
        :math:`\hat{\Sigma} = \hat{L} \hat{L}^\top` of the value level, shape
        ``(n_nodes, n_nodes)``. The prediction step of a hidden layer writes it in a
        network with ``layer_covariance``, and the posterior update reads it (see
        :mod:`pyhgf.updates.vectorised.volatile.covariance`). ``None`` (default) on
        every other layer: the predicted covariance of the input layer is diagonal, and
        no update reads that of the observed layer.
    conditional_precision :
        The posterior precision of the value level given the activations of the value
        parents, which the hidden layers of a network with ``layer_covariance`` carry
        from one sample to the next (see :class:`pyhgf.model.DeepNetwork`). ``None``
        (default) on every other layer.
    routed_error :
        The error message the layer received from the layer below, one value per node,
        which the weights predicting a hidden layer of a network with
        ``layer_covariance`` are learned from (see
        :func:`~pyhgf.updates.vectorised.learning.learning_weights_vectorised`). On the
        input layer of such a network, it is the error that
        :func:`~pyhgf.utils.vectorised_belief_propagation.input_prediction_error`
        returns. ``None`` (default) on every other layer, where it is the value
        prediction error times the posterior precision.
    residual_variance :
        The variance of the residuals of the linearised coupling functions of the
        value parents, which the prediction counts in the conditional predicted
        variance :math:`1/\bar{\pi}_a` under ``coupling_moments="exact"`` (see
        :func:`pyhgf.updates.vectorised.volatile.prediction.vectorised_layer_prediction`).
        It is zero under ``coupling_moments="taylor"``. The precision that a layer
        carries to the next sample leaves it out (see
        :func:`pyhgf.utils.vectorised_belief_propagation.carry_precisions`).
        ``None`` on a state built without it stands for zero. It is ``None`` in a
        network with ``layer_covariance``, whose conditional predicted variance leaves
        it out.
    """

    # Value level (external)
    mean: Array
    precision: Array
    expected_mean: Array
    expected_precision: Array
    conditional_expected_precision: Array
    effective_precision: Array
    value_prediction_error: Array
    # Volatility level (internal). ``None`` when the layer has no volatility
    # parent (see :meth:`create`).
    mean_vol: Optional[Array]
    precision_vol: Optional[Array]
    expected_mean_vol: Optional[Array]
    expected_precision_vol: Optional[Array]
    effective_precision_vol: Optional[Array]
    volatility_prediction_error: Optional[Array]
    # Set by the prediction sweep of a network with ``layer_covariance``.
    expected_covariance_root: Optional[Array] = None
    # Set by its update sweep.
    conditional_precision: Optional[Array] = None
    routed_error: Optional[Array] = None
    # Residual variance of the linearised coupling functions of the value parents
    # (value level), written by the prediction step.
    residual_variance: Optional[Array] = None

    @classmethod
    def create(cls, n_nodes: int, has_volatility_parent: bool = True) -> "LayerState":
        """Initialise a layer state with defaults.

        With ``has_volatility_parent=False`` the six volatility-level fields are
        set to ``None`` instead of being allocated. A frozen volatility level is
        never predicted or updated — every access to these fields sits behind a
        ``has_volatility_parent`` guard (see
        :func:`pyhgf.updates.vectorised.volatile.prediction` and
        :mod:`~pyhgf.updates.vectorised.volatile.prediction_error`) — so storing
        them would only carry dead arrays through the state. As ``None`` pytree
        nodes they hold no data and are skipped by every ``tree_map`` over the
        state (stacking, scanning, recording).
        """
        vol = (
            (lambda v: jnp.full(n_nodes, v))
            if has_volatility_parent
            else (lambda v: None)
        )
        return cls(
            mean=jnp.zeros(n_nodes),
            precision=jnp.ones(n_nodes),
            expected_mean=jnp.zeros(n_nodes),
            expected_precision=jnp.ones(n_nodes),
            conditional_expected_precision=jnp.ones(n_nodes),
            effective_precision=jnp.zeros(n_nodes),
            value_prediction_error=jnp.zeros(n_nodes),
            mean_vol=vol(0.0),
            precision_vol=vol(1.0),
            expected_mean_vol=vol(0.0),
            expected_precision_vol=vol(1.0),
            effective_precision_vol=vol(0.0),
            volatility_prediction_error=vol(0.0),
            residual_variance=jnp.zeros(n_nodes),
        )

    @classmethod
    def create_continuous(
        cls, n_nodes: int, has_volatility_parent: bool = False
    ) -> "LayerState":
        """Initialise the state of a layer of regular continuous nodes."""
        vope = jnp.zeros(n_nodes) if has_volatility_parent else None
        return cls(
            mean=jnp.zeros(n_nodes),
            precision=jnp.ones(n_nodes),
            expected_mean=jnp.zeros(n_nodes),
            expected_precision=jnp.ones(n_nodes),
            conditional_expected_precision=jnp.ones(n_nodes),
            effective_precision=jnp.zeros(n_nodes),
            value_prediction_error=jnp.zeros(n_nodes),
            mean_vol=None,
            precision_vol=None,
            expected_mean_vol=None,
            expected_precision_vol=None,
            effective_precision_vol=None,
            volatility_prediction_error=vope,
            residual_variance=jnp.zeros(n_nodes),
        )


# The six volatility-level fields of :class:`LayerState`, set to ``None`` on a
# layer without a volatility parent (see :meth:`LayerState.create`).
VOLATILITY_STATE_FIELDS: tuple = (
    "mean_vol",
    "precision_vol",
    "expected_mean_vol",
    "expected_precision_vol",
    "effective_precision_vol",
    "volatility_prediction_error",
)


class LayerParams(eqx.Module):
    r"""Per-layer static parameters.

    Each field is an array with one entry per node in the layer, or ``None`` when
    the field does not apply to the layer's kind: volatile layers carry
    ``tonic_volatility_vol`` (plus ``tonic_volatility`` when the value level's
    own tonic volatility is enabled — see ``DeepNetwork(tonic_volatility=True)``),
    continuous layers carry the other three.

    Parameters
    ----------
    tonic_volatility_vol :
        The tonic (baseline) volatility of the implied internal volatility level
        (volatile layers only).
    tonic_volatility :
        The tonic (baseline) log-volatility :math:`\omega` of the node's own
        Gaussian random walk. Continuous layers always carry it; volatile layers
        carry it only when enabled, and ``None`` means the value level has no
        intrinsic volatility at all.
    tonic_drift :
        The constant drift :math:`\rho` added to the predicted mean at every
        time step (continuous layers only).
    autoconnection_strength :
        The AR(1) coefficient :math:`\lambda \in [0, 1]` on the node's own mean
        in the prediction; ``1.0`` is a pure random walk (continuous layers
        only).
    prior_precision :
        The prior precision :math:`\pi_0` of the value level: the precision a
        volatile layer starts every sample from when it does not carry its
        posterior precision between samples (``DeepNetwork(carry_precision=False)``).
        Set from the layer's initial ``precision`` when the network is built.
    """

    tonic_volatility_vol: Optional[Array] = None
    tonic_volatility: Optional[Array] = None
    tonic_drift: Optional[Array] = None
    autoconnection_strength: Optional[Array] = None
    prior_precision: Optional[Array] = None

    @classmethod
    def create(
        cls,
        n_nodes: int,
        tonic_volatility_vol: float = -4.0,
        tonic_volatility: Optional[float] = None,
        prior_precision: float = 1.0,
    ) -> "LayerParams":
        """Initialise volatile-layer params with defaults.

        ``tonic_volatility=None`` (the default) leaves the field structurally
        absent: the value level has no intrinsic volatility and diffuses only
        through its volatility parent. ``prior_precision`` defaults to the initial
        ``precision`` of :meth:`LayerState.create`.
        """
        return cls(
            tonic_volatility_vol=jnp.full(n_nodes, tonic_volatility_vol),
            tonic_volatility=(
                None
                if tonic_volatility is None
                else jnp.full(n_nodes, tonic_volatility)
            ),
            prior_precision=jnp.full(n_nodes, prior_precision),
        )

    @classmethod
    def create_continuous(
        cls,
        n_nodes: int,
        tonic_volatility: float = -4.0,
        tonic_drift: float = 0.0,
        autoconnection_strength: float = 1.0,
    ) -> "LayerParams":
        """Initialise continuous-layer params with the nodalised defaults."""
        return cls(
            tonic_volatility=jnp.full(n_nodes, tonic_volatility),
            tonic_drift=jnp.full(n_nodes, tonic_drift),
            autoconnection_strength=jnp.full(n_nodes, autoconnection_strength),
        )


class Layer(eqx.Module):
    r"""One layer of the vectorised deep network.

    ``weights_mean`` holds the *incoming* weights: the matrix connecting the layer
    *below* (child) into this layer (parent). The bottom layer (index 0) has
    ``weights_mean=None`` because no layer sits below it. Shape: ``(n_child, n_self[+1])``;
    the optional ``+1`` column carries the bias when ``add_constant_input=True``.

    Parameters
    ----------
    state :
        The per-layer state (see :py:class:`LayerState`).
    params :
        The per-layer static parameters (see :py:class:`LayerParams`).
    weights_mean :
        The incoming weights, i.e. the matrix connecting the layer below (child)
        into this layer, or `None` for the bottom layer. Also the mean of each
        weight's belief where one is installed.
    coupling_fn :
        The coupling function applied to the incoming weights.
    add_constant_input :
        Whether a constant (bias) input column is appended to the weights.
    has_volatility_parent :
        Whether the layer has a volatility parent.
    is_input_layer :
        Whether the layer is the input (bottom) layer of the network.
    fully_connected :
        Whether the incoming weights are fully connected.
    kind :
        The kind of layer, one of ``"volatile"``, ``"binary"``, ``"categorical"``,
        or ``"continuous"``.
    weights_precision_delta :
        Weight-belief precision, the second parameter of the belief each weight
        carries: ``weights_mean`` is the belief's mean and this its accumulated
        precision **above the prior**, same shape. The delta over the prior is
        stored rather than the precision itself because it starts at zero, so a
        per-step increment far below the prior precision accumulates exactly.
    value_child_idx :
        Continuous layers only — index (into ``VectorisedNetwork.layers``) of the layer this
        layer is the *value parent* of, or ``None``. ``weights_mean`` then connects
        that child into this layer, shape ``(n_child, n_self)``, and enters the
        drift of the child's predicted mean. The chain convention of volatile
        networks (``weights_mean`` always connects the layer directly below) is a
        special case with ``value_child_idx = self_index - 1``.
    volatility_child_idx :
        Continuous layers only — index of the layer this layer is the *volatility
        parent* of, or ``None``. ``volatility_weights`` connects that child.
    volatility_weights :
        Volatility-coupling matrix :math:`\kappa`, shape ``(n_child, n_self)``,
        connecting the volatility child named by ``volatility_child_idx`` into
        this layer. Fixed at construction — never part of the learned weights
        (excluded from :meth:`VectorisedNetwork.weights_tuple`).
    weights_input_gram :
        Accumulated second moment of the coupled parent activations, or ``None``
        when none is installed. Shape ``(n_self[+1], n_self[+1])``, the last
        axis of ``weights_mean`` on both sides, so a bias column is included.
        Under ``learning_kind="synaptic_uncertainty"`` each learning step
        advances it as ``weights_precision_delta`` is advanced, with the same
        increment scale and the same ``1 / window`` decay, but with the full
        outer product :math:`h h^\top` of the parent activations in place of
        the increment :math:`p \otimes h^2` (see
        :func:`pyhgf.updates.vectorised.learning.vectorised_input_gram_update`).
        In a one-to-one layer (``fully_connected=False``) each row has a single
        input, so only the diagonal :math:`h_i^2` is recorded. It is recorded
        only and does not enter the weight update.
    weights_gradient :
        The descent gradient of the most recent learning step, same shape as
        ``weights_mean``, or ``None`` when none is installed. Under
        ``learning_kind="synaptic_uncertainty"`` each learning step overwrites
        it with the batch mean gradient that the mean update divided by the
        precision, masked to the edges in a one-to-one layer. It is recorded
        only and does not enter the weight update.
    weights_step_gram :
        Running average of the second moment of the coupled parent activations
        over the last ``natural_memory`` learning steps, or ``None`` when none is
        installed. Same shape as ``weights_input_gram``, and diagonal in a
        one-to-one layer as that matrix is. Under
        ``learning_kind="synaptic_uncertainty"`` each learning step advances it
        as :math:`G \leftarrow (1 - \alpha) G + \alpha \overline{h h^\top}`, with
        :math:`\alpha` the ``weights_step_rate`` or :math:`1/M` (see
        :func:`pyhgf.updates.vectorised.learning.vectorised_step_gram_update`).
        It is independent of ``weights_input_gram``, whose scale and memory
        follow the accumulated precision, and is the input side of a
        natural-gradient step a caller can take from the recorded fields. It is
        recorded only and does not enter the weight update.
    weights_step_mass :
        Scalar normaliser of ``weights_step_gram``, advanced as :math:`m
        \leftarrow (1 - \alpha) m + \alpha` from zero, so that :math:`G / m` is
        the average of the batches seen rather than a sum shrunk toward its zero
        start.
    weights_step_rate :
        Scalar mixing rate :math:`\alpha` of ``weights_step_gram`` for this
        weight matrix, in :math:`(0, 1]`, or ``None`` (default) for
        :math:`1/M` with :math:`M` the ``natural_memory``. The learning step
        reads it and never writes it, so a caller can set it between steps.
    weights_step_surprise :
        Scalar written by every learning step that advances
        ``weights_step_gram``, or ``None`` (default) to skip it: the largest
        eigenvalue of :math:`(\bar G + \delta I)^{-1} G_b`, with :math:`G_b`
        the batch's Gram matrix and :math:`\bar G` the running average before
        the batch is mixed in (see
        :func:`pyhgf.updates.vectorised.learning.step_gram_surprise`).
    weights_step_rows :
        Running row evidence, shape ``(n_children,)``, or ``None`` (default)
        when none is installed. Every learning step that advances
        ``weights_step_gram`` mixes in, at the same rate, the row sums of the
        batch's importance increment :math:`p \otimes h^2` over the edges (see
        :func:`pyhgf.updates.vectorised.learning.vectorised_step_rows_update`).
        Divided by its mean over rows it is the row scale of the
        Kronecker-factored curvature whose input side is ``weights_step_gram``.
        It is recorded only and does not enter the weight update.
    weights_batch_gram :
        The current step's batch Gram matrix, the same matrix that step mixed
        into ``weights_step_gram`` and added to ``weights_input_gram`` (evidence
        weighted under ``gram_evidence``), or ``None`` (default) when none is
        installed. Same shape as ``weights_input_gram``. Each learning step
        overwrites it, as it overwrites ``weights_gradient``; it is recorded only
        and does not enter the weight update.
    weights_output_factor :
        Output factor :math:`\Omega` of the Kronecker-factored precision of the
        incoming weights, shape ``(n_child, n_child)``, or ``None`` (default) when
        none is installed. Under ``learning_kind="kronecker"`` each learning step
        mixes in the precision the observations give the child's prediction, and the
        weight step is preconditioned by it (see
        :func:`pyhgf.updates.vectorised.learning.resolve_kronecker_settings`).
    weights_input_factor :
        Input factor :math:`\Gamma` of the same precision, shape
        ``(n_self[+1], n_self[+1])``, the last axis of ``weights_mean`` on both sides,
        or ``None`` (default). Under ``learning_kind="kronecker"`` each learning step
        mixes in the posterior second moment of the coupled activations of this
        layer, the constant input included.
    weights_factor_mass :
        Scalar mass of the two Kronecker factors when they are bias-corrected, or
        ``None`` (default) when they start at the identity. Bias-corrected factors are
        decayed sums of their increments, and divided by the mass they are the
        weighted means of those increments (see
        :func:`pyhgf.updates.vectorised.learning.kronecker_mass_update`).
    weights_anchor_mean :
        Slow mean of the Kronecker-factored weight belief, shape of
        ``weights_mean``, or ``None`` (default) when none is installed. Under
        ``learning_kind="kronecker"`` with an ``anchor`` above zero, each learning
        step combines it with the batch and pulls the weights toward it (see
        :func:`pyhgf.updates.vectorised.learning.kronecker_slow_mean_update`).
    """

    state: LayerState
    params: LayerParams
    weights_mean: Optional[Array]
    coupling_fn: Callable = field(static=True)
    add_constant_input: bool = field(static=True)
    has_volatility_parent: bool = field(static=True)
    is_input_layer: bool = field(static=True)
    fully_connected: bool = field(static=True)
    kind: str = field(
        static=True
    )  # "volatile" | "binary" | "categorical" | "continuous"
    weights_precision_delta: Optional[Array] = None
    value_child_idx: Optional[int] = field(static=True, default=None)
    volatility_child_idx: Optional[int] = field(static=True, default=None)
    volatility_weights: Optional[Array] = None
    weights_input_gram: Optional[Array] = None
    weights_gradient: Optional[Array] = None
    weights_step_gram: Optional[Array] = None
    weights_step_mass: Optional[Array] = None
    weights_step_rate: Optional[Array] = None
    weights_step_surprise: Optional[Array] = None
    weights_step_rows: Optional[Array] = None
    weights_batch_gram: Optional[Array] = None
    weights_output_factor: Optional[Array] = None
    weights_input_factor: Optional[Array] = None
    weights_factor_mass: Optional[Array] = None
    weights_anchor_mean: Optional[Array] = None


class LayerStack(eqx.Module):
    """N identical layers stacked into one PyTree with a leading ``(N,)`` axis.

    ``state``/``params`` have leading axis ``N`` (each field shape goes from
    ``(n_nodes,)`` to ``(N, n_nodes)``). ``weights_mean`` goes from
    ``(n_child, n_self[+1])`` to ``(N, n_child, n_self[+1])``. Slice index 0 is the
    *bottommost* slice in the stack (closest to layer 0 of the network); slice ``N-1``
    is the topmost.

    Validation constraints, enforced at build time:

    * The layer immediately below the stack must have the same node count as the
      stack width (so ``weights_mean[0]`` shape matches).
    * ``weights_mean[k]`` for k > 0 is a square ``(W, W+bias)`` block connecting
      slice k (parent) to slice k-1 (child) within the stack.

    Parameters
    ----------
    state :
        The stacked per-layer state, each field with a leading ``(N,)`` axis.
    params :
        The stacked per-layer static parameters, each field with a leading
        ``(N,)`` axis.
    weights_mean :
        The stacked incoming weight matrices, shape ``(N, n_child, n_self[+1])``.
    coupling_fn :
        The coupling function shared by all stacked layers.
    add_constant_input :
        Whether a constant (bias) input column is appended to the weights.
    has_volatility_parent :
        Whether the layers have a volatility parent.
    fully_connected :
        Whether the incoming weights are fully connected.
    kind :
        The kind of layer, one of ``"volatile"``, ``"binary"``, or ``"categorical"``.
    n_layers :
        The number of stacked layers ``N``.
    """

    state: LayerState  # each field shape: (N, n_nodes)
    params: LayerParams  # each field shape: (N, n_nodes)
    weights_mean: Array  # shape: (N, n_child, n_self[+1])
    coupling_fn: Callable = field(static=True)
    add_constant_input: bool = field(static=True)
    has_volatility_parent: bool = field(static=True)
    fully_connected: bool = field(static=True)
    kind: str = field(static=True)
    n_layers: int = field(static=True)
    #: The stacked weight-belief precisions, shape ``(N, n_child, n_self[+1])``,
    #: or ``None`` when the stack carries no weight belief. Holds the precision_delta
    #: over the prior, exactly as :attr:`Layer.weights_precision_delta`.
    weights_precision_delta: Optional[Array] = None


def stack_layers(layers: list) -> LayerStack:
    """Combine N identical ``Layer`` instances into a single ``LayerStack``.

    All ``Layer``s must share static-field values (kind, coupling_fn,
    add_constant_input, has_volatility_parent, fully_connected) and have ``weights_mean``
    of identical shape. Static fields are taken from the first layer; arrays are stacked
    along a new axis 0.

    A ``LayerStack`` carries no DAG topology, so the continuous-layer fields
    (``value_child_idx``, ``volatility_child_idx``, ``volatility_weights``) have no
    counterpart here and continuous layers cannot be stacked.

    Parameters
    ----------
    layers :
        The list of identical ``Layer`` instances to stack.

    Returns
    -------
    layer_stack :
        The combined :py:class:`LayerStack`.
    """
    if not layers:
        raise ValueError("Cannot stack an empty list of Layers.")
    first = layers[0]
    for k, lay in enumerate(layers):
        if not isinstance(lay, Layer):
            raise TypeError(f"layers[{k}] is not a Layer: {type(lay).__name__}")
        for attr in (
            "add_constant_input",
            "has_volatility_parent",
            "fully_connected",
            "kind",
        ):
            if getattr(lay, attr) != getattr(first, attr):
                raise ValueError(
                    f"Cannot stack layers with differing static field {attr!r}: "
                    f"layers[0].{attr}={getattr(first, attr)!r}, "
                    f"layers[{k}].{attr}={getattr(lay, attr)!r}."
                )
        if lay.coupling_fn is not first.coupling_fn:
            raise ValueError(
                f"Cannot stack layers with differing coupling_fn identities. "
                f"Hoist the function to module scope so all layers share it."
            )
        if lay.weights_mean is None:
            raise ValueError(
                f"layers[{k}] has weights_mean=None (bottom layer of the network "
                f"can't be inside a LayerStack)."
            )
        if lay.weights_mean.shape != first.weights_mean.shape:
            raise ValueError(
                f"layers[{k}].weights_mean.shape={lay.weights_mean.shape} differs "
                f"from layers[0].weights_mean.shape={first.weights_mean.shape}."
            )

    stacked_state = jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs), *(lay.state for lay in layers)
    )
    stacked_params = jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs), *(lay.params for lay in layers)
    )
    stacked_weights = jnp.stack([lay.weights_mean for lay in layers])
    # A belief is stacked only when every slice carries one, since the stacked
    # field is one array across the whole stack.
    carries_belief = [lay.weights_precision_delta is not None for lay in layers]
    if any(carries_belief) and not all(carries_belief):
        raise ValueError(
            "Cannot stack layers where only some carry a weight belief: "
            f"{sum(carries_belief)} of {len(layers)} have "
            "weights_precision_delta. Install it on every layer or none."
        )
    stacked_precision = (
        jnp.stack([lay.weights_precision_delta for lay in layers])
        if all(carries_belief)
        else None
    )

    return LayerStack(
        state=stacked_state,
        params=stacked_params,
        weights_mean=stacked_weights,
        coupling_fn=first.coupling_fn,
        add_constant_input=first.add_constant_input,
        has_volatility_parent=first.has_volatility_parent,
        fully_connected=first.fully_connected,
        kind=first.kind,
        n_layers=len(layers),
        weights_precision_delta=stacked_precision,
    )


class VectorisedNetwork(eqx.Module):
    """Complete vectorised network state.

    ``time_step`` is *not* stored on the network — it is passed as a per-step input to
    ``propagation_step``, matching the nodalised backend's
    ``input_data(time_steps=...)`` API.

    Optimiser state lives in a separate ``optax`` opt-state carried alongside
    ``VectorisedNetwork`` in the scan carry; it is not part of the network PyTree.

    ``layers`` is a mixed tuple of ``Layer`` and ``LayerStack`` elements.

    Parameters
    ----------
    layers :
        A mixed tuple of ``Layer`` and ``LayerStack`` elements, ordered from the
        bottom (input) layer to the top.
    volatility_updates :
        The volatility update scheme, e.g. ``"unbounded"``.
    max_posterior_precision :
        The maximum posterior precision used to clip the precision updates.
    update_input_layer :
        Whether the sweeps reach the top (input) layer — see
        :class:`pyhgf.model.DeepNetwork`.
    predict_precision :
        Whether the prediction sweep advances the precisions — see
        :func:`pyhgf.updates.vectorised.volatile.prediction.vectorised_layer_prediction`.
    feedforward_uncertainty :
        Whether value parents propagate their uncertainty to their children's
        predicted precision — see :class:`pyhgf.model.DeepNetwork`.
    carry_precision :
        Whether volatile layers carry their posterior precision from one sample to
        the next (see :class:`pyhgf.model.DeepNetwork`).
    mean_field_updates :
        If ``False`` (default), use the relaxed prediction and posterior updates.
        If ``True``, use the original mean-field updates — see
        :class:`pyhgf.model.DeepNetwork`.
    layer_covariance :
        Whether the relaxed updates carry a covariance matrix per layer within a
        sample (see :class:`pyhgf.model.DeepNetwork`).
    coupling_moments :
        How the relaxed updates take the uncertainty of a value parent through its
        coupling function, ``"taylor"`` (default) or ``"exact"`` (see
        :class:`pyhgf.model.DeepNetwork`).
    """

    layers: tuple
    volatility_updates: str = field(static=True)
    max_posterior_precision: float = field(static=True)
    precision_clipping_value: float = field(static=True, default=1e-6)
    update_input_layer: bool = field(static=True, default=False)
    predict_precision: bool = field(static=True, default=True)
    feedforward_uncertainty: bool = field(static=True, default=False)
    carry_precision: bool = field(static=True, default=True)
    mean_field_updates: bool = field(static=True, default=False)
    layer_covariance: bool = field(static=True, default=False)
    coupling_moments: str = field(static=True, default="taylor")

    @property
    def n_layers(self) -> int:
        """Number of *elements* (``Layer`` or ``LayerStack``) in the network.

        A ``LayerStack`` counts as one element; use ``n_total_slices`` for the number of
        unrolled layers.
        """
        return len(self.layers)

    @property
    def n_total_slices(self) -> int:
        """Total unrolled layer count, expanding every ``LayerStack``."""
        return sum(
            (e.n_layers if isinstance(e, LayerStack) else 1) for e in self.layers
        )

    def get_layer_sizes(self) -> list[int]:
        """Per-element node count (one entry per ``Layer`` / ``LayerStack``)."""
        out = []
        for elem in self.layers:
            if isinstance(elem, LayerStack):
                out.append(elem.state.mean.shape[1])  # (N, n_nodes) -> n_nodes
            else:
                out.append(elem.state.mean.shape[0])
        return out

    def weights_tuple(self) -> tuple:
        """Per-element ``weights_mean`` tuple, matched 1:1 to ``self.layers``."""
        return tuple(elem.weights_mean for elem in self.layers)

    # ------------------------------------------------------------------
    # Legacy-shape views used by existing tests and the Rust-parity
    # cross-check. These are not used in the hot path — the kernels read
    # ``layer.state`` / ``layer.weights_mean`` directly. For ``LayerStack``
    # elements these views flatten the stack into its constituent slices
    # so consumers see the unrolled shape.
    # ------------------------------------------------------------------
    @property
    def weights(self) -> tuple:
        """Tuple of weight matrices (legacy view).

        Stacks are flattened.         Each entry is a ``(n_child, n_self[+1])`` array.
        The ``None`` slot on layer 0 is         dropped, and any ``LayerStack`` is
        expanded slice-by-slice.
        """
        out = []
        for elem in self.layers:
            if isinstance(elem, LayerStack):
                for k in range(elem.n_layers):
                    out.append(elem.weights_mean[k])
            elif elem.weights_mean is not None:
                out.append(elem.weights_mean)
        return tuple(out)

    @property
    def params(self) -> tuple:
        """Per-layer ``LayerParams`` tuple."""
        out = []
        for elem in self.layers:
            if isinstance(elem, LayerStack):
                for k in range(elem.n_layers):
                    out.append(jax.tree_util.tree_map(lambda x, k=k: x[k], elem.params))
            else:
                out.append(elem.params)
        return tuple(out)


# Convenience constant: every ``LayerState`` field, ordered as declared. Pass
# to ``DeepNetwork.fit(record=RECORD_ALL)`` for the legacy "record everything"
# behaviour without enumerating the field list at the call site.
RECORD_ALL: tuple = tuple(LayerState.__dataclass_fields__.keys())
