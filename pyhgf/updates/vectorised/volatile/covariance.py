# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

r"""Relaxed updates of volatile layers with a covariance matrix per layer.

These kernels hold the matrix form of the relaxed prediction and posterior updates,
used by :class:`pyhgf.model.DeepNetwork` with ``layer_covariance=True``. The nodes of a
layer share their value parents and their value children, so their beliefs are
correlated; the diagonal updates treat them as independent. Here every layer carries a
full covariance within one sample.

Each layer :math:`a` is predicted from the layer :math:`b` above it, with the coupling
function replaced by a linear function of :math:`x_b`
(:meth:`pyhgf.coupling.Coupling.linearise`):

.. math::

    x_a = W \big( c_b + A_b (x_b - \hat{\mu}_b) + e_b \big) + \varepsilon_a, \qquad
    e_b \sim \mathcal{N}(0, R_b), \qquad
    \varepsilon_a \sim \mathcal{N}(0, \bar{P}_a^{-1}),

with :math:`\bar{P}_a` the diagonal matrix of the conditional expected precisions of
:math:`a`. The slopes :math:`A_b` and the residual variances :math:`R_b` are diagonal
matrices. With ``coupling_moments="taylor"``, :math:`c_b = g(\hat{\mu}_b)`,
:math:`A_b = \operatorname{diag}(g'(\hat{\mu}_b))` and :math:`R_b = 0`. With
``coupling_moments="exact"``, the linear function is the closest to :math:`g` in mean
squared error under the predicted belief :math:`\mathcal{N}(\hat{\mu}_b,
\hat{\Sigma}_b)` of the layer. The slope of this function is diagonal for any
covariance, since :math:`\mathrm{Cov}[g(x_i), x_j] = \mathbb{E}[g'(x_i)]
\hat{\Sigma}_{ij}` (Stein's lemma), so that the variance of each node gives
:math:`c_b`, :math:`A_b` and the diagonal of :math:`R_b`. The covariance between the
residuals of two nodes is left out: it is of second order in their correlation.

The predicted mean and covariance are

.. math::

    \hat{\mu}_a = W c_b, \qquad
    \hat{\Sigma}_a = \bar{P}_a^{-1}
        + W \big( A_b \hat{\Sigma}_b A_b + R_b \big) W^\top,

the matrix form of the feedforward uncertainty of the diagonal updates. The residuals
of one parent reach every node of the layer, so their variance is part of the
covariance above and not of :math:`\bar{P}_a^{-1}`, which holds the variance that each
node carried and its volatility.

The update travels bottom up as an evidence matrix :math:`\Lambda_a` and an information
vector :math:`\nu_a`, both about the deviation :math:`x_a - \hat{\mu}_a`. A layer
passes them on through one matrix,

.. math::

    G_a = \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1}, \qquad
    \Lambda_u = W^\top G_a \Lambda_a W, \qquad
    \nu_u = W^\top G_a \nu_a,

the matrix form of the factor :math:`\bar{\pi}_a / (\bar{\pi}_a + \pi_y)` of the
diagonal updates: :math:`G_a \Lambda_a` and :math:`G_a \nu_a` are the evidence and the
information about the prediction of the layer, and :math:`W` takes them to the
activation :math:`g(x_b)` of the layer above. This layer takes them through the
residual and the slope of its coupling function,

.. math::

    \Lambda_b = A_b (I + \Lambda_u R_b)^{-1} \Lambda_u A_b, \qquad
    \nu_b = A_b (I + \Lambda_u R_b)^{-1} \nu_u.

The observed layer :math:`o` is known, so that the evidence and the information about
its prediction are :math:`\bar{P}_o` and :math:`\bar{P}_o (y - \hat{\mu}_o)`. The
posterior of a layer is

.. math::

    \Sigma_b = (\hat{\Sigma}_b^{-1} + \Lambda_b)^{-1}, \qquad
    \mu_b = \hat{\mu}_b + \Sigma_b \nu_b.

For a network of linear layers this is exact Gaussian inference given the input and the
observations; with one node per layer it is the diagonal relaxed update. As in the
diagonal precision update, the second-order term, proportional to :math:`g''`, is left
out.

The kernels compute these quantities from square roots: a factor :math:`\hat{L}_a` with
:math:`\hat{\Sigma}_a = \hat{L}_a \hat{L}_a^\top`, and the pair :math:`(B_a, z_a)` with
:math:`\Lambda_a = B_a^\top B_a` and :math:`\nu_a = B_a^\top z_a`, one row per observed
node at most. The ratio of the largest to the smallest singular value of a square root
is the square root of that of its matrix. The matrices lose the directions with little
evidence to rounding when the evidence is large against the predicted precision of the
layer, or when a layer has nodes that the observations do not determine; the square
roots keep them. Since :math:`B_a` has one row per observed node at most, the evidence
has that rank at most, and the posterior update of a layer of :math:`n` nodes costs
:math:`O(n^2 r)` operations for :math:`r` rows (:func:`posterior_factor`).

The prediction step of a layer
(:func:`pyhgf.updates.vectorised.volatile.vectorised_layer_prediction`) stores
:math:`\hat{L}_a` in its state (``expected_covariance_root``). The posterior update
reads it, and the pair :math:`(B_a, z_a)` goes from one layer to the next without being
stored.
"""

import dataclasses
from typing import Callable, Optional

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular

from pyhgf.coupling import Coupling
from pyhgf.typing.vectorised import LayerState


def propagated_root(
    parent: LayerState, weights: Array, slope: Array, residual: Optional[Array] = None
) -> Array:
    r"""Square root of the covariance that a layer propagates to the layer below.

    Returns the matrix

    .. math::

        W \begin{bmatrix} A_b \hat{L}_b & R_b^{1/2} \end{bmatrix},

    whose product with its transpose is
    :math:`W (A_b \hat{\Sigma}_b A_b + R_b) W^\top`.

    Parameters
    ----------
    parent :
        State of the parent layer :math:`b` after its prediction. The input layer has no
        ``expected_covariance_root``: its predicted covariance is diagonal, one over its
        expected precision.
    weights :
        Weight matrix :math:`W` connecting the layer to its parent, without the bias
        column, shape ``(n_a, n_b)``.
    slope :
        The diagonal of :math:`A_b`, shape ``(n_b,)``.
    residual :
        The diagonal of :math:`R_b`, shape ``(n_b,)``. ``None`` (default) stands for
        zero.

    Returns
    -------
    Array
        The square root, shape ``(n_a, n_b)`` without a residual and ``(n_a, 2 n_b)``
        with one.
    """
    jacobian = weights * slope
    if parent.expected_covariance_root is None:
        root = jacobian / jnp.sqrt(parent.expected_precision)
    else:
        root = jacobian @ parent.expected_covariance_root
    if residual is None:
        return root
    return jnp.hstack([root, weights * jnp.sqrt(residual)])


def predicted_factor(conditional_precision: Array, parent_root: Array) -> Array:
    r"""Square root of the predicted covariance of a layer.

    Returns the lower triangular :math:`\hat{L}_a` such that

    .. math::

        \hat{L}_a \hat{L}_a^\top = \hat{\Sigma}_a = \bar{P}_a^{-1} + C_a C_a^\top,

    from the QR decomposition of :math:`C_a` and :math:`\bar{P}_a^{-1/2}`, both
    transposed and stacked, with :math:`C_a` the square root of the covariance that the
    parent layer propagates to the layer.

    Parameters
    ----------
    conditional_precision :
        Conditional expected precision of each node of the layer, shape ``(n_a,)``.
    parent_root :
        :math:`C_a`, from :func:`propagated_root`, with ``n_a`` rows.

    Returns
    -------
    Array
        The square root of the predicted covariance, shape ``(n_a, n_a)``.
    """
    stacked = jnp.vstack([
        parent_root.T,
        jnp.diag(1.0 / jnp.sqrt(conditional_precision)),
    ])
    return jnp.linalg.qr(stacked, mode="r").T


def message_from_child(
    layer: LayerState,
    weights: Array,
    coupling_fn: Callable,
    message: tuple[Array, Array],
    coupling_moments: str = "taylor",
) -> tuple[Array, Array]:
    r"""Evidence and information that a layer receives from the layer below it.

    The message holds the square roots :math:`(B', z')` of the evidence and of the
    information about the prediction of the layer below. With :math:`B_u = B' W` and the
    QR decomposition of :math:`R_b^{1/2} B_u^\top` stacked on the identity, whose
    triangular factor :math:`T` satisfies :math:`T^\top T = I + B_u R_b B_u^\top`, the
    square roots

    .. math::

        B_b = T^{-\top} B_u A_b, \qquad z_b = T^{-\top} z'

    give :math:`B_b^\top B_b = \Lambda_b` and :math:`B_b^\top z_b = \nu_b`. Without a
    residual, :math:`T = I`.

    Parameters
    ----------
    layer :
        State of the layer :math:`b` that receives the message, after its prediction.
    weights :
        Weight matrix :math:`W` connecting the layer below to this layer, shape
        ``(n_a, n_b)``, or ``(n_a, n_b + 1)`` with a bias column, which is not read.
    coupling_fn :
        Coupling function of the layer.
    message :
        :math:`(B', z')`, of shapes ``(n_rows, n_a)`` and ``(n_rows,)``.
    coupling_moments :
        ``"taylor"`` (default) or ``"exact"``, as in the prediction of the layer below.

    Returns
    -------
    tuple
        :math:`B_b`, shape ``(n_rows, n_b)``, and :math:`z_b`, shape ``(n_rows,)``.
    """
    evidence_root, information_root = message
    _, slope, residual = Coupling.from_callable(coupling_fn).linearise(
        layer.expected_mean, 1.0 / layer.expected_precision, coupling_moments
    )
    evidence_root = evidence_root @ weights[:, : slope.shape[0]]
    if coupling_moments == "exact":
        identity = jnp.eye(evidence_root.shape[0], dtype=evidence_root.dtype)
        triangular = jnp.linalg.qr(
            jnp.vstack([(evidence_root * jnp.sqrt(residual)).T, identity]), mode="r"
        )
        evidence_root = solve_triangular(triangular, evidence_root, trans="T")
        information_root = solve_triangular(triangular, information_root, trans="T")
    return evidence_root * slope, information_root


def posterior_factor(prior_root: Array, evidence_root: Array) -> tuple[Array, Array]:
    r"""Square root of a Gaussian posterior covariance, from evidence of low rank.

    With :math:`\hat{\Sigma} = P P^\top` and :math:`\Lambda = B^\top B`, the posterior
    covariance and the matrix that takes the information to the posterior mean are

    .. math::

        \Sigma = \big( \hat{\Sigma}^{-1} + \Lambda \big)^{-1}, \qquad
        K = \Sigma B^\top = P V \operatorname{diag}\big( s t^2 \big) U^\top,

    with the singular value decomposition :math:`F = B P = U \operatorname{diag}(s)
    V^\top`, which keeps :math:`\min(r, m)` singular values for :math:`B` of :math:`r`
    rows and :math:`P` of :math:`m` columns, and :math:`t = (1 + s^2)^{-1/2}`. The
    information :math:`\nu = B^\top z` moves the mean by :math:`\Sigma \nu = K z`. The
    square root of :math:`\Sigma` is that of the Joseph form,

    .. math::

        \Sigma = (I - K B)\, \hat{\Sigma}\, (I - K B)^\top + K K^\top
            = \begin{bmatrix} P - K F & K \end{bmatrix}
              \begin{bmatrix} P - K F & K \end{bmatrix}^\top,

    the sum of two positive semidefinite terms. The form
    :math:`\hat{\Sigma} - K B \hat{\Sigma}` gives the same matrix as a difference, whose
    diagonal loses the variance of a node that the evidence determines to rounding.
    The cost is :math:`O(n m r)` operations, for :math:`n` nodes.

    Parameters
    ----------
    prior_root :
        :math:`P`, a square root of the predicted covariance, shape ``(n, m)``.
    evidence_root :
        :math:`B`, a square root of the evidence, shape ``(r, n)``.

    Returns
    -------
    tuple
        The square root of :math:`\Sigma`, shape ``(n, m + r)``, and :math:`K`, shape
        ``(n, r)``.
    """
    crossing = evidence_root @ prior_root
    u, s, vt = jnp.linalg.svd(crossing, full_matrices=False)
    shrink = 1.0 / jnp.hypot(1.0, s)
    gain = ((prior_root @ vt.T) * (s * shrink**2)) @ u.T
    return jnp.hstack([prior_root - gain @ crossing, gain]), gain


def covariance_posterior_update(
    layer: LayerState,
    weights: Array,
    coupling_fn: Callable,
    message: tuple[Array, Array],
    coupling_moments: str = "taylor",
    max_posterior_precision: float = 1e10,
) -> tuple[LayerState, tuple[Array, Array]]:
    r"""Update the value-level posterior of a layer from the message of its child.

    With :math:`(B, z)` the square roots that the layer receives
    (:func:`message_from_child`),

    .. math::

        \Sigma = (\hat{\Sigma}^{-1} + \Lambda)^{-1}, \qquad
        \mu - \hat{\mu} = \Sigma \nu = K z, \qquad K = \Sigma B^\top,

    with :math:`K` and the square root of :math:`\Sigma` from :func:`posterior_factor`,
    given :math:`\hat{L}` and :math:`B`. The posterior precision of a node is one over
    its entry on the diagonal of :math:`\Sigma`, the sum of the squares of its row of
    that square root.

    Parameters
    ----------
    layer :
        State of the layer after its prediction, with ``expected_covariance_root``
        holding :math:`\hat{L}`.
    weights :
        Weight matrix connecting the layer below to this layer, as in
        :func:`message_from_child`.
    coupling_fn :
        Coupling function of the layer.
    message :
        The message of the layer below, from :func:`message_to_parent`.
    coupling_moments :
        ``"taylor"`` (default) or ``"exact"``, as in the prediction of the layer below.
    max_posterior_precision :
        Upper bound applied to the posterior precision. Default ``1e10``.

    Returns
    -------
    tuple
        The state of the layer with ``mean``, ``precision`` and the information vector
        :math:`\nu` (``routed_error``) set, and the pair :math:`(B, z)`, which
        :func:`message_to_parent` reads.
    """
    evidence_root, information_root = message_from_child(
        layer, weights, coupling_fn, message, coupling_moments
    )
    factor = layer.expected_covariance_root
    assert factor is not None
    root, gain = posterior_factor(factor, evidence_root)
    layer = dataclasses.replace(
        layer,
        mean=layer.expected_mean + gain @ information_root,
        precision=jnp.clip(
            1.0 / jnp.sum(root**2, axis=1),
            layer.expected_precision,
            max_posterior_precision,
        ),
        routed_error=evidence_root.T @ information_root,
    )
    return layer, (evidence_root, information_root)


def message_to_parent(
    layer: LayerState,
    received: tuple[Array, Array],
    max_posterior_precision: float = 1e10,
) -> tuple[LayerState, tuple[Array, Array]]:
    r"""Send the prediction error of a layer to the layer above it.

    The message is the evidence and the information about the prediction of the layer.
    With the singular value decomposition :math:`B_a \bar{P}_a^{-1/2} = U
    \operatorname{diag}(s) V^\top` and :math:`t = (1 + s^2)^{-1/2}`, the square roots

    .. math::

        B'_a = \operatorname{diag}(s t)\, V^\top \bar{P}_a^{1/2}, \qquad
        z'_a = \operatorname{diag}(t)\, U^\top z_a,

    give :math:`B'^\top_a B'_a = G_a \Lambda_a` and :math:`B'^\top_a z'_a = G_a \nu_a`,
    with :math:`G_a = \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1}`. The same decomposition
    gives the posterior covariance of the layer given the activations of its value
    parents,

    .. math::

        (\bar{P}_a + \Lambda_a)^{-1} = \bar{P}_a^{-1/2} V \operatorname{diag}(t^2)
            V^\top \bar{P}_a^{-1/2},

    with :math:`V` square and :math:`t = 1` for the directions without evidence.

    Under a weight belief, :math:`\bar{P}_a^{-1}` holds the variance :math:`V^{\alpha}_a`
    of the incoming weights (``residual_variance``), which the next prediction adds
    afresh. The precision that the layer carries is then the one given the weights as
    well, one over the diagonal of :math:`(\bar{P}'_a + \Lambda_a)^{-1}` with
    :math:`\bar{P}'^{-1}_a = \bar{P}_a^{-1} - \operatorname{diag}(V^{\alpha}_a)`, from the
    square root that :func:`posterior_factor` gives for :math:`\bar{P}'^{-1/2}_a` and
    :math:`B_a`. The message keeps :math:`\bar{P}_a`, since the weights that take it to
    the layer above are uncertain.

    Parameters
    ----------
    layer :
        State of the layer, whose ``conditional_expected_precision`` is the diagonal of
        :math:`\bar{P}_a`.
    received :
        The pair :math:`(B_a, z_a)` that the layer received, from
        :func:`covariance_posterior_update`, of shapes ``(n_rows, n_a)`` and
        ``(n_rows,)``.
    max_posterior_precision :
        Upper bound applied to the posterior precision. Default ``1e10``.

    Returns
    -------
    tuple
        The state of the layer with ``conditional_precision`` set to one over the
        diagonal of :math:`(\bar{P}_a + \Lambda_a)^{-1}` (:math:`\bar{P}'_a` in place of
        :math:`\bar{P}_a` under a weight belief), and the message
        :math:`(B'_a, z'_a)`, with ``min(n_rows, n_a)`` rows.
    """
    evidence_root, information_root = received
    conditional = layer.conditional_expected_precision
    scale = jnp.sqrt(conditional)
    u, s, vt = jnp.linalg.svd(evidence_root / scale, full_matrices=True)
    n_kept = s.shape[0]
    shrink = 1.0 / jnp.hypot(1.0, s)
    if layer.residual_variance is None:
        carried = conditional
        all_shrink = jnp.ones(vt.shape[0], dtype=s.dtype).at[:n_kept].set(shrink)
        relative_variance = jnp.sum((all_shrink[:, None] * vt) ** 2, axis=0)
    else:
        # Without the variance of the weights, which the next prediction adds afresh.
        carried = 1.0 / jnp.maximum(
            1.0 / conditional - layer.residual_variance, 1.0 / max_posterior_precision
        )
        root, _ = posterior_factor(jnp.diag(1.0 / jnp.sqrt(carried)), evidence_root)
        relative_variance = carried * jnp.sum(root**2, axis=1)
    layer = dataclasses.replace(
        layer,
        conditional_precision=jnp.clip(
            carried / relative_variance, carried, max_posterior_precision
        ),
    )
    return layer, (
        (s * shrink)[:, None] * (vt[:n_kept] * scale),
        shrink * (u[:, :n_kept].T @ information_root),
    )
