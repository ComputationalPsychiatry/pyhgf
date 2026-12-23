# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

r"""Relaxed updates of volatile layers with a covariance matrix per layer.

These kernels hold the matrix form of the relaxed prediction and posterior updates,
used by :class:`pyhgf.model.DeepNetwork` with ``layer_covariance=True``. The nodes of a
layer share their value parents and their value children, so their beliefs are
correlated; the diagonal updates treat them as independent. Here every layer carries a
full covariance within one sample.

Each layer :math:`a` is predicted from the layer :math:`b` above it, with the coupling
function linearised at the expected means of :math:`b`: :math:`x_a \mid x_b \sim
\mathcal{N}(W g(x_b), \bar{P}_a^{-1})`, with :math:`\bar{P}_a` the diagonal matrix of
the conditional expected precisions of :math:`a`. With
:math:`J_a = W \operatorname{diag}(g'(\hat{\mu}_b))`, the predicted covariance is

.. math::

    \hat{\Sigma}_a = \bar{P}_a^{-1} + J_a \hat{\Sigma}_b J_a^\top,

the matrix form of the feedforward uncertainty of the diagonal updates. The update
travels bottom up as an evidence matrix :math:`\Lambda_a` and an information vector
:math:`\nu_a`, both about the deviation :math:`x_a - \hat{\mu}_a`. A layer passes them
on through one matrix,

.. math::

    G_a = \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1}, \qquad
    \Lambda_b = J_a^\top G_a \Lambda_a J_a, \qquad
    \nu_b = J_a^\top G_a \nu_a,

the matrix form of the factor :math:`\bar{\pi}_a / (\bar{\pi}_a + \pi_y)` of the
diagonal updates: :math:`G_a \Lambda_a` and :math:`G_a \nu_a` are the evidence and the
information about the prediction :math:`W g(x_b)` of the layer, and :math:`J_a` takes
them to the layer above. The observed layer :math:`o` is known, so that the layer above
it receives :math:`J_o^\top \bar{P}_o J_o` and :math:`J_o^\top \bar{P}_o (y -
\hat{\mu}_o)`. The posterior of a layer is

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
roots keep them.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


def predicted_factor(conditional_precision: Array, propagated_root: Array) -> Array:
    r"""Square root of the predicted covariance of a layer.

    Returns the lower triangular :math:`\hat{L}_a` such that

    .. math::

        \hat{L}_a \hat{L}_a^\top = \hat{\Sigma}_a
            = \bar{P}_a^{-1} + J_a \hat{L}_b \hat{L}_b^\top J_a^\top,

    from the QR decomposition of :math:`J_a \hat{L}_b` and :math:`\bar{P}_a^{-1/2}`, both
    transposed and stacked.

    Parameters
    ----------
    conditional_precision :
        Conditional expected precision of each node of the layer, shape ``(n_a,)``.
    propagated_root :
        :math:`J_a \hat{L}_b`, the square root of the covariance that the parent layer
        propagates to the layer, shape ``(n_a, n_b)``, with
        :math:`J_a = W \operatorname{diag}(g'(\hat{\mu}_b))` and :math:`\hat{L}_b` the
        square root of the predicted covariance of the parent layer.

    Returns
    -------
    Array
        The square root of the predicted covariance, shape ``(n_a, n_a)``.
    """
    stacked = jnp.vstack([
        propagated_root.T,
        jnp.diag(1.0 / jnp.sqrt(conditional_precision)),
    ])
    return jnp.linalg.qr(stacked, mode="r").T


def posterior_variance(
    factor: Array, evidence_root: Array, information_root: Array
) -> tuple[Array, Array]:
    r"""Posterior variance and mean deviation of a layer given the evidence from below.

    With the QR decomposition of :math:`B \hat{L}` stacked on the identity,
    :math:`Q_1 R = B \hat{L}` and :math:`R^\top R = I + \hat{L}^\top \Lambda \hat{L}`,

    .. math::

        \Sigma = (\hat{\Sigma}^{-1} + \Lambda)^{-1} = (\hat{L} R^{-1})
            (\hat{L} R^{-1})^\top, \qquad
        \mu - \hat{\mu} = \Sigma \nu = \hat{L} R^{-1} Q_1^\top z.

    Only the diagonal of :math:`\Sigma` is returned: the sum of the squares of each row
    of :math:`\hat{L} R^{-1}`.

    Parameters
    ----------
    factor :
        Square root :math:`\hat{L}` of the predicted covariance, shape ``(n, n)``.
    evidence_root :
        :math:`B`, with :math:`\Lambda = B^\top B` the evidence matrix received from the
        layer below, shape ``(n_rows, n)``.
    information_root :
        :math:`z`, with :math:`\nu = B^\top z` the information vector received from the
        layer below, shape ``(n_rows,)``.

    Returns
    -------
    tuple
        The posterior variance of each node, the diagonal of :math:`\Sigma`, and the
        deviation of the posterior mean from the expected mean, both of shape ``(n,)``.
    """
    n_rows, n = evidence_root.shape
    q, r = jnp.linalg.qr(
        jnp.vstack([evidence_root @ factor, jnp.eye(n, dtype=factor.dtype)])
    )
    root = solve_triangular(r, factor.T, trans="T").T
    return jnp.sum(root**2, axis=1), root @ (q[:n_rows].T @ information_root)


def message_to_parent(
    conditional_precision: Array, evidence_root: Array, information_root: Array
) -> tuple[Array, Array, Array]:
    r"""Evidence about the prediction of a layer, and its precision given its parents.

    With the singular value decomposition :math:`B_a \bar{P}_a^{-1/2} = U
    \operatorname{diag}(s) V^\top` and :math:`t = (1 + s^2)^{-1/2}`, the square roots

    .. math::

        B'_a = \operatorname{diag}(s t)\, V^\top \bar{P}_a^{1/2}, \qquad
        z'_a = \operatorname{diag}(t)\, U^\top z_a,

    give :math:`B'^\top_a B'_a = G_a \Lambda_a` and :math:`B'^\top_a z'_a = G_a \nu_a`,
    with :math:`G_a = \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1}`. The layer above receives
    :math:`B_b = B'_a J_a` and :math:`z_b = z'_a`, with :math:`J_a` the Jacobian of the
    prediction of the layer. The same decomposition gives the posterior covariance of
    the layer given the states of its value parents,

    .. math::

        (\bar{P}_a + \Lambda_a)^{-1} = \bar{P}_a^{-1/2} V \operatorname{diag}(t^2)
            V^\top \bar{P}_a^{-1/2},

    with :math:`V` square and :math:`t = 1` for the directions without evidence.

    Parameters
    ----------
    conditional_precision :
        Conditional expected precision :math:`\bar{P}_a` of each node, shape
        ``(n_a,)``.
    evidence_root :
        :math:`B_a`, the square root of the evidence matrix the layer received from
        below, shape ``(n_rows, n_a)``.
    information_root :
        :math:`z_a`, shape ``(n_rows,)``.

    Returns
    -------
    tuple
        :math:`B'_a`, shape ``(min(n_rows, n_a), n_a)``, :math:`z'_a`, with as many
        entries as :math:`B'_a` has rows, and the posterior precision of each node given
        the states of the value parents, one over the diagonal of
        :math:`(\bar{P}_a + \Lambda_a)^{-1}`, shape ``(n_a,)``.
    """
    scale = jnp.sqrt(conditional_precision)
    u, s, vt = jnp.linalg.svd(evidence_root / scale, full_matrices=True)
    n_kept = s.shape[0]
    shrink = 1.0 / jnp.hypot(1.0, s)
    all_shrink = jnp.ones(vt.shape[0], dtype=s.dtype).at[:n_kept].set(shrink)
    relative_variance = jnp.sum((all_shrink[:, None] * vt) ** 2, axis=0)
    return (
        (s * shrink)[:, None] * (vt[:n_kept] * scale),
        shrink * (u[:, :n_kept].T @ information_root),
        conditional_precision / relative_variance,
    )
