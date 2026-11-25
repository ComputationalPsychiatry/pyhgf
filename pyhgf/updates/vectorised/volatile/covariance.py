# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

r"""Relaxed updates of volatile layers with a covariance matrix per layer.

These kernels hold the matrix form of the relaxed prediction and posterior updates,
used by :class:`pyhgf.model.DeepNetwork` with ``layer_covariance=True``. The units of a
layer share their value parents and their children, so their beliefs are correlated;
the diagonal updates treat them as independent. Here every layer carries a full
covariance within one sample.

Each layer :math:`a` is predicted from the layer :math:`b` above it, linearised at the
expected means of :math:`b`: :math:`x_a = W g(x_b) + c + \varepsilon_a`, with
:math:`\varepsilon_a \sim \mathcal{N}(0, \bar{P}_a^{-1})` and :math:`\bar{P}_a` the
diagonal matrix of conditional expected precisions. With
:math:`J_a = W \operatorname{diag}(g'(\hat{\mu}_b))`, the predicted covariance is

.. math::

    \hat{\Sigma}_a = \bar{P}_a^{-1} + J_a \hat{\Sigma}_b J_a^\top,

the matrix form of the feedforward uncertainty of the diagonal updates. The update
travels bottom up as an evidence matrix :math:`\Lambda_a` and an information vector
:math:`\nu_a`, both about the deviation :math:`x_a - \hat{\mu}_a`. The relaxed factor of
the diagonal updates, :math:`\bar{\pi}_a \pi^y_a / (\bar{\pi}_a + \pi^y_a)`, becomes the
matrix

.. math::

    M_a = \Lambda_a - \Lambda_a (\bar{P}_a + \Lambda_a)^{-1} \Lambda_a,

and the message to the layer above is :math:`\Lambda_b = J_a^\top M_a J_a`,
:math:`\nu_b = J_a^\top \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1} \nu_a`. The posterior of a
layer is :math:`\Sigma_b = (\hat{\Sigma}_b^{-1} + \Lambda_b)^{-1}` with mean
:math:`\hat{\mu}_b + \Sigma_b \nu_b`. For a network of linear layers this is exact
Gaussian inference given the input and the observations; with one unit per layer it is
the diagonal relaxed update. As in the diagonal precision update, the second-order term,
proportional to :math:`g''`, is left out.

The kernels compute these quantities from square roots: a factor :math:`\hat{L}_a` with
:math:`\hat{\Sigma}_a = \hat{L}_a \hat{L}_a^\top`, and the pair :math:`(B_a, z_a)` with
:math:`\Lambda_a = B_a^\top B_a` and :math:`\nu_a = B_a^\top z_a`, one row per observed
unit. The equations above subtract matrices that become equal to rounding when the
evidence is large against the predicted precision of the layer, or when a layer has
units that the observations do not determine. The square roots involve no such
difference, and the ratio of their largest to their smallest singular value is the
square root of that of the matrices.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


def predicted_factor(
    conditional_precision: Array, jacobian: Array, parent_factor: Array
) -> Array:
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
    jacobian :
        :math:`J_a = W \operatorname{diag}(g'(\hat{\mu}_b))`, shape ``(n_a, n_b)``.
    parent_factor :
        The square root :math:`\hat{L}_b` of the predicted covariance of the parent
        layer, shape ``(n_b, n_b)``.

    Returns
    -------
    Array
        The square root of the predicted covariance, shape ``(n_a, n_a)``.
    """
    stacked = jnp.vstack([
        (jacobian @ parent_factor).T,
        jnp.diag(1.0 / jnp.sqrt(conditional_precision)),
    ])
    return jnp.linalg.qr(stacked, mode="r").T


def posterior_covariance(
    factor: Array, evidence_root: Array, information_root: Array
) -> tuple[Array, Array]:
    r"""Posterior covariance and mean deviation of a layer given the evidence from below.

    With the QR decomposition of :math:`B \hat{L}` stacked on the identity,
    :math:`Q_1 R = B \hat{L}` and :math:`R^\top R = I + \hat{L}^\top \Lambda \hat{L}`,

    .. math::

        \Sigma = (\hat{\Sigma}^{-1} + \Lambda)^{-1} = (\hat{L} R^{-1})
            (\hat{L} R^{-1})^\top, \qquad
        \mu - \hat{\mu} = \Sigma \nu = \hat{L} R^{-1} Q_1^\top z.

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
        The posterior covariance, shape ``(n, n)``, and the deviation of the posterior
        mean from the expected mean, shape ``(n,)``.
    """
    n_rows, n = evidence_root.shape
    q, r = jnp.linalg.qr(
        jnp.vstack([evidence_root @ factor, jnp.eye(n, dtype=factor.dtype)])
    )
    root = solve_triangular(r, factor.T, trans="T").T
    return root @ root.T, root @ (q[:n_rows].T @ information_root)


def message_to_parent(
    conditional_precision: Array,
    evidence_root: Array,
    information_root: Array,
    jacobian: Array,
) -> tuple[Array, Array, Array]:
    r"""Message of a layer to the layer above, and its precision given that layer.

    With the singular value decomposition :math:`B_a \bar{P}_a^{-1/2} = U
    \operatorname{diag}(s) V^\top` and :math:`c = (1 + s^2)^{-1/2}`, the message is

    .. math::

        B_b = \operatorname{diag}(s c)\, V^\top \bar{P}_a^{1/2} J_a, \qquad
        z_b = \operatorname{diag}(c)\, U^\top z_a,

    for which :math:`B_b^\top B_b = J_a^\top M_a J_a` and :math:`B_b^\top z_b = J_a^\top
    \bar{P}_a (\bar{P}_a + \Lambda_a)^{-1} \nu_a`. The same decomposition gives the
    posterior covariance of the layer given the states of its value parents,

    .. math::

        (\bar{P}_a + \Lambda_a)^{-1} = \bar{P}_a^{-1/2} V \operatorname{diag}(c^2)
            V^\top \bar{P}_a^{-1/2},

    with :math:`V` square and :math:`c = 1` for the directions without evidence.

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
    jacobian :
        :math:`J_a`, shape ``(n_a, n_b)``.

    Returns
    -------
    tuple
        :math:`B_b` and :math:`z_b` of the layer above, with ``min(n_rows, n_a)`` rows,
        and the posterior precision of each node given the states of the value parents,
        one over the diagonal of :math:`(\bar{P}_a + \Lambda_a)^{-1}`, shape ``(n_a,)``.
    """
    scale = jnp.sqrt(conditional_precision)
    u, s, vt = jnp.linalg.svd(evidence_root / scale, full_matrices=True)
    n_kept = s.shape[0]
    shrink = 1.0 / jnp.hypot(1.0, s)
    evidence_root_above = (s * shrink)[:, None] * ((vt[:n_kept] * scale) @ jacobian)
    information_root_above = shrink * (u[:, :n_kept].T @ information_root)
    all_shrink = jnp.ones(vt.shape[0], dtype=s.dtype).at[:n_kept].set(shrink)
    relative_variance = jnp.sum((all_shrink[:, None] * vt) ** 2, axis=0)
    return (
        evidence_root_above,
        information_root_above,
        conditional_precision / relative_variance,
    )
