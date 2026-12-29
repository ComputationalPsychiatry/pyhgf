# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

r"""What a sample says about the weights, with a covariance matrix per layer.

In a network with ``layer_covariance`` (:class:`pyhgf.model.DeepNetwork`), the units of a
layer are correlated, and the evidence that a layer receives is a matrix
:math:`\Lambda_a` (:mod:`pyhgf.updates.vectorised.volatile.covariance`). The precision
of a unit does not separate this evidence from what the other units of the layer reveal
about it, so the learning kinds that read the evidence of the units
(``"synaptic_uncertainty"``, ``"kronecker"`` and ``"kalman"``) take it from the messages
of the update instead.

:func:`covariance_weight_vectors` reads every weight matrix of a network, and
:func:`covariance_variational_vectors` gives the variational gradient. With one unit per
layer, they give the vectors that the same learning kinds read without
``layer_covariance``.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from pyhgf.coupling import Coupling
from pyhgf.typing.vectorised import LayerStack, VectorisedNetwork
from pyhgf.updates.vectorised.elements import _volatile_coupling_moments
from pyhgf.updates.vectorised.volatile.covariance import (
    message_from_child,
    message_to_parent,
    propagated_root,
)


def covariance_weight_vectors(
    network: VectorisedNetwork, beliefs: str = "predicted"
) -> tuple:
    r"""Return what one sample says about every weight matrix of a network.

    Must run after the update sweep of a network with ``layer_covariance``. The weights
    :math:`W` predict the layer :math:`a` from the coupled activations
    :math:`g(x_b)` of the layer :math:`b` above it. The layer :math:`a` passes on the
    evidence and the information about its prediction as the square roots
    :math:`(B'_a, z'_a)` of
    :func:`~pyhgf.updates.vectorised.volatile.covariance.message_to_parent`, with

    .. math::

        M_a = B'^\top_a B'_a = \big( \bar{P}_a^{-1} + \Lambda_a^{-1} \big)^{-1},

    the precision that the data below the layer give its prediction when the activations
    of its value parents are known. For the observed layer, :math:`M_a = \bar{P}_a`.
    The messages are formed again here, on a pass that reads the layers and writes
    nothing.

    **At the predicted beliefs.** The value parents are not known when the prediction is
    made, and the covariance that they propagate,
    :math:`C_a C_a^\top = W (A_b \hat{\Sigma}_b A_b + R_b) W^\top`, stands between the
    prediction and the data as well. The sample constrains the prediction
    :math:`W \hat{h}`, with :math:`\hat{h}` the coupled activations that the prediction
    sweep read, with the precision matrix and the precision-weighted prediction error

    .. math::

        S_a = \big( M_a^{-1} + C_a C_a^\top \big)^{-1}
            = \big( \hat{\Sigma}_a + \Lambda_a^{-1} \big)^{-1},
        \qquad
        e_a = \big( I + \Lambda_a \hat{\Sigma}_a \big)^{-1} \nu_a.

    The gradient of the sample for the weights is :math:`e_a \hat{h}^\top` and its
    curvature :math:`S_a \otimes \hat{h} \hat{h}^\top`. For a network of linear layers,
    these are the derivative through the predicted mean, and the Fisher information of
    the predicted mean, of the density of the observations given the predictors. With
    the QR decomposition of :math:`(B'_a C_a)^\top` stacked on the identity, whose
    triangular factor satisfies :math:`T^\top T = I + B'_a C_a C_a^\top B'^\top_a`, the
    square root of :math:`S_a` is :math:`T^{-\top} B'_a`, and
    :math:`e_a = (T^{-\top} B'_a)^\top T^{-\top} z'_a`.

    **At the posterior beliefs.** The value parents carry the belief that the update
    sweep left, of mean :math:`\mu_b` and covariance :math:`\Sigma_b`. With
    :math:`\bar{g}` the posterior mean of their coupled activations and :math:`V_b` its
    covariance, the expected energy of the sample has the derivatives

    .. math::

        -\frac{\partial I}{\partial W} = u_a\, \bar{g}^\top - M_a W V_b,
        \qquad
        \frac{\partial^2 I}{\partial W^2} = M_a \otimes
            \big( \bar{g} \bar{g}^\top + V_b \big),
        \qquad
        u_a = B'^\top_a \big( z'_a - B'_a W (\bar{g} - \hat{h}) \big).

    For a network of linear layers whose input layer is known, the first one is the
    gradient of the logarithm of the density of the observations given the predictors,
    through the predicted mean and the predicted covariance. The input layer is clamped
    to the predictors, so its activations have no covariance.

    With ``coupling_moments="taylor"``, the coupling function is expanded at the
    posterior mean: :math:`\bar{g} = g(\mu_b)` and :math:`V_b = A_b \Sigma_b A_b`, with
    :math:`A_b` the diagonal matrix of :math:`g'(\mu_b)`. With
    ``coupling_moments="exact"``, the activations are the linear function of
    :math:`x_b` that the sweeps read, together with its residual :math:`e_b`
    (:mod:`pyhgf.updates.vectorised.volatile.covariance`). The observations inform both,
    so the activations have the predicted covariance :math:`C_b = A_b \hat{\Sigma}_b A_b
    + R_b` and the posterior

    .. math::

        V_b = \big( C_b^{-1} + W^\top M_a W \big)^{-1}, \qquad
        \bar{g} = \hat{h} + V_b W^\top B'^\top_a z'_a.

    The derivative for :math:`W` is then the gradient of the logarithm of the density of
    the observations given the predictors under the linear functions of the sweeps, held
    fixed. Its mean is zero at the weights that generate the observations in a network
    with one hidden layer, where the predicted mean and covariance of the observations
    are exact. The moments of :math:`g` under the posterior belief of :math:`x_b` alone
    would take :math:`R_b` afresh, as if the observations had not informed the residual.
    With the QR decomposition :math:`Q_1 T = B'_a W P`, stacked on the identity, for
    :math:`P = [A_b \hat{L}_b \;\; R_b^{1/2}]`, the square root of :math:`V_b` is
    :math:`P T^{-1}` and :math:`\bar{g} = \hat{h} + P T^{-1} Q_1^\top z'_a`.

    Non-finite entries are set to zero.

    Parameters
    ----------
    network :
        The network after the update sweep on one sample.
    beliefs :
        ``"predicted"`` (default) or ``"posterior"``: the beliefs of the value parents
        that the sample is read at.

    Returns
    -------
    tuple
        One entry per element, ``None`` for the bottom element. At the predicted beliefs,
        ``(e, root, h)``: :math:`e_a`, shape ``(n_child,)``, the square root of
        :math:`S_a`, shape ``(n_rows, n_child)`` with one row per observed unit at most,
        and :math:`\hat{h}`, of the length of a row of ``weights_mean``. At the posterior
        beliefs, ``(u, root, g, covariance)``: :math:`u_a`, the square root
        :math:`B'_a` of :math:`M_a`, :math:`\bar{g}` and :math:`V_b`, a square matrix.
        The constant input has an activation of one and no covariance. A ``LayerStack``
        carries a leading slice axis on every array.
    """
    elements = network.layers
    top = len(elements) - 1
    coupling_moments = _volatile_coupling_moments(network)

    def matrix_vectors(parent, state, weights, message, is_top):
        # The vectors of one weight matrix, and the message that its parents receive.
        # ``state`` and ``weights`` are those of one layer, the element ``parent`` gives
        # what its layers share.
        evidence_root, information_root = message
        coupling = Coupling.from_callable(parent.coupling_fn)
        predicted, slope, residual = coupling.linearise(
            state.expected_mean, 1.0 / state.expected_precision, coupling_moments
        )
        n_parents = predicted.shape[0]
        matrix = weights[:, :n_parents]
        received = message_from_child(
            state, weights, parent.coupling_fn, message, coupling_moments
        )
        if beliefs == "predicted":
            crossing = evidence_root @ propagated_root(
                state, matrix, slope, residual if coupling_moments == "exact" else None
            )
            identity = jnp.eye(crossing.shape[0], dtype=crossing.dtype)
            triangular = jnp.linalg.qr(jnp.vstack([crossing.T, identity]), mode="r")
            root = solve_triangular(triangular, evidence_root, trans="T")
            error = root.T @ solve_triangular(triangular, information_root, trans="T")
            vectors = (error, root, predicted)
        else:
            if is_top:
                activation, _, _ = coupling.linearise(
                    state.mean, jnp.zeros_like(state.mean), coupling_moments
                )
                covariance = jnp.zeros((n_parents, n_parents), activation.dtype)
            elif coupling_moments == "exact":
                # The posterior of the activations, from their predicted covariance and
                # the evidence about the prediction of the layer below.
                predicted_root = jnp.hstack([
                    slope[:, None] * state.expected_covariance_root,
                    jnp.diag(jnp.sqrt(residual)),
                ])
                crossing = evidence_root @ (matrix @ predicted_root)
                n_rows, n_columns = crossing.shape
                identity = jnp.eye(n_columns, dtype=crossing.dtype)
                q, triangular = jnp.linalg.qr(jnp.vstack([crossing, identity]))
                activation_root = solve_triangular(
                    triangular, predicted_root.T, trans="T"
                ).T
                activation = predicted + activation_root @ (
                    q[:n_rows].T @ information_root
                )
                covariance = activation_root @ activation_root.T
            else:
                # Square root of the posterior covariance, as in the posterior update.
                factor = state.expected_covariance_root
                identity = jnp.eye(n_parents, dtype=factor.dtype)
                triangular = jnp.linalg.qr(
                    jnp.vstack([received[0] @ factor, identity]), mode="r"
                )
                posterior_root = solve_triangular(triangular, factor.T, trans="T").T
                activation, slope, _ = coupling.linearise(
                    state.mean, jnp.sum(posterior_root**2, axis=1), coupling_moments
                )
                activation_root = slope[:, None] * posterior_root
                covariance = activation_root @ activation_root.T
            shift = matrix @ (activation - predicted)
            error = evidence_root.T @ (information_root - evidence_root @ shift)
            vectors = (error, evidence_root, activation, covariance)
        if parent.add_constant_input:
            vectors = (*vectors[:2], jnp.append(vectors[2], 1.0)) + tuple(
                jnp.pad(covariance, (0, 1)) for covariance in vectors[3:]
            )
        return tuple(jnp.where(jnp.isfinite(a), a, 0.0) for a in vectors), received

    # The observed layer is known: the evidence about its prediction is the precision of
    # the observation noise.
    observed = elements[0].state
    scale = jnp.sqrt(observed.conditional_expected_precision)
    message = (jnp.diag(scale), scale * observed.value_prediction_error)
    out: list = [None]
    for i in range(1, len(elements)):
        parent = elements[i]
        if not isinstance(parent, LayerStack):
            vectors, received = matrix_vectors(
                parent, parent.state, parent.weights_mean, message, i == top
            )
            if i < top:
                _, message = message_to_parent(
                    parent.state, received, network.max_posterior_precision
                )
            out.append(vectors)
            continue

        # Every slice receives as many rows as the slice below it, since a stack is as
        # wide as the layer below it.
        def slice_vectors(message, slice_view, parent=parent):
            state, weights = slice_view
            vectors, received = matrix_vectors(parent, state, weights, message, False)
            _, message = message_to_parent(
                state, received, network.max_posterior_precision
            )
            return message, vectors

        message, vectors = jax.lax.scan(
            slice_vectors, message, (parent.state, parent.weights_mean)
        )
        out.append(vectors)
    return tuple(out)


def covariance_variational_vectors(
    network: VectorisedNetwork, posterior_vectors: Optional[tuple] = None
) -> tuple:
    r"""Return the factors of the variational gradient, with a covariance per layer.

    The descent gradient of a weight matrix under the posterior of the beliefs is

    .. math::

        -\big( u_a\, \bar{g}^\top - M_a W V_b \big)
            = -\big( u_a\, \bar{g}^\top - B'^\top_a K_a \big),
        \qquad K_a = B'_a W V_b,

    with the terms of :func:`covariance_weight_vectors` at the posterior beliefs. It is
    the matrix form of
    :func:`~pyhgf.updates.vectorised.learning.variational.vectorised_variational_gradient`,
    with the posterior covariance of the value parents in place of one variance per unit.
    :math:`B'_a` and :math:`K_a` have one row per observed unit at most, so the mean of
    the gradient over a batch is formed without a matrix of the size of the weights per
    sample.

    Parameters
    ----------
    network :
        The network after the update sweep on one sample.
    posterior_vectors :
        The result of :func:`covariance_weight_vectors` on this network at the
        posterior beliefs, for a caller that also reads it for something else.
        ``None`` (default) computes it here.

    Returns
    -------
    tuple
        One ``(u, g, root, projected)`` per element, ``None`` for the bottom element:
        :math:`u_a`, :math:`\bar{g}`, :math:`B'_a`, shape ``(n_rows, n_child)``, and
        :math:`K_a`, shape ``(n_rows, n_in)``. A ``LayerStack`` carries a leading slice
        axis on every array.
    """
    if posterior_vectors is None:
        posterior_vectors = covariance_weight_vectors(network, "posterior")
    factors: list = [None]
    for element, vectors in zip(network.layers[1:], posterior_vectors[1:], strict=True):
        error, root, activation, covariance = vectors
        projected = jnp.matmul(jnp.matmul(root, element.weights_mean), covariance)
        factors.append((error, activation, root, projected))
    return tuple(factors)
