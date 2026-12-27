# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>
# Author: Aleksandrs Baskakovs <aleks@cas.au.dk>

"""Weight learning for deep predictive coding networks.

Each ``learning_kind`` of :class:`pyhgf.model.DeepNetwork` is implemented in one
submodule, which holds the rule's equations and the step that applies them to every
weight matrix of a network:

- :mod:`~pyhgf.updates.vectorised.learning.factors`: the rank-one gradient factors of
  ``"standard"`` and ``"precision_weighted"``.
- :mod:`~pyhgf.updates.vectorised.learning.variational`: the ``"variational"``
  gradient of ``"kronecker"``.
- :mod:`~pyhgf.updates.vectorised.learning.backprop`: the ``"backprop"`` gradient of
  ``"kronecker"``.
- :mod:`~pyhgf.updates.vectorised.learning.synaptic_uncertainty`: the weight-belief rule
  of ``"synaptic_uncertainty"``.
- :mod:`~pyhgf.updates.vectorised.learning.kronecker`: the Kronecker-factored weight
  belief of ``"kronecker"``.
- :mod:`~pyhgf.updates.vectorised.learning.kalman`: the Kalman weight belief of
  ``"kalman"``.
- :mod:`~pyhgf.updates.vectorised.learning.optimiser`: the optax step of the two
  gradient kinds.
- :mod:`~pyhgf.updates.vectorised.learning.covariance`: what the three weight beliefs
  read in a network with ``layer_covariance``.

The gradient kinds (``"standard"`` and ``"precision_weighted"``) hand a descent gradient
to an optax optimiser. The weight-belief kinds (``"synaptic_uncertainty"``,
``"kronecker"`` and ``"kalman"``) carry a precision for the weights and take their own
step; ``"kronecker"`` can also descend the ``"variational"`` or the ``"backprop"``
gradient, and ``"synaptic_uncertainty"`` and ``"kalman"`` read their own gradient from
the layers. Every public name of the submodules is importable from this package.
"""

from pyhgf.updates.vectorised.learning.backprop import (
    BACKPROP_KIND,
    vectorised_backprop_gradient,
)
from pyhgf.updates.vectorised.learning.covariance import (
    covariance_variational_vectors,
    covariance_weight_vectors,
)
from pyhgf.updates.vectorised.learning.factors import (
    SEPARABLE_KINDS,
    learning_weights_vectorised,
)
from pyhgf.updates.vectorised.learning.kalman import (
    KALMAN_CURVATURES,
    KALMAN_DEFAULTS,
    KALMAN_KIND,
    KalmanSettings,
    kalman_increment_vectors,
    kalman_projection,
    resolve_kalman_settings,
    vectorised_kalman_update,
)
from pyhgf.updates.vectorised.learning.kronecker import (
    KRONECKER_DEFAULTS,
    KRONECKER_GRADIENTS,
    KRONECKER_KIND,
    KroneckerSettings,
    kronecker_direction,
    kronecker_factor_update,
    kronecker_increment_vectors,
    kronecker_mass_update,
    kronecker_slow_mean_update,
    kronecker_step_scale,
    resolve_kronecker_settings,
    vectorised_kronecker_update,
)
from pyhgf.updates.vectorised.learning.synaptic_uncertainty import (
    SYNAPTIC_UNCERTAINTY_DEFAULTS,
    SynapticUncertaintySettings,
    resolve_synaptic_uncertainty_settings,
    synaptic_uncertainty_precision_gradients,
    synaptic_uncertainty_vectors,
    vectorised_synaptic_uncertainty_update,
)
from pyhgf.updates.vectorised.learning.variational import (
    VARIATIONAL_KIND,
    factorised_posterior_precisions,
    relaxed_effective_precision,
    variational_gradient_vectors,
    vectorised_variational_gradient,
)

__all__ = [
    "BACKPROP_KIND",
    "KALMAN_CURVATURES",
    "KALMAN_DEFAULTS",
    "KALMAN_KIND",
    "KRONECKER_DEFAULTS",
    "KRONECKER_GRADIENTS",
    "KRONECKER_KIND",
    "KalmanSettings",
    "KroneckerSettings",
    "SEPARABLE_KINDS",
    "SYNAPTIC_UNCERTAINTY_DEFAULTS",
    "SynapticUncertaintySettings",
    "VARIATIONAL_KIND",
    "covariance_variational_vectors",
    "covariance_weight_vectors",
    "factorised_posterior_precisions",
    "kalman_increment_vectors",
    "kalman_projection",
    "kronecker_direction",
    "kronecker_factor_update",
    "kronecker_increment_vectors",
    "kronecker_mass_update",
    "kronecker_slow_mean_update",
    "kronecker_step_scale",
    "learning_weights_vectorised",
    "relaxed_effective_precision",
    "resolve_kalman_settings",
    "resolve_kronecker_settings",
    "resolve_synaptic_uncertainty_settings",
    "synaptic_uncertainty_precision_gradients",
    "synaptic_uncertainty_vectors",
    "variational_gradient_vectors",
    "vectorised_backprop_gradient",
    "vectorised_kalman_update",
    "vectorised_kronecker_update",
    "vectorised_synaptic_uncertainty_update",
    "vectorised_variational_gradient",
]
