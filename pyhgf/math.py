# Author: Nicolas Legrand <nicolas.legrand@cas.au.dk>

from typing import Union

import jax.numpy as jnp
from jax import Array, custom_jvp
from jax.nn import sigmoid
from jax.scipy.special import digamma, gammaln
from jax.typing import ArrayLike


class MultivariateNormal:
    """The multivariate normal as an exponential family distribution [1]_.

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Exponential_family
    """

    @staticmethod
    def sufficient_statistics_from_observations(x: ArrayLike) -> Array:
        """Compute the expected sufficient statistics from a single observation."""
        return jnp.hstack([x, jnp.outer(x, x)[jnp.tril_indices(x.shape[0])]])

    @staticmethod
    def sufficient_statistics_from_parameters(
        mean: ArrayLike, covariance: ArrayLike
    ) -> Array:
        """Compute the expected sufficient statistics from the distribution parameter.

        Parameters
        ----------
        mean :
            Mean of the Gaussian distribution.
        covariance :
            Variance of the Gaussian distribution.

        Returns
        -------
        xis :
            The sufficient statistics.
        """
        return jnp.append(
            mean,
            (covariance + jnp.outer(mean, mean))[jnp.tril_indices(covariance.shape[0])],
        )

    @staticmethod
    def base_measure(k: int) -> float:
        """Compute the base measures for the multivariate normal."""
        return (2 * jnp.pi) ** (-k / 2)

    @staticmethod
    def parameters_from_sufficient_statistics(
        xis: ArrayLike, dimension: int
    ) -> tuple[Array, Array]:
        """Compute the distribution parameters from the sufficient statistics.

        Parameters
        ----------
        xis :
            The sufficient statistics.
        dimension :
            The dimension of the multivariate normal distribution.

        Returns
        -------
        means, covariance :
            The parameters of the distribution (mean and covariance).
        """
        mean = xis[:dimension]
        covariance = jnp.zeros((dimension, dimension))
        covariance = covariance.at[jnp.tril_indices(dimension)].set(
            xis[dimension:] - jnp.outer(mean, mean)[jnp.tril_indices(dimension)]
        )
        covariance += covariance.T - jnp.diag(covariance.diagonal())

        return mean, covariance


class Normal:
    """The univariate normal as an exponential family distribution [1]_.

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Exponential_family
    """

    @staticmethod
    def sufficient_statistics_from_observations(x: ArrayLike) -> Array:
        """Compute the expected sufficient statistics from a single observation."""
        return jnp.array([x, x**2])

    @staticmethod
    def sufficient_statistics_from_parameters(
        mean: ArrayLike, variance: ArrayLike
    ) -> Array:
        """Compute the expected sufficient statistics from the distribution parameter.

        Parameters
        ----------
        mean :
            Mean of the Gaussian distribution.
        variance :
            Variance of the Gaussian distribution.

        Returns
        -------
        xis :
            The sufficient statistics.
        """
        return jnp.array([mean, mean**2 + variance])

    @staticmethod
    def base_measure() -> Array:
        """Compute the base measure of the univariate normal."""
        return 1 / (jnp.sqrt(2 * jnp.pi))

    @staticmethod
    def parameters_from_sufficient_statistics(xis: ArrayLike) -> tuple[Array, Array]:
        """Compute the distribution parameters from the sufficient statistics.

        Parameters
        ----------
        xis :
            The sufficient statistics.

        Returns
        -------
        mean, variance :
            The parameters of the distribution (mean and variance).
        """
        mean = xis[0]
        variance = xis[1] - (mean**2)

        return mean, variance


def gaussian_predictive_distribution(
    x: ArrayLike, xi: ArrayLike, nu: ArrayLike
) -> Array:
    r"""Density of the Gaussian-predictive distribution.

    This distribution is parametrised by hyperparameters from the exponential family as:

    .. math::

        \begin{cases}
            \mathcal{NP}(x, \xi, \nu) :=
            \sqrt{\frac{1}{\pi(\nu+1)(\xi_{x^2}-\xi_{x}^2)}}
            \frac{\Gamma(\frac{\nu+2}{2})}{\Gamma(\frac{\nu+1}{2})}
            \left( 1+\frac{(x-\xi_{x})^2}{(\nu+1)(\xi_{x^2}-\xi_x^2)} \right)
            ^{-\frac{\nu+2}{2}}
        \end{cases}

    See [1]_ for more details.

    Parameters
    ----------
    x :
        The point at which the density is evaluated.
    xi :
        Hyperparameter updated by the sufficient statistics of the observed variables.
    nu :
        Hyperparameter over the number of valid observations (pseudo-counts).

    Returns
    -------
    y :
        The probability density evaluated at *x*.

    References
    ----------
    .. [1] Mathys, C., & Weber, L. (2020). Hierarchical Gaussian filtering of sufficient
       statistic time series for active inference. In Communications in Computer and
       Information Science. Active Inference (pp. 52–58).
       doi:10.1007/978-3-030-64919-7_7
    """
    return (
        jnp.sqrt(1 / (jnp.pi * (nu + 1) * (xi[1] - xi[0] ** 2)))
        * jnp.exp(
            (gammaln((nu + 2) / 2) - gammaln((nu + 1) / 2))
        )  # use gammaln to avoid numerical overflow
        * (1 + ((x - xi[0]) ** 2) / ((nu + 1) * (xi[1] - xi[0] ** 2)))
        ** (-(nu + 2) / 2)
    )


def gaussian_density(x: ArrayLike, mean: ArrayLike, precision: ArrayLike) -> Array:
    r"""Gaussian density as defined by mean and precision.

    The density at :math:`x` of a Gaussian distribution with mean :math:`\mu` and
    precision :math:`\pi` is given by:

    .. math::

       \mathcal{N}(x \mid \mu, \pi^{-1}) =
       \frac{\sqrt{\pi}}{\sqrt{2 \pi}} \exp\left(-\frac{\pi}{2} (x - \mu)^2\right)

    where :math:`\pi` in :math:`\sqrt{2 \pi}` is the mathematical constant.

    Parameters
    ----------
    x :
        The point(s) at which the density is evaluated.
    mean :
        The mean of the Gaussian distribution.
    precision :
        The precision (inverse variance) of the Gaussian distribution.

    Returns
    -------
    density :
        The Gaussian density evaluated at `x`.
    """
    return (
        jnp.sqrt(precision)
        / jnp.sqrt(2 * jnp.pi)
        * jnp.exp(-precision / 2 * (x - mean) ** 2)
    )


def binary_surprise(
    x: ArrayLike,
    expected_mean: ArrayLike,
    clipping: bool = True,
) -> Array:
    r"""Surprise at a binary outcome.

    The surprise elicited by a binary observation :math:`x` under the expected
    probability :math:`\hat{\mu}` is given by:

    .. math::

       \begin{cases}
            -\log(\hat{\mu}),& \text{if } x=1\\
            -\log(1 - \hat{\mu}), & \text{if } x=0\\
        \end{cases}

    Parameters
    ----------
    x :
        The outcome.
    expected_mean :
        The mean of the Bernoulli distribution.
    clipping :
        If `True` (default), the expected mean is clipped in a reasonable range to
        avoid numerical instabilities.

    Returns
    -------
    surprise :
        The binary surprise.


    Examples
    --------
    >>> from pyhgf.math import binary_surprise
    >>> binary_surprise(x=1.0, expected_mean=0.7)
    Array(0.35667497, dtype=float32, weak_type=True)
    """
    if clipping:
        expected_mean = jnp.clip(expected_mean, 1e-6, 1 - 1e-6)

    return jnp.where(
        x, -jnp.log(expected_mean), -jnp.log(jnp.array(1.0) - expected_mean)
    )


def gaussian_surprise(
    x: ArrayLike,
    expected_mean: ArrayLike,
    expected_precision: ArrayLike,
) -> Array:
    r"""Surprise at an outcome under a Gaussian prediction.

    The surprise elicited by an observation :math:`x` under a Gaussian distribution
    with expected mean :math:`\hat{\mu}` and expected precision :math:`\hat{\pi}` is
    given by:

    .. math::

       \frac{1}{2} (\log(2 \pi) - \log(\hat{\pi}) + \hat{\pi}(x - \hat{\mu})^2)

    where :math:`\pi` is the mathematical constant.

    Parameters
    ----------
    x :
        The outcome.
    expected_mean :
        The expected mean of the Gaussian distribution.
    expected_precision :
        The expected precision of the Gaussian distribution.

    Returns
    -------
    surprise :
        The Gaussian surprise.

    Examples
    --------
    >>> from pyhgf.math import gaussian_surprise
    >>> gaussian_surprise(x=2.0, expected_mean=0.0, expected_precision=1.0)
    Array(2.9189386, dtype=float32, weak_type=True)
    """
    return jnp.array(0.5) * (
        jnp.log(jnp.array(2.0) * jnp.pi)
        - jnp.log(expected_precision)
        + expected_precision * jnp.square(jnp.subtract(x, expected_mean))
    )


def dirichlet_kullback_leibler(alpha_1: ArrayLike, alpha_2: ArrayLike) -> Array:
    r"""Compute the Kullback-Leibler divergence between two Dirichlet distributions.

    The Kullback-Leibler divergence from the distribution :math:`Q` to the distribution
    :math:`P`, two Dirichlet distributions parametrised by :math:`\alpha_2` and
    :math:`\alpha_1` (respectively) is given by the following equation:

    .. math::
       KL[P||Q] = \ln{\frac{\Gamma(\sum_{i=1}^k\alpha_{1i})}
         {\Gamma(\sum_{i=1}^k\alpha_{2i})}} +
         \sum_{i=1}^k \ln{\frac{\Gamma(\alpha_{2i})}{\Gamma(\alpha_{1i})}} +
         \sum_{i=1}^k(\alpha_{1i} -
         \alpha_{2i})\left[\psi(\alpha_{1i})-\psi(\sum_{i=1}^k\alpha_{1i})\right]

    The ratios of gamma functions are evaluated as differences of log-gamma functions,
    :math:`\ln\Gamma(a) - \ln\Gamma(b)`, which stay finite where :math:`\Gamma` itself
    overflows (arguments above about 35 in float32 and 171 in float64).

    See [1]_ and [2]_ for more details.

    Parameters
    ----------
    alpha_1 :
        The concentration parameters for the distribution :math:`P`.
    alpha_2 :
        The concentration parameters for the distribution :math:`Q`.

    Returns
    -------
    kl :
        The Kullback-Leibler divergence of distribution :math:`P` from distribution
        :math:`Q`.

    References
    ----------
    .. [1] https://statproofbook.github.io/P/dir-kl.html
    .. [2] Penny, William D. (2001): "KL-Divergences of Normal, Gamma, Dirichlet and
       Wishart densities" ; in: University College, London , p. 2, eqs. 8-9 ;
       URL: https://www.fil.ion.ucl.ac.uk/~wpenny/publications/densities.ps .

    """
    return (
        gammaln(alpha_1.sum())
        - gammaln(alpha_2.sum())
        + jnp.sum(gammaln(alpha_2) - gammaln(alpha_1))
        + jnp.sum((alpha_1 - alpha_2) * (digamma(alpha_1) - digamma(alpha_1.sum())))
    )


def binary_surprise_finite_precision(
    value: Union[ArrayLike, float],
    expected_mean: Union[ArrayLike, float],
    expected_precision: Union[ArrayLike, float],
    eta0: Union[ArrayLike, float] = 0.0,
    eta1: Union[ArrayLike, float] = 1.0,
) -> Array:
    r"""Compute the binary surprise with finite precision.

    A binary state :math:`x \in \{0, 1\}` is observed through an input :math:`u` that
    is Gaussian around :math:`\eta_1` if :math:`x = 1` and around :math:`\eta_0` if
    :math:`x = 0`, with precision :math:`\hat{\pi}` (Eq. 38 in [1]_). Under the expected
    probability :math:`\hat{\mu}` that :math:`x = 1`, the surprise at :math:`u` is minus
    the log density of this two-component mixture:

    .. math::

       -\log\left(\hat{\mu} \, \mathcal{N}(u \mid \eta_1, \hat{\pi}^{-1})
       + (1 - \hat{\mu}) \, \mathcal{N}(u \mid \eta_0, \hat{\pi}^{-1})\right)

    where :math:`\mathcal{N}` is the Gaussian density of :func:`gaussian_density`.

    Parameters
    ----------
    value :
        The observed value :math:`u`.
    expected_mean :
        The expected probability :math:`\hat{\mu}` of observing category 1.
    expected_precision :
        The precision :math:`\hat{\pi}` of the two normal distributions.
    eta0 :
        The mean :math:`\eta_0` of the input when :math:`x = 0`.
    eta1 :
        The mean :math:`\eta_1` of the input when :math:`x = 1`.

    Returns
    -------
    surprise :
        The binary surprise under finite precision.

    References
    ----------
    .. [1] Mathys, C. D., Lomakina, E. I., Daunizeau, J., Iglesias, S., Brodersen, K.
       H., Friston, K. J., & Stephan, K. E. (2014). Uncertainty in perception and the
       hierarchical Gaussian filter. Frontiers in Human Neuroscience, 8, 825.
       doi:10.3389/fnhum.2014.00825
    """
    return -jnp.log(
        expected_mean * gaussian_density(value, eta1, expected_precision)
        + (1 - expected_mean) * gaussian_density(value, eta0, expected_precision)
    )


def sigmoid_inverse_temperature(x: ArrayLike, temperature: ArrayLike) -> Array:
    """Compute the sigmoid response function with inverse temperature parameter.

    Parameters
    ----------
    x :
        The input value(s), expected in the unit interval.
    temperature :
        The inverse temperature controlling the steepness of the sigmoid.

    Returns
    -------
    response :
        The transformed value(s).
    """
    return (x**temperature) / (x**temperature + (1 - x) ** temperature)


def parametrised_sigmoid(x: ArrayLike, theta: ArrayLike, phi: ArrayLike) -> Array:
    r"""Compute the sigmoid parametrised by :math:`\phi` and :math:`\theta`.

    Parameters
    ----------
    x :
        The point(s) at which the sigmoid is evaluated.
    theta :
        The location (inflexion point) :math:`\theta` of the sigmoid.
    phi :
        The slope :math:`\phi` of the sigmoid.

    Returns
    -------
    value :
        The sigmoid evaluated at `x`.
    """
    return sigmoid(phi * (x - theta))


def smoothed_rectangular(
    x: ArrayLike,
    theta_l: ArrayLike,
    phi_l: ArrayLike = 8.0,
    theta_r: ArrayLike = 0.0,
    phi_r: ArrayLike = 1.0,
):
    r"""Compute the smoothed rectangular weighting function :math:`b`.

    The function is the product of a rising and a falling
    :py:func:`parametrised_sigmoid`, producing a smooth rectangular window.

    Parameters
    ----------
    x :
        The point(s) at which the function is evaluated.
    theta_l :
        The location :math:`\theta` of the rising (left) sigmoid.
    phi_l :
        The slope :math:`\phi` of the rising (left) sigmoid.
    theta_r :
        The location :math:`\theta` of the falling (right) sigmoid.
    phi_r :
        The slope :math:`\phi` of the falling (right) sigmoid.

    Returns
    -------
    value :
        The smoothed rectangular weighting evaluated at `x`.
    """
    return parametrised_sigmoid(x, theta_l, phi_l) * (
        1 - parametrised_sigmoid(x, theta_r, phi_r)
    )


def _lambert_w0_halley(log_z: ArrayLike) -> Array:
    r"""Run the Halley iterations of :func:`lambert_w0` from :math:`\log z`."""
    w = jnp.logaddexp(0.0, log_z)
    for _ in range(6):
        f = w - jnp.exp(log_z - w)
        w = w - 2.0 * f * (w + 1.0) / (2.0 * (w + 1.0) ** 2 - f * (w + 2.0))
    return w


@custom_jvp
def lambert_w0(z: ArrayLike) -> Array:
    r"""Principal branch of the Lambert W function for z >= 0.

    :math:`W_0(z)` is the solution :math:`w` of :math:`w e^{w} = z`, unique for
    :math:`z \geq 0`. It is found with 6 Halley iterations from :math:`w = \log(1 + z)`:

    .. math::

        w \leftarrow w - \frac{2 f f'}{2 f'^2 - f f''},
        \qquad f = w - e^{\log z - w}, \quad f' = w + 1, \quad f'' = w + 2,

    where :math:`f`, :math:`f'` and :math:`f''` are :math:`F(w) = w e^{w} - z` and its
    first two derivatives divided by :math:`e^{w}`. The common factor cancels from the
    ratio, so this is Halley's method on :math:`F`, and no intermediate value grows with
    :math:`z`. :func:`lambert_w0_log` runs the same iterations from :math:`\log z`.

    A custom JVP is attached so that reverse-mode autodiff does not backprop
    through the Halley iterations, which start from :math:`\log z` and would give an
    infinite derivative at :math:`z = 0`. The implicit relation :math:`w e^{w} = z`
    yields the closed-form derivative

    .. math::

        \frac{\partial W}{\partial z} = \frac{1}{e^{w}\,(1 + w)},

    which is well-defined for all :math:`z \geq 0` (in particular at :math:`z = 0`,
    where :math:`w = 0` gives :math:`\partial W / \partial z = 1`).

    Parameters
    ----------
    z :
        The argument(s) of the Lambert W function, expected to be ``>= 0``.

    Returns
    -------
    w :
        The principal branch :math:`W_0(z)` solving ``w * exp(w) = z``.

    """
    return _lambert_w0_halley(jnp.log(z))


@lambert_w0.defjvp
def _lambert_w0_jvp(primals, tangents):
    (z,) = primals
    (z_dot,) = tangents
    w = lambert_w0(z)
    # ∂W/∂z = 1 / (exp(w) * (1 + w)); safe at z = 0 (w = 0 → 1).
    tangent_out = z_dot / (jnp.exp(w) * (1.0 + w))
    return w, tangent_out


@custom_jvp
def lambert_w0_log(log_z: ArrayLike) -> Array:
    r"""Principal branch of the Lambert W function of :math:`z = e^{\log z}`.

    Evaluates :math:`W_0(z)` from :math:`\log z` without forming :math:`z`, with the
    Halley iterations of :func:`lambert_w0`. The implicit relation
    :math:`\log W + W = \log z` gives the custom JVP

    .. math::

        \frac{\partial W}{\partial \log z} = \frac{W}{1 + W}.

    Parameters
    ----------
    log_z :
        The logarithm of the argument(s); ``-inf`` gives :math:`W_0(0) = 0`.

    Returns
    -------
    w :
        The principal branch :math:`W_0(e^{\log z})`.

    """
    return _lambert_w0_halley(log_z)


@lambert_w0_log.defjvp
def _lambert_w0_log_jvp(primals, tangents):
    (log_z,), (log_z_dot,) = primals, tangents
    w = lambert_w0_log(log_z)
    return w, log_z_dot * w / (1.0 + w)


def leave_one_out_sum(values: ArrayLike) -> Array:
    r"""Sum each row of a non-negative matrix without the entry of each column.

    Returns ``out[i, j]``, the sum of ``values[i, k]`` over every column
    :math:`k \neq j`. An entry above three quarters of its row total is the only such
    entry of its row, and its sum is formed from the other entries of the row. Every
    other entry is subtracted from the row total, which leaves at least a quarter of
    it. The sums therefore keep their precision when one entry dominates the row.

    Parameters
    ----------
    values :
        Matrix of shape ``(n_rows, n_columns)``, with no negative entry.

    Returns
    -------
    Array
        Matrix of the same shape.
    """
    values = jnp.asarray(values)
    total = jnp.sum(values, axis=1, keepdims=True)
    dominant = values > 0.75 * total
    others = jnp.sum(jnp.where(dominant, 0.0, values), axis=1, keepdims=True)
    return jnp.where(dominant, others, total - values)


def relaxed_edge_factors(
    conditional_expected_precision: ArrayLike,
    expected_precision: ArrayLike,
    precision: ArrayLike,
    edge_variance: ArrayLike,
    child_is_clamped: bool,
) -> tuple[Array, Array]:
    r"""Relaxed child factors of every value-coupling edge between two layers.

    For the edge from the parent node :math:`m` to the child node :math:`a`, the
    posterior-step relaxation weights the first-order term of the parent's precision
    update by :math:`\pi^{\mathrm{eff}}_{a|m}` and the second-order term and the
    mean shift by the gain :math:`g_{a|m}`:

    .. math::

        \pi^{\mathrm{eff}}_{a|m} = \frac{\bar{\pi}_{a|m} \, \pi^y_a}
            {\bar{\pi}_{a|m} + \pi^y_a},
        \qquad
        g_{a|m} = \frac{\bar{\pi}_{a|m} \, \pi_a}{\bar{\pi}_{a|m} + \pi^y_a},
        \qquad
        \pi^y_a = \pi_a - \hat{\pi}_a,

    where :math:`\bar{\pi}_{a|m}` is the predicted precision of :math:`x_a` given
    :math:`x_m` alone, with every other value parent :math:`m'` of :math:`a`
    integrated over its predicted belief:

    .. math::

        \frac{1}{\bar{\pi}_{a|m}} = \frac{1}{\bar{\pi}_a}
            + \sum_{m' \neq m} \tau_{a,m'},

    with :math:`\bar{\pi}_a` the conditional predicted precision of the child and
    :math:`\tau_{a,m'}` the variance that the edge from :math:`m'` adds to the
    prediction of the child (the entry of ``edge_variance``). The joint Gaussian of
    :math:`(x_a, x_m)` with this conditional has the marginal predicted precision
    :math:`\hat{\pi}_a` for :math:`x_a`. A clamped child is observed exactly and
    takes the fully observed limit :math:`\pi^y_a \to \infty` of both factors,
    :math:`\pi^{\mathrm{eff}}_{a|m} = g_{a|m} = \bar{\pi}_{a|m}`.

    For linear coupling, the factors of one child give the exact marginal posterior
    of :math:`x_m` from the evidence of this child. The messages of several children
    add up to the exact marginal posterior when no two children of :math:`m` share
    another parent. When they do, as between two fully connected layers, each edge
    integrates the other parents over their predicted beliefs and leaves out what
    the other children say about them: the sum is an approximation, which can
    understate or overstate the posterior precision of :math:`x_m`.

    The implementation divides both factors by :math:`\bar{\pi}_{a|m}`, so that they
    share one division per edge:

    .. math::

        \pi^{\mathrm{eff}}_{a|m} = \frac{\pi^y_a}{1 + \pi^y_a / \bar{\pi}_{a|m}},
        \qquad
        g_{a|m} = \frac{\pi_a}{1 + \pi^y_a / \bar{\pi}_{a|m}}.

    Parameters
    ----------
    conditional_expected_precision :
        The conditional predicted precision :math:`\bar{\pi}_a` of each child node,
        shape ``(n_child,)``.
    expected_precision :
        The marginal predicted precision :math:`\hat{\pi}_a` of each child node.
    precision :
        The posterior precision :math:`\pi_a` of each child node.
    edge_variance :
        The variance :math:`\tau_{a,m} = (W_{a,m} \, A_m)^2 / \hat{\pi}_m` of every
        edge, shape ``(n_child, n_parent)``, with the time step of the child in
        :math:`W` when its drift takes one. :math:`A_m` is the slope of the linear
        function that replaces the coupling function of the parent in the prediction
        step: its derivative :math:`g'(\hat{\mu}_m)`, or its mean slope
        :math:`\mathbb{E}[g'(x_m)]` under the predicted belief of the parent with the
        exact coupling moments (:meth:`pyhgf.coupling.Coupling.linearise`).
    child_is_clamped :
        Whether the child is the clamped observation leaf.

    Returns
    -------
    effective_precision, gain :
        The two factors, each of shape ``(n_child, n_parent)``.
    """
    conditional_expected_precision = jnp.asarray(conditional_expected_precision)
    precision = jnp.asarray(precision)
    # Predicted variance of the child given one parent alone, 1 / pi_bar_{a|m}.
    variance = 1.0 / conditional_expected_precision[:, None] + leave_one_out_sum(
        edge_variance
    )
    if child_is_clamped:
        conditional = 1.0 / variance
        return conditional, conditional
    # Both factors over their common denominator, with one division per edge:
    # pi_eff = pi_y / (1 + pi_y / pi_bar_{a|m}), gain = pi_a / (1 + pi_y / pi_bar_{a|m}).
    pi_y = (precision - jnp.asarray(expected_precision))[:, None]
    inverse = 1.0 / (1.0 + pi_y * variance)
    return pi_y * inverse, precision[:, None] * inverse
