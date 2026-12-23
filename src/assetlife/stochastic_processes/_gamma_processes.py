"""Gamma process models."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, Self, final, override

import numpy as np
from scipy.optimize import Bounds
from scipy.special import digamma, gammaincc, gammaln

from ._datasets_validation import GammaProcessData, validate_gamma_process_data
from assetlife._base import ParametricModel
from assetlife._optimization import FitConfig, MaximumLikelihoodOptimizer

if TYPE_CHECKING:
    import optype.numpy as onp
    from narwhals.typing import IntoDataFrame

    from assetlife._typing import (
        CoercibleFloat64_ND,
        Float64_ND,
    )

# lower bound of the parameters, which must be strictly positive
_EPS = 1e-8


class GammaProcess(ParametricModel):
    r"""Gamma process.

    The degradation :math:`X` has independent increments, with
    :math:`X(t) - X(s)` following a gamma distribution of rate :math:`u` and
    shape :math:`a(t) - a(s)`, where:

    - :math:`u > 0`,
    - :math:`a(t) = \alpha t^\beta`, with :math:`\alpha > 0` and :math:`\beta > 0`.

    Parameters
    ----------
    rate : float, optional
        Rate :math:`u` of the increments.
    shape_rate : float, optional
        Factor :math:`\alpha` of the shape function.
    shape_power : float, optional
        Power :math:`\beta` of the shape function.

    Notes
    -----
    Parameters not set are estimated by ``fit``. The shape function is
    deliberately chosen to be :math:`\alpha t^\beta`. Other forms could exist
    but, for now, we don't see the need to propose them.

    Attributes
    ----------
    fitting_results : FittingResults or None
        Fitting results, None if the process is not fitted.
    """

    def __init__(
        self,
        rate: float | None = None,
        shape_rate: float | None = None,
        shape_power: float | None = None,
    ) -> None:
        super().__init__(rate, shape_rate, shape_power)

    def _power(self, time: CoercibleFloat64_ND) -> Float64_ND:
        """``time**shape_power``, equal to 0 at ``time = 0`` whatever the power."""
        time = np.asarray(time, dtype=np.float64)
        _, _, shape_power = self.get_params()
        positive = time > 0
        safe = np.where(positive, time, 1.0)
        return np.where(positive, safe**shape_power, 0.0)

    def _power_log(self, time: CoercibleFloat64_ND) -> Float64_ND:
        """``time**shape_power * log(time)``, equal to 0 at ``time = 0``."""
        time = np.asarray(time, dtype=np.float64)
        _, _, shape_power = self.get_params()
        positive = time > 0
        safe = np.where(positive, time, 1.0)
        return np.where(positive, safe**shape_power * np.log(safe), 0.0)

    def shape_function(self, time: CoercibleFloat64_ND) -> Float64_ND:
        r"""Shape function :math:`a(t) = \alpha t^\beta` of the process.

        The increment :math:`X(t) - X(s)` follows a gamma distribution of shape
        :math:`a(t) - a(s)` and rate :math:`u`, so the mean degradation at time
        :math:`t` is :math:`a(t) / u`.

        Parameters
        ----------
        time : float or np.ndarray
            Time value(s) at which to compute the function. Must be non-negative.

        Returns
        -------
        out : np.float64 or np.ndarray
            Values of the shape function. Equal to 0 at ``time = 0``.
        """
        _, shape_rate, _ = self.get_params()
        return shape_rate * self._power(time)

    def jac_shape_function(self, time: CoercibleFloat64_ND) -> Float64_ND:
        """Jacobian of the shape function with respect to the parameters.

        Returns
        -------
        np.ndarray
            Array of shape ``(3, n)``, one row per parameter ``(rate,
            shape_rate, shape_power)``. The shape function does not depend on
            ``rate``, so its row is null.
        """
        _, shape_rate, _ = self.get_params()
        power = self._power(time)
        return np.stack([
            np.zeros_like(power),
            power,
            shape_rate * self._power_log(time),
        ])

    def crossing_probability_function(
        self, time: CoercibleFloat64_ND, threshold: CoercibleFloat64_ND
    ) -> Float64_ND:
        r"""Probability that the degradation reached ``threshold`` at ``time``.

        Parameters
        ----------
        time : float or np.ndarray
            Time value(s) :math:`t`, non-negative.
        threshold : float or np.ndarray
            Degradation threshold(s) :math:`x`, strictly positive. Broadcast
            with ``time``.

        Returns
        -------
        np.float64 or np.ndarray
            Crossing probabilities, between 0 and 1.
        """
        rate, _, _ = self.get_params()
        return gammaincc(self.shape_function(time), rate * threshold)

    def conditional_crossing_probability_function(
        self,
        current_state: CoercibleFloat64_ND,
        time: CoercibleFloat64_ND,
        threshold: CoercibleFloat64_ND,
    ) -> Float64_ND:
        r"""Probability that the degradation reached ``threshold`` at ``time``,
        starting from ``current_state``.

        Parameters
        ----------
        current_state : float or np.ndarray
            Degradation values at the current state.
        time : float or np.ndarray
            Time value(s) :math:`t`, non-negative.
        threshold : float or np.ndarray
            Degradation threshold(s) :math:`x`, strictly greater than
            ``current_state``.

        Returns
        -------
        np.float64 or np.ndarray
            Crossing probabilities, between 0 and 1.
        """
        return self.crossing_probability_function(
            time, (np.float64(threshold) - np.float64(current_state))
        )

    @staticmethod
    def get_params_bounds() -> Bounds:
        """Bounds of the parameters ``(rate, shape_rate, shape_power)``.

        Returns
        -------
        out : scipy.optimize.Bounds
            Parameters are strictly positive.
        """
        return Bounds(np.full(3, _EPS), np.full(3, np.inf))

    def fit(
        self,
        measurements: IntoDataFrame,
        assets: IntoDataFrame | None = None,
        **kwargs: Any,
    ) -> Self:
        """Estimate the process parameters from degradation measurements.

        Parameters
        ----------
        measurements : DataFrame
            Degradation measurements, one row per measurement, as any eager
            dataframe supported by narwhals (polars, pandas, pyarrow...).
            Columns are ``id``, the asset id, ``time``, the measurement time as
            float, and ``value``, the measured degradation as float. For each
            asset, ``time`` and ``value`` must be strictly increasing. Other
            columns are ignored.
        assets : DataFrame, optional
            Assets, one row per asset, as any eager dataframe. Columns are
            ``id``, the unique asset id, and optionally ``start_time``, the time from
            which the asset is observed, and ``start_value``, its degradation
            at ``start_time``. Both default to 0, as do all assets if ``assets`` is
            not given. Each measurement id must be an asset id. Other columns
            are ignored.
        **kwargs
            Extra keyword arguments passed to `scipy.optimize.minimize
            <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`_,
            which searches for the parameters minimizing the negative
            log-likelihood (e.g. ``x0``, ``bounds``, ``method``).

            The additional keyword ``covariance_method`` controls how the
            covariance matrix of the estimated parameters is computed. Allowed
            values are ``"cs"``, ``"2point"``, ``"exact"`` or ``False``. If
            ``False``, the covariance is not estimated. If ``"exact"``, ``hess``
            must also be provided. Default is ``"cs"``.

        Returns
        -------
        self : GammaProcess
            The fitted process. Estimated parameters are set in place.

        Examples
        --------
        >>> import polars as pl
        >>> from assetlife.stochastic_processes import GammaProcess
        >>> measurements = pl.DataFrame({
        ...     "id": ["A", "A", "A", "B", "C"],
        ...     "time": [2.0, 5.0, 9.0, 4.0, 6.0],
        ...     "value": [0.8, 2.1, 3.4, 1.7, 1.6],
        ... })
        >>> assets = pl.DataFrame({
        ...     "id": ["A", "B", "C"],
        ...     "start_time": [0.0, 0.0, 3.0],
        ...     "start_value": [0.0, 0.0, 0.5],
        ... })
        >>> gp = GammaProcess().fit(measurements, assets)
        """
        data = validate_gamma_process_data(measurements, assets)
        return GammaProcessLikelihood.from_model(self, data, **kwargs).fit(self)


@final
class GammaProcessLikelihood(
    MaximumLikelihoodOptimizer[GammaProcess, GammaProcessData]
):
    r"""
    Likelihood of a gamma process given degradation measurements.

    With :math:`\Delta x_i` the increments of the degradation and
    :math:`\Delta a_i = a(t_i) - a(t_{i-1})` the increments of the shape
    function, the negative log-likelihood is

    .. math::

        \sum_i -\Delta a_i \log\beta + \log\Gamma(\Delta a_i)
        - (\Delta a_i - 1)\log\Delta x_i + \beta\,\Delta x_i.

    Use ``from_model`` to build it from a model.

    Parameters
    ----------
    model : GammaProcess
        Process whose parameters are optimized.
    data : GammaProcessData
        Validated degradation increments.
    config : FitConfig
        Configuration used by the optimizer.
    """

    def __init__(
        self,
        model: GammaProcess,
        data: GammaProcessData,
        config: FitConfig,
    ) -> None:
        self.model = model
        self.data = data
        self.config = config
        if "jac" not in self.config.scipy_minimize_options:
            self.config.scipy_minimize_options["jac"] = self.jac_negative_log

    @classmethod
    def from_model(
        cls,
        model: GammaProcess,
        data: GammaProcessData,
        **kwargs: Any,
    ) -> Self:
        """Likelihood of ``model`` given ``data``.

        The likelihood works on a copy of ``model``, so ``model`` is not changed
        by the optimization: use ``.fit(model)`` to set the optimal parameters.

        Parameters
        ----------
        model : GammaProcess
            Process whose parameters are optimized.
        data : GammaProcessData
            Validated degradation increments.
        **kwargs
            Extra keyword arguments passed to `scipy.optimize.minimize
            <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`_
            (e.g. ``x0``, ``bounds``, ``method``) and ``covariance_method``.
            Defaults are parameters initialized by moments, strictly positive
            bounds, ``method="L-BFGS-B"`` and ``covariance_method="cs"``.

        Returns
        -------
        GammaProcessLikelihood
        """
        config = FitConfig(kwargs["x0"] if "x0" in kwargs else cls._init_params(data))
        config.scipy_minimize_options["bounds"] = kwargs.get(
            "bounds", model.get_params_bounds()
        )
        config.scipy_minimize_options["method"] = kwargs.get("method", "L-BFGS-B")
        config.covariance_method = kwargs.get("covariance_method", "cs")
        for key in ("jac", "hess"):
            if key in kwargs:
                config.scipy_minimize_options[key] = kwargs[key]
        return cls(copy.deepcopy(model), data, config)

    @staticmethod
    def _init_params(data: GammaProcessData) -> onp.Array1D[np.float64]:
        """Initial ``(rate, shape_rate, shape_power)`` by moments, for ``p = 1``.

        With ``p = 1``, increments have mean ``alpha/beta * dt`` and variance
        ``alpha/beta**2 * dt``.
        """
        dt = data.time_end - data.time_start
        mean_rate = data.increments.sum() / dt.sum()
        variance_rate = np.sum((data.increments - mean_rate * dt) ** 2) / dt.sum()
        if not np.isfinite(variance_rate) or variance_rate <= 0:
            rate = 1.0
        else:
            rate = mean_rate / variance_rate
        return np.array([rate, mean_rate * rate, 1.0])

    @property
    @override
    def nb_observations(self) -> int:
        return self.data.increments.size

    @override
    def negative_log(self, params: onp.Array1D[np.float64]) -> float:
        self.model.set_params(params)
        rate = float(self.model.get_params()[0])
        da = self.model.shape_function(self.data.time_end) - self.model.shape_function(
            self.data.time_start
        )
        dx = self.data.increments
        return np.sum(
            -da * math.log(rate) + gammaln(da) - (da - 1) * np.log(dx) + rate * dx
        )

    def jac_negative_log(
        self, params: onp.Array1D[np.float64]
    ) -> onp.Array1D[np.float64]:
        self.model.set_params(params)
        rate = float(self.model.get_params()[0])
        da = self.model.shape_function(self.data.time_end) - self.model.shape_function(
            self.data.time_start
        )
        jac_da = self.model.jac_shape_function(
            self.data.time_end
        ) - self.model.jac_shape_function(self.data.time_start)
        dx = self.data.increments
        # derivative of each term with respect to the shape increment
        d_da = -math.log(rate) + digamma(da) - np.log(dx)
        jac = np.sum(d_da * jac_da, axis=1)
        # the rate is the only parameter that is not carried by the shape
        return jac + np.array([np.sum(dx - da / rate), 0.0, 0.0])
