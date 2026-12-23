"""Cox semi-parametric proportional hazard regression."""

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import optype.numpy as onp
from narwhals.typing import IntoDataFrame

from ._covar_effect import LinearCovarEffect
from ._datasets_validation import CoxData, validate_cox_data
from ._likelihoods import CoxPartialLifetimeLikelihood, _risk_set_sums
from assetlife._base import FittingResults
from assetlife._typing import CoercibleFloat64_1D


class CoxEstimation(NamedTuple):
    """Estimation of a function: timeline, values and standard errors.

    ``se`` is None if the standard errors are not computed.
    """

    timeline: onp.Array1D[np.float64]
    values: onp.Array1D[np.float64]
    se: onp.Array1D[np.float64] | None = None


class SemiParametricProportionalHazard:
    r"""
    Cox semi-parametric proportional hazard regression.

    The hazard function is linked to the covariates by:

    .. math::

        h(t, x) = h_0(t) e^{\beta \cdot x}

    where the coefficients :math:`\beta` maximize the partial likelihood and
    the baseline :math:`h_0` is estimated non-parametrically (Breslow). Tied
    event times are handled with Efron's approximation. As the model is
    semi-parametric, it is defined by its data: it is fitted when instantiated.

    Parameters
    ----------
    dataset : DataFrame
        Lifetime observations, one row per observation, as any eager
        dataframe supported by narwhals (polars, pandas, pyarrow...).
        Lifetimes are complete or right-censored, given as a ``time`` column
        of floats. An optional ``event`` column of booleans tells whether
        each lifetime is a failure (``True``) or right-censored
        (``False``). If ``event`` is missing, all lifetimes are complete.
        An optional ``entry`` column of floats holds left truncation values
        (``0.`` if missing). Other columns are ignored, except covariates
        selected with ``covar_columns``.
    covar_columns : sequence of str
        Names of the covariate columns in ``dataset``. At least one
        covariate is required. Each covariate must be a column of floats.
    lifetime_columns : mapping of str to str, optional
        Column name of each lifetime field in ``dataset``, as
        ``{field: column_name}``, e.g. ``{"time": "duration"}``. Fields are
        ``"time"``, ``"event"`` and ``"entry"``. Fields not given are
        looked up under their own name.
    **kwargs
        Extra keyword arguments passed to `scipy.optimize.minimize
        <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`_,
        which searches for the coefficients minimizing the negative partial
        log-likelihood.

        The additional keyword ``covariance_method`` controls how the
        covariance matrix of the estimated coefficients is computed. If not
        set, ``"exact"`` is used.

    Attributes
    ----------
    fitting_results : FittingResults
        Fitting results of the coefficients (AIC, BIC, covariance, etc.).
    """

    fitting_results: FittingResults
    _covar_effect: LinearCovarEffect
    _data: CoxData
    _sf0_estimation: CoxEstimation

    def __init__(
        self,
        dataset: IntoDataFrame,
        covar_columns: Sequence[str],
        *,
        lifetime_columns: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Fit the model to lifetime observations.

        As the model is semi-parametric, it is defined by its data: it is
        fitted when instantiated.

        Parameters
        ----------
        dataset : DataFrame
            Lifetime observations, one row per observation, as any eager
            dataframe supported by narwhals (polars, pandas, pyarrow...).
            Lifetimes are complete or right-censored, given as a ``time`` column
            of floats. An optional ``event`` column of booleans tells whether
            each lifetime is a failure (``True``) or right-censored
            (``False``). If ``event`` is missing, all lifetimes are complete.
            An optional ``entry`` column of floats holds left truncation values
            (``0.`` if missing). Other columns are ignored, except covariates
            selected with ``covar_columns``.
        covar_columns : sequence of str
            Names of the covariate columns in ``dataset``. At least one
            covariate is required. Each covariate must be a column of floats.
        lifetime_columns : mapping of str to str, optional
            Column name of each lifetime field in ``dataset``, as
            ``{field: column_name}``, e.g. ``{"time": "duration"}``. Fields are
            ``"time"``, ``"event"`` and ``"entry"``. Fields not given are
            looked up under their own name.
        **kwargs
            Extra keyword arguments passed to `scipy.optimize.minimize
            <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`_,
            which searches for the coefficients minimizing the negative partial
            log-likelihood.

            The additional keyword ``covariance_method`` controls how the
            covariance matrix of the estimated coefficients is computed. If not
            set, ``"exact"`` is used.
        """
        self._data = validate_cox_data(
            dataset, covar_columns, lifetime_columns=lifetime_columns
        )
        self._covar_effect = LinearCovarEffect(*(0.0,) * self._data.nb_covars)
        fitting_results = CoxPartialLifetimeLikelihood.from_model(
            self._covar_effect, self._data, **kwargs
        ).optimize()
        self._covar_effect.set_params(fitting_results.optimal_params)
        self.fitting_results = fitting_results
        timeline = self._data.ordered_event_time.copy()
        self._sf0_estimation = CoxEstimation(timeline=timeline, values=self._sf0())

    def get_params(self) -> onp.Array1D[np.float64]:
        return self._covar_effect.get_params()

    def _chf0(self) -> onp.ArrayND[np.float64]:
        """
        The baseline cumulative hazard function estimation.

        Returns
        -------
        out : np.ndarray
            The estimated values at each ordered event time.
        """
        return np.cumsum(
            self._data.event_count[:, None]
            / _risk_set_sums(self._covar_effect, self._data)
        )

    def _sf0(self) -> onp.ArrayND[np.float64]:
        """
        The baseline survival function estimation.

        Returns
        -------
        out : np.ndarray
            The estimated values at each ordered event time.
        """
        return np.exp(-self._chf0())

    def sf(self, *covar: CoercibleFloat64_1D, se: bool = True) -> CoxEstimation:
        """
        The survival function estimations.

        Parameters
        ----------
        *covar : float or np.ndarray
            Covariate values, one per covariate of the fit. 1d arrays give one
            estimation per value.
        se : bool, default True
            If True and the covariance matrix of the coefficients is known, the
            standard errors are also computed.

        Returns
        -------
        out : CoxEstimation
            The timeline starts at zero with survival probability one, followed
            by the ordered event times. The survival values have shape
            ``(k, m)`` for ``k`` covariate values (``(m,)`` for scalars),
            with their standard errors (None if not computed). The initial
            standard error is zero.
        """
        g = self._covar_effect.g(*covar)
        g = g[:, None] if g.ndim == 1 else g
        timeline = np.insert(self._sf0_estimation.timeline, 0, 0.0)
        values = self._sf0_estimation.values**g
        standard_errors = None
        if se and self.fitting_results.covariance_matrix is not None:
            standard_errors = np.insert(
                values
                * g
                * np.sqrt(
                    self._q1_q2_sum(
                        *covar, covariance_matrix=self.fitting_results.covariance_matrix
                    )
                ),
                0,
                0.0,
                axis=-1,
            )
        return CoxEstimation(
            timeline,
            np.insert(values, 0, 1.0, axis=-1),
            se=standard_errors,
        )

    def _q1_q2_sum(
        self,
        *covar: CoercibleFloat64_1D,
        covariance_matrix: onp.ArrayND[np.float64],
    ) -> onp.ArrayND[np.float64]:
        """
        Klein and Moeschberger: Survival Analysis Techniques for Censored and
        Truncated Data (p. 284).
        """
        psi_values = _risk_set_sums(self._covar_effect, self._data)
        psi_order_1 = _risk_set_sums(self._covar_effect, self._data, order=1)
        d_j_on_psi = self._data.event_count[:, None] / psi_values

        q3 = np.cumsum(
            (
                (psi_order_1 / psi_values)[None, :, :]
                - np.column_stack(covar)[:, None, :]
            )
            * d_j_on_psi[None, :, :],
            axis=1,
        )  # [m: new sample for inference, t: timeline, p]
        q2 = np.squeeze(
            np.matmul(
                q3[:, :, None, :],
                np.matmul(
                    covariance_matrix[None, None, :, :],
                    q3[:, :, :, None],
                ),
            )
        )  # [m, t]
        q1 = np.cumsum(d_j_on_psi * (1 / psi_values))
        return q1 + q2
