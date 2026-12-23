"""Validation of failure datasets into the container used by stochastic processes.

The module is organized in three parts: helpers common to all processes, then
the datasets of non-homogeneous Poisson processes (NHPP), then the datasets of
gamma processes.

``validate_nhpp_data`` checks the failures, assets and optional partial
observations dataframes and returns a ``NHPPData`` container of numpy arrays,
used by the likelihood of non-homogeneous Poisson processes.

``validate_gamma_process_data`` checks the measurements and assets dataframes of
a degradation process and returns a ``GammaProcessData`` container of numpy
arrays, used by the likelihood of gamma processes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np

from assetlife._dataframe_validation import (
    check_columns_exist,
    check_hashable,
    check_no_missing_values,
    check_not_empty,
    check_numeric,
    to_eager_df,
)

if TYPE_CHECKING:
    import optype.numpy as onp
    from narwhals.typing import IntoDataFrame


# Common

# asset window start, renamed to not clash with the columns of the joined dataset
_ASSET_START = "__asset_start__"


# Dataframe readers


def _to_float_1d(df: nw.DataFrame[Any], name: str) -> onp.Array1D[np.float64]:
    return df.get_column(name).to_numpy().astype(np.float64)


def _read_dataframe(
    dataset: IntoDataFrame, name: str, columns: Sequence[str]
) -> nw.DataFrame[Any]:
    """``dataset`` restricted to ``id`` and ``columns``, checked.

    Columns must exist and have no missing values, ``id`` must be hashable,
    ``columns`` must be numeric and ``dataset`` must have rows, else a
    TypeError or ValueError is raised.
    """
    df = to_eager_df(dataset, name)
    check_columns_exist(df, ["id", *columns], name)
    check_not_empty(df, name)
    check_hashable(df, ["id"], name)
    check_numeric(df, columns, name)
    check_no_missing_values(df, ["id", *columns], name)
    return df.select("id", *columns)


def _join_assets(
    df: nw.DataFrame[Any], assets: nw.DataFrame[Any], name: str
) -> nw.DataFrame[Any]:
    """``df`` with the window bounds and covariates of its asset.

    Raises
    ------
    ValueError
        If ids of ``df`` are not asset ids.
    """
    joined = df.join(assets, on="id", how="left")
    if joined.get_column(_ASSET_START).is_null().any():
        msg = f"Ids of {name} must be asset ids"
        raise ValueError(msg)
    return joined


def _read_assets_dataframe(
    assets: IntoDataFrame, columns: Sequence[str]
) -> nw.DataFrame[Any]:
    """``assets`` restricted to ``id`` and ``columns``, checked.

    Raises
    ------
    ValueError
        If asset ids are not unique, in addition to the checks of
        ``_read_dataframe``.
    """
    df = _read_dataframe(assets, "assets", columns)
    if df.get_column("id").is_duplicated().any():
        msg = "Asset ids must be unique"
        raise ValueError(msg)
    return df


def _check_finite_non_negative(df: nw.DataFrame[Any], column: str) -> None:
    """Check that ``column`` values are finite and non-negative.

    Raises
    ------
    ValueError
        If a value is not finite or is negative.
    """
    values = _to_float_1d(df, column)
    if np.any(~np.isfinite(values) | (values < 0)):
        msg = f"{column!r} values must be finite and >= 0"
        raise ValueError(msg)


# NHPP

_NHPP_RESERVED_NAMES = frozenset({"id", "time", "start", "end", "count"})
# NHPP asset window end, renamed like _ASSET_START
_NHPP_ASSET_END = "__nhpp_asset_end__"


@dataclass(frozen=True)
class PartialObservations:
    """Numbers of failures observed per time window, with their covariates.

    Attributes
    ----------
    failures_count : np.ndarray
        Number of failures observed in each window, of shape ``(k,)``.
    start : np.ndarray
        Start of each window, of shape ``(k,)``.
    end : np.ndarray
        End of each window, of shape ``(k,)``.
    covars : tuple of np.ndarray
        Covariates of the asset of each window, each of shape ``(k,)``.
    """

    failures_count: onp.Array1D[np.float64]
    start: onp.Array1D[np.float64]
    end: onp.Array1D[np.float64]
    covars: tuple[onp.Array1D[np.float64], ...]


@dataclass(frozen=True)
class NHPPData:
    """Failure observations, as used by the likelihood of NHPP.

    Built by ``validate_nhpp_data``.

    Attributes
    ----------
    nb_covars : int
        Number of covariates.
    failures_time : np.ndarray
        Failure times, of shape ``(n_failures,)``.
    failures_covars : tuple of np.ndarray
        Covariates of the asset of each failure, each of shape
        ``(n_failures,)``.
    observations_start : np.ndarray
        Start of the observation window of each asset, of shape
        ``(n_assets,)``.
    observations_end : np.ndarray
        End of the observation window of each asset, of shape ``(n_assets,)``.
    observations_covars : tuple of np.ndarray
        Covariates of each asset, each of shape ``(n_assets,)``.
    partial_observations : PartialObservations or None
        Numbers of failures observed per time window, if any.
    """

    nb_covars: int
    failures_time: onp.Array1D[np.float64]
    failures_covars: tuple[onp.Array1D[np.float64], ...]
    observations_start: onp.Array1D[np.float64]
    observations_end: onp.Array1D[np.float64]
    observations_covars: tuple[onp.Array1D[np.float64], ...]
    partial_observations: PartialObservations | None


def _read_nhpp_assets(
    assets: IntoDataFrame, covars: Sequence[str]
) -> nw.DataFrame[Any]:
    """Checked assets, with ``start`` and ``end`` renamed for joins.

    Raises
    ------
    ValueError
        If asset ids are not unique, ``start`` is not finite and non-negative,
        ``end`` is not finite and greater than ``start``, or covariates are not
        finite.
    """
    df = _read_assets_dataframe(assets, ["start", "end", *covars])
    _check_finite_non_negative(df, "start")
    start, end = _to_float_1d(df, "start"), _to_float_1d(df, "end")
    if np.any(~np.isfinite(end) | (end <= start)):
        msg = "'end' must be finite and > 'start'"
        raise ValueError(msg)
    for name in covars:
        if np.any(~np.isfinite(_to_float_1d(df, name))):
            msg = f"{name!r} values must be finite"
            raise ValueError(msg)
    return df.rename({"start": _ASSET_START, "end": _NHPP_ASSET_END})


def _read_nhpp_failures(
    failures: IntoDataFrame, assets: nw.DataFrame[Any]
) -> nw.DataFrame[Any]:
    """Checked failures, joined with ``assets``.

    Raises
    ------
    ValueError
        If a failure time is not within the observation window of its asset.
    """
    df = _join_assets(
        _read_dataframe(failures, "failures", ["time"]), assets, "failures"
    )
    time = _to_float_1d(df, "time")
    if np.any(
        (time <= _to_float_1d(df, _ASSET_START))
        | (time > _to_float_1d(df, _NHPP_ASSET_END))
    ):
        msg = "Failure 'time' must be within its asset window: start < time <= end"
        raise ValueError(msg)
    return df


def _read_nhpp_partial_observations(
    partial_observations: IntoDataFrame,
    assets: nw.DataFrame[Any],
    covars: Sequence[str],
) -> PartialObservations:
    """Checked partial observations, with the covariates of their asset.

    Raises
    ------
    ValueError
        If ``0 <= start < end < inf`` does not hold, if a window is not within
        the observation window of its asset, or if ``count`` is not finite and
        non-negative.
    """
    name = "partial_observations"
    df = _join_assets(
        _read_dataframe(partial_observations, name, ["start", "end", "count"]),
        assets,
        name,
    )
    start, end, count = (_to_float_1d(df, c) for c in ("start", "end", "count"))
    if np.any((start < 0) | ~np.isfinite(end) | (end <= start)):
        msg = "Partial observations must satisfy 0 <= 'start' < 'end' < inf"
        raise ValueError(msg)
    # the likelihood takes the -(chf(end) - chf(start)) term of each window
    # from the observation window of its asset, so it must be inside it
    if np.any(
        (start < _to_float_1d(df, _ASSET_START))
        | (end > _to_float_1d(df, _NHPP_ASSET_END))
    ):
        msg = "Partial observations must be within their asset window"
        raise ValueError(msg)
    if np.any(~np.isfinite(count) | (count < 0)):
        msg = "'count' values must be finite and >= 0"
        raise ValueError(msg)
    return PartialObservations(
        failures_count=count,
        start=start,
        end=end,
        covars=tuple(_to_float_1d(df, c) for c in covars),
    )


def validate_nhpp_data(
    failures: IntoDataFrame,
    assets: IntoDataFrame,
    covar_columns: Sequence[str] = (),
    *,
    partial_observations: IntoDataFrame | None = None,
) -> NHPPData:
    """Validate failure observations for non-homogeneous Poisson processes.

    Parameters
    ----------
    failures : DataFrame
        Failure times, one row per failure, as any eager dataframe supported by
        narwhals (polars, pandas, pyarrow...). Columns are ``id``, the asset id,
        and ``time``, the failure time as float. Other columns are ignored.
    assets : DataFrame
        Assets, one row per asset, as any eager dataframe. Columns are ``id``,
        the unique asset id, and ``start`` and ``end``, the bounds of the
        observation window of the asset as floats. Other columns are ignored,
        except covariates selected with ``covar_columns``.
    covar_columns : sequence of str, default ()
        Names of the covariate columns in ``assets``, used by regression models.
        Each covariate must be a column of floats.
    partial_observations : DataFrame, optional
        Numbers of failures observed per time window, without failure times, as
        any eager dataframe. Columns are ``id``, the asset id, ``start`` and
        ``end``, the bounds of the time window as floats, and ``count``, the
        number of failures observed in the window. Other columns are ignored.

    Returns
    -------
    NHPPData

    Raises
    ------
    TypeError
        If a dataset is not an eager dataframe, if an ``id`` column is not
        hashable, or if another used column is not numeric.
    ValueError
        If a covariate uses a reserved name (``id``, ``time``, ``start``,
        ``end``, ``count``), if a column is missing, if a dataset is empty or
        has missing values, if asset ids are not unique, if ids of ``failures``
        or ``partial_observations`` are not asset ids, or if values are invalid:
        ``start`` must be finite and non-negative, ``end`` finite and greater
        than ``start``, failure ``time`` within the observation window of its
        asset (``start < time <= end``), partial observations windows such
        that ``0 <= start < end < inf`` and within the observation window of
        their asset, ``count`` finite and non-negative, and covariates finite.
    """
    covars = list(covar_columns)
    reserved = sorted(set(covars) & _NHPP_RESERVED_NAMES)
    if reserved:
        msg = f"Reserved names cannot be used as covariates: {reserved}"
        raise ValueError(msg)

    assets_df = _read_nhpp_assets(assets, covars)
    failures_df = _read_nhpp_failures(failures, assets_df)
    return NHPPData(
        nb_covars=len(covars),
        failures_time=_to_float_1d(failures_df, "time"),
        failures_covars=tuple(_to_float_1d(failures_df, c) for c in covars),
        observations_start=_to_float_1d(assets_df, _ASSET_START),
        observations_end=_to_float_1d(assets_df, _NHPP_ASSET_END),
        observations_covars=tuple(_to_float_1d(assets_df, c) for c in covars),
        partial_observations=(
            None
            if partial_observations is None
            else _read_nhpp_partial_observations(
                partial_observations, assets_df, covars
            )
        ),
    )


# Gamma process

# gamma process initial degradation of assets, renamed like _ASSET_START
_GAMMA_ASSET_START_VALUE = "__gamma_asset_start_value__"
# previous measurement of each measurement, renamed like _ASSET_START
_GAMMA_TIME_PREV = "__gamma_time_prev__"
_GAMMA_VALUE_PREV = "__gamma_value_prev__"


@dataclass(frozen=True)
class GammaProcessData:
    """Degradation increments, as used by the likelihood of gamma processes.

    Built by ``validate_gamma_process_data``. Each increment is the variation of
    the degradation of an asset between two successive measurements, the first
    one being taken from the start of the asset.

    Attributes
    ----------
    time_start : np.ndarray
        Time of the previous measurement of each increment, of shape ``(n,)``.
    time_end : np.ndarray
        Time of the measurement of each increment, of shape ``(n,)``.
    increments : np.ndarray
        Strictly positive degradation increments, of shape ``(n,)``.
    """

    time_start: onp.Array1D[np.float64]
    time_end: onp.Array1D[np.float64]
    increments: onp.Array1D[np.float64]


def _read_gamma_assets(assets: IntoDataFrame) -> nw.DataFrame[Any]:
    """Checked assets with ``start_time`` and ``start_value``, renamed for joins.

    Columns ``start_time`` and ``start_value`` of ``assets`` are optional and
    default to 0.

    Raises
    ------
    ValueError
        If asset ids are not unique, ``start_time`` is not finite and non-negative or
        ``start_value`` is not finite and non-negative.
    """
    optional = ("start_time", "start_value")
    columns = to_eager_df(assets, "assets").columns
    df = _read_assets_dataframe(assets, [c for c in optional if c in columns])
    df = df.with_columns(
        *(nw.lit(0.0).alias(c) for c in optional if c not in df.columns)
    )
    for col in optional:
        _check_finite_non_negative(df, col)
    return df.select("id", "start_time", "start_value").rename({
        "start_time": _ASSET_START,
        "start_value": _GAMMA_ASSET_START_VALUE,
    })


def _read_gamma_measurements(
    measurements: IntoDataFrame, assets: nw.DataFrame[Any] | None
) -> nw.DataFrame[Any]:
    """Checked measurements, joined with ``assets``, with the previous measurement.

    If ``assets`` is None, assets are the ids of ``measurements``, starting at
    time 0 with no degradation. Measurements are sorted by asset and time. The
    previous measurement of the first measurement of an asset is its start.

    Raises
    ------
    ValueError
        If ``time`` or ``value`` are not finite, if ids of ``measurements`` are
        not asset ids, or if for an asset ``time`` and ``value`` are not
        strictly increasing after its ``start_time`` and ``start_value``.
    """
    df = _read_dataframe(measurements, "measurements", ["time", "value"])
    for column in ("time", "value"):
        if np.any(~np.isfinite(_to_float_1d(df, column))):
            msg = "Measurements 'time' and 'value' must be finite"
            raise ValueError(msg)

    if assets is None:
        # assets are the ids of measurements, with no start and no degradation
        assets = (
            df
            .select("id")
            .unique(maintain_order=True)
            .with_columns(
                nw.lit(0.0).alias(_ASSET_START),
                nw.lit(0.0).alias(_GAMMA_ASSET_START_VALUE),
            )
        )
    df = _join_assets(df, assets, "measurements")
    df = df.sort("id", "time").with_columns(
        nw.col("time").shift(1).over("id", order_by="time").alias(_GAMMA_TIME_PREV),
        nw.col("value").shift(1).over("id", order_by="time").alias(_GAMMA_VALUE_PREV),
    )
    df = df.with_columns(
        nw.coalesce(_GAMMA_TIME_PREV, _ASSET_START).alias(_GAMMA_TIME_PREV),
        nw.coalesce(_GAMMA_VALUE_PREV, _GAMMA_ASSET_START_VALUE).alias(
            _GAMMA_VALUE_PREV
        ),
    )

    if np.any(_to_float_1d(df, "time") <= _to_float_1d(df, _GAMMA_TIME_PREV)):
        msg = (
            "Measurement 'time' must be strictly increasing for each asset, "
            "and greater than the 'start_time' of the asset"
        )
        raise ValueError(msg)
    if np.any(_to_float_1d(df, "value") <= _to_float_1d(df, _GAMMA_VALUE_PREV)):
        msg = (
            "Measurement 'value' must be strictly increasing for each asset, "
            "and greater than the 'start_value' of the asset: a null "
            "increment has a null gamma density"
        )
        raise ValueError(msg)
    return df


def validate_gamma_process_data(
    measurements: IntoDataFrame,
    assets: IntoDataFrame | None = None,
) -> GammaProcessData:
    """Validate degradation measurements for gamma processes.

    Parameters
    ----------
    measurements : DataFrame
        Degradation measurements, one row per measurement, as any eager
        dataframe supported by narwhals (polars, pandas, pyarrow...). Columns
        are ``id``, the asset id, ``time``, the measurement time as float, and
        ``value``, the measured degradation as float. Other columns are
        ignored.
    assets : DataFrame, optional
        Assets, one row per asset, as any eager dataframe. Columns are ``id``,
        the unique asset id, and optionally ``start_time``, the time from which the
        asset is observed, and ``start_value``, its degradation at ``start_time``.
        Both default to 0, as do all assets if ``assets`` is not given. Other
        columns are ignored.

    Returns
    -------
    GammaProcessData

    Raises
    ------
    TypeError
        If a dataset is not an eager dataframe, if an ``id`` column is not
        hashable, or if another used column is not numeric.
    ValueError
        If a column is missing, if a dataset is empty or has missing values, if
        asset ids are not unique, if ids of ``measurements`` are not asset ids,
        or if values are invalid: ``start_time`` and ``start_value`` must be finite
        and non-negative, and for each asset, measurement ``time`` must be
        finite and strictly increasing after ``start_time``, and ``value`` finite and
        strictly increasing after ``start_value``.
    """
    assets_ = None if assets is None else _read_gamma_assets(assets)
    df = _read_gamma_measurements(measurements, assets_)
    return GammaProcessData(
        time_start=_to_float_1d(df, _GAMMA_TIME_PREV),
        time_end=_to_float_1d(df, "time"),
        increments=_to_float_1d(df, "value") - _to_float_1d(df, _GAMMA_VALUE_PREV),
    )
