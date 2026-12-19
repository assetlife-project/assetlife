"""Example lifetime datasets, loaded as polars dataframes."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl

_CSV_DIR = Path(__file__).parent / "csv"


def _read_lifetime_csv(name: str, covars: Sequence[str] = ()) -> pl.DataFrame:
    """Lifetime observations of ``csv/<name>.csv``, with ``event`` as booleans.

    The files store ``event`` as numbers (``1``/``0``, ``1.0``/``0.0``), which
    polars does not parse as booleans: it is read as floats, then cast.
    """
    schema = pl.Schema({
        "time": pl.Float64(),
        "event": pl.Float64(),
        "entry": pl.Float64(),
        **{covar: pl.Float64() for covar in covars},
    })
    return pl.read_csv(_CSV_DIR / f"{name}.csv", schema=schema).with_columns(
        pl.col("event").cast(pl.Boolean)
    )


def _read_recurrent_events_csv(
    name: str, covars: Sequence[str] = ()
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Failures and assets of ``csv/<name>.csv``, as expected by the NHPP fit.

    The files store one row per failure, repeating the observation window and
    the covariates of the asset, or a single row with an empty
    ``age_at_repair`` (read as null) for an asset without any failure.
    """
    schema = pl.Schema({
        "id_Eq": pl.Int64(),
        "first_age": pl.Float64(),
        "last_age": pl.Float64(),
        "age_at_repair": pl.Float64(),
        **{covar: pl.Float64() for covar in covars},
    })
    data = pl.read_csv(_CSV_DIR / f"{name}.csv", schema=schema).rename({
        "id_Eq": "id",
        "first_age": "start",
        "last_age": "end",
        "age_at_repair": "time",
    })
    failures = data.filter(pl.col("time").is_not_null()).select("id", "time")
    assets = data.unique("id", keep="first", maintain_order=True).select(
        "id", "start", "end", *covars
    )
    return failures, assets


def load_power_transformer() -> pl.DataFrame:
    r"""
    Load example dataset of power transformers lifetimes.

    Returns
    -------
    polars.DataFrame
        One row per power transformer, with columns:

        - ``time`` (``Float64``): observed lifetime values.
        - ``event`` (``Boolean``): whether the failure is observed. If
          ``False``, the lifetime is right-censored.
        - ``entry`` (``Float64``): left truncation values.

    Examples
    --------
    >>> from assetlife.datasets import load_power_transformer
    >>> from assetlife.lifetime_models import Weibull
    >>> data = load_power_transformer()
    >>> data.columns
    ['time', 'event', 'entry']
    >>> model = Weibull().fit(data)
    """

    return _read_lifetime_csv("power_transformer")


def load_insulator_string() -> pl.DataFrame:
    r"""
    Load example dataset of insulator string lifetimes with covariates.

    Returns
    -------
    polars.DataFrame
        One row per insulator string, with columns:

        - ``time`` (``Float64``): observed lifetime values.
        - ``event`` (``Boolean``): whether the failure is observed. If
          ``False``, the lifetime is right-censored.
        - ``entry`` (``Float64``): left truncation values.
        - ``pHCl``, ``pH2SO4`` and ``HNO3`` (``Float64``): covariates, the
          concentrations of pHCl, pH2SO4 and HNO3.

    Examples
    --------
    >>> from assetlife.datasets import load_insulator_string
    >>> from assetlife.lifetime_models import ParametricProportionalHazard, Weibull
    >>> data = load_insulator_string()
    >>> data.columns
    ['time', 'event', 'entry', 'pHCl', 'pH2SO4', 'HNO3']
    >>> model = ParametricProportionalHazard(Weibull()).fit(
    ...     data, ["pHCl", "pH2SO4", "HNO3"]
    ... )
    """

    return _read_lifetime_csv("insulator_string", ["pHCl", "pH2SO4", "HNO3"])


def load_circuit_breaker() -> pl.DataFrame:
    r"""
    Load example dataset of circuit breaker lifetimes.

    Returns
    -------
    polars.DataFrame
        One row per circuit breaker, with columns:

        - ``time`` (``Float64``): observed lifetime values.
        - ``event`` (``Boolean``): whether the failure is observed. If
          ``False``, the lifetime is right-censored.
        - ``entry`` (``Float64``): left truncation values.

    Examples
    --------
    >>> from assetlife.datasets import load_circuit_breaker
    >>> data = load_circuit_breaker()
    >>> data.columns
    ['time', 'event', 'entry']
    """

    return _read_lifetime_csv("circuit_breaker")


def load_gas_refill_circuit_breaker() -> tuple[pl.DataFrame, pl.DataFrame]:
    r"""
    Load example dataset of SF6 refills on circuit breakers.

    Returns
    -------
    failures : polars.DataFrame
        One row per refill, with columns:

        - ``id`` (``Int64``): circuit breaker id.
        - ``time`` (``Float64``): age at the refill.
    assets : polars.DataFrame
        One row per circuit breaker, including those without any refill, with
        columns:

        - ``id`` (``Int64``): circuit breaker id.
        - ``start`` (``Float64``): age at the beginning of the observation
          window.
        - ``end`` (``Float64``): age at the end of the observation window.

    Examples
    --------
    >>> from assetlife.datasets import load_gas_refill_circuit_breaker
    >>> from assetlife.lifetime_models import Gompertz
    >>> from assetlife.stochastic_processes import NonHomogeneousPoissonProcess
    >>> failures, assets = load_gas_refill_circuit_breaker()
    >>> failures.columns, assets.columns
    (['id', 'time'], ['id', 'start', 'end'])
    >>> failures.height, assets.height
    (14154, 35695)
    >>> nhpp = NonHomogeneousPoissonProcess(Gompertz()).fit(failures, assets)
    """

    return _read_recurrent_events_csv("gas_refill_circuit_breaker")
