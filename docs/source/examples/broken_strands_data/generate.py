"""Simulate the asset database of the broken strands example.

Writes one CSV file per table of the database in the folder of this script.
"""

# ruff: file-ignore[implicit-namespace-package]  # standalone script, not part of a package

from pathlib import Path

import numpy as np
import polars as pl

ZONES = ["coastal", "plain", "mountain"]
OTHER_CODES = ["VEGETATION", "INSULATOR", "CORROSION"]
EXTRACTION = np.datetime64("2025-03-01")
FIRST_RELIABLE_YEAR = 2005
P_ANCHOR, P_FOLLOW_UP, P_MISSING = 0.15, 0.1, 0.03

rng = np.random.default_rng(7)
n = 600

# Sections: cable, zone and installation date.
nature = rng.choice(["conductor", "ground_wire"], n, p=[0.6, 0.4])
technology = np.where(
    nature == "conductor",
    rng.choice(["AAAC", "ACSR"], n),
    rng.choice(["GSW", "OPGW"], n),
)
zone = rng.choice(ZONES, n)
k = np.array([ZONES.index(z) for z in zone])
months = (rng.integers(1955, 2019, n) - 1970) * 12 + rng.integers(1, 13, n) - 1
install = months.astype("datetime64[M]").astype("datetime64[D]")
orientation = rng.uniform(0.0, np.pi, n)

# Climate of each section, depending on its zone and orientation.
sec_tm = np.array([13.0, 11.0, 6.0])[k] + rng.normal(0.0, 2.0, n)
sec_ts = np.array([5.0, 7.0, 8.0])[k] + rng.normal(0.0, 1.5, n)
sec_wind = np.array([6.5, 4.5, 6.0])[k] * np.abs(np.sin(orientation - 0.8))
sec_snow = (np.array([0.0, 5.0, 40.0])[k] + rng.normal(0.0, 15.0, n)).clip(0.0)
sec_sun = np.array([2100.0, 1900.0, 1700.0])[k] + rng.normal(0.0, 150.0, n)

# Spans: s is the section of each span, rank its position in the section.
nb_spans = rng.integers(3, 13, n)
s = np.repeat(np.arange(n), nb_spans)
m = len(s)
first = np.repeat(np.cumsum(nb_spans) - nb_spans, nb_spans)
rank = np.arange(m) - first
length = rng.normal(400.0, 80.0, m).clip(150.0, 700.0).round(1)
elevation = np.abs(rng.normal(0.0, np.where(zone[s] == "mountain", 60.0, 12.0))).round(
    1
)
# A section starts and ends on anchor towers.
anchor_to = (rng.random(m) < P_ANCHOR) | (rank == nb_spans[s] - 1)
anchors = np.where(rank == 0, True, np.roll(anchor_to, 1)).astype(int) + anchor_to
cum = np.cumsum(length)
distance = (cum - np.concatenate([[0.0], cum])[first]) / 1000.0
x_center = np.array([20.0, 60.0, 90.0])[k] + rng.normal(0.0, 8.0, n)
y_center = np.array([60.0, 40.0, 80.0])[k] + rng.normal(0.0, 8.0, n)
x = (x_center[s] + np.cos(orientation[s]) * distance).round(2)
y = (y_center[s] + np.sin(orientation[s]) * distance).round(2)

# Climate and vibration model of each span.
temp_mean = (sec_tm[s] + rng.normal(0.0, 0.3, m)).round(2)
temp_std = (sec_ts[s] + rng.normal(0.0, 0.3, m)).round(2)
wind = (sec_wind[s] + rng.normal(0.0, 0.7, m)).clip(0.0).round(2)
snow = (sec_snow[s] + rng.normal(0.0, 2.0, m)).clip(0.0).round(1)
sunshine = (sec_sun[s] + rng.normal(0.0, 20.0, m)).round(0)
logit = -0.6 * (wind - 4.0) - 0.006 * (length - 400.0) + rng.normal(0.0, 0.8, m)
p_vib = (1.0 / (1.0 + np.exp(logit))).round(3)


def standardize(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std(ddof=1)


# Weibull proportional hazard lifetimes: snow drives ground wires, temperature
# variations drive conductors, the other effects are shared.
ground_wire = nature[s] == "ground_wire"
log_hr = (
    anchors
    + 0.6 * standardize(p_vib)
    + 0.3 * standardize(wind)
    + 0.25 * standardize(elevation)
    + 0.15 * standardize(length)
    + 0.8 * np.where(ground_wire, standardize(snow), standardize(temp_std))
)
scale = np.where(ground_wire, 65.0, 80.0)
lifetime = np.minimum(
    scale * (-np.log(rng.random(m)) / np.exp(log_hr)) ** (1 / 3), 150.0
)
event = install[s] + np.floor(lifetime * 365.25).astype("timedelta64[D]")

# Notices: recording starts in 1995 and is only complete from 2005.
year0 = event.astype("datetime64[Y]")
year = (
    year0.astype(int)
    + 1970
    + ((event - year0.astype("datetime64[D]")).astype(int) + 1) / 366.0
)
p_record = np.where(year >= FIRST_RELIABLE_YEAR, 1.0, 0.4 + 0.06 * (year - 1995))
recorded = (year >= 1995) & (event < EXTRACTION) & (rng.random(m) < p_record)
# Some broken strands have a follow-up notice after the repair.
follow = recorded & (rng.random(m) < P_FOLLOW_UP)
delays = rng.integers(30, 900, follow.sum()).astype("timedelta64[D]")
dates = np.concatenate([event[recorded], event[follow] + delays])
span = np.concatenate([
    np.flatnonzero(recorded),
    np.flatnonzero(follow),
    rng.integers(0, m, 1500),
])
other_dates = np.datetime64("1995-01-01") + rng.integers(0, 30 * 365, 1500).astype(
    "timedelta64[D]"
)
dates = np.concatenate([dates, other_dates])
code = np.concatenate([
    np.full(recorded.sum() + follow.sum(), "BROKEN_STRAND"),
    rng.choice(OTHER_CODES, 1500),
])
kept = dates < EXTRACTION
span, dates, code = span[kept], dates[kept], code[kept]

# Missing data: notices without span, sections without installation date.
span = np.where(rng.random(len(span)) < P_MISSING, None, span)
install = np.where(rng.random(n) < P_MISSING, None, install.astype(str))

tables = {
    "sections": {
        "section_id": np.arange(n),
        "nature": nature,
        "technology": technology,
        "zone": zone,
        "install_date": install,
    },
    "spans": {
        "span_id": np.arange(m),
        "section_id": s,
        "span_length_m": length,
        "elevation_diff_m": elevation,
        "nb_anchor_towers": anchors,
        "x": x,
        "y": y,
    },
    "climate": {
        "span_id": np.arange(m),
        "temp_mean": temp_mean,
        "temp_std": temp_std,
        "wind_perp": wind,
        "snow_depth": snow,
        "sunshine": sunshine,
    },
    "vibration_model": {"span_id": np.arange(m), "p_vibration": p_vib},
    "notices": {
        "notice_id": np.arange(len(span)),
        "span_id": span,
        "notice_date": dates.astype(str),
        "code": code,
    },
}

folder = Path(__file__).parent
for name, columns in tables.items():
    pl.DataFrame({c: v.tolist() for c, v in columns.items()}).write_csv(
        folder / f"{name}.csv"
    )
