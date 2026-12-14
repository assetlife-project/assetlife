Which spans are prone to broken strands?
========================================

This example walks through a complete survival study of **broken strands** on the cables of
overhead lines, from the definition of the event to the ranking of its explanatory factors. It
is meant as a template: each step states what has to be decided, what to check in the data,
and how to do it with AssetLife, `Polars <https://pola.rs/>`_ and SQL.

The study follows these steps:

#. define the event of interest and why it matters;
#. choose the geographic mesh, i.e. the unit that carries the event;
#. access the data in the asset database;
#. check that the mandatory data is there;
#. choose the observation window;
#. build the lifetime data, one row per unit;
#. explore the data with descriptive statistics;
#. estimate survival curves with Kaplan-Meier;
#. add covariates and fit a Cox model on standardized data;
#. rank the covariates;
#. conclude per cable nature and per mesh.

The event happens at most once per unit, so the study relies on the unique events models of
AssetLife (see :doc:`../user_guides/unique_events/index`).

.. note::

    The data of this example is simulated, so that every step can be run. The figures and
    numbers illustrate the method, not the behavior of real cables.

The event of interest
---------------------

The cables of an overhead line, the phase **conductors** that carry the current and the
**ground wires** (or shield wires) that protect the line from lightning, are made of stranded
wires. A **broken strand** is the rupture of one of these wires. It is found during an
inspection (foot or helicopter patrol, drone) and recorded as a **maintenance notice**. The
event studied here is the *first* broken strand on a unit: after it, the cable is repaired
(repair sleeve, preformed rods) and its history changes, so later breaks are not studied.

A broken strand rarely has an immediate effect, but it is the first visible sign of a cable
losing its mechanical strength. It matters because of its consequences, some of which can be
priced and some of which cannot:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Consequence
      - Description
    * - Repair cost
      - Crew, access to the span, repair sleeve or rods; quantifiable per notice
    * - Outage
      - Repairing a conductor often requires de-energizing the line; quantifiable as energy not
        supplied or as congestion costs
    * - Cable drop
      - Several broken strands can end in the rupture of the cable: long outage, emergency
        replacement
    * - Safety
      - A falling cable is a hazard for the public, and can start a fire; hard to price,
        usually handled as a constraint
    * - Loss of function
      - A broken ground wire no longer protects the line from lightning; a broken OPGW (optical
        ground wire) can cut the telecom fibres it carries

The known mechanisms of broken strands guide the choice of covariates later on: fatigue due to
**aeolian vibrations** near the clamps, especially at **anchor towers**, mechanical loads from
**wind** and **snow**, **thermal cycling**, and corrosion.

Choosing the geographic mesh
----------------------------

The mesh is the unit that carries the event: each unit gives one row of lifetime data. For
cables, two meshes are natural:

.. list-table::
    :header-rows: 1
    :widths: 20 40 40

    * - Mesh
      - Pros
      - Cons
    * - **Span**, the cable between two towers
      - Many units; local covariates (elevation difference, span length, anchor towers) are
        known exactly
      - Few events per unit; neighbouring spans share the same cable and climate
    * - **Homogeneous section**, a single cable unrolled over several kilometres, with the
        same technology and installation date
      - The natural unit of replacement; more events per unit
      - Fewer units; local covariates must be aggregated (sums, means)

The choice changes the meaning of the event: the lifetime of a section is the time until the
first broken strand on *any* of its spans, so it is shorter than the lifetime of a span. This
example builds both meshes and compares them.

Accessing the data
------------------

The data comes from an asset database, queried in SQL. Its schema in this example is:

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Table
      - Content
    * - ``sections``
      - One row per homogeneous section: cable nature (``conductor`` or ``ground_wire``),
        technology, geographic zone, installation date
    * - ``spans``
      - One row per span: section, coordinates, span length, elevation difference between the
        two towers, number of anchor towers at its ends
    * - ``climate``
      - Climate at each span, from a weather reanalysis: yearly mean and standard deviation of
        temperature, wind speed perpendicular to the cable, snow depth, sunshine duration
    * - ``vibration_model``
      - Probability of harmful aeolian vibrations on each span, computed by a separate model
    * - ``notices``
      - Maintenance notices: span, date and code (``BROKEN_STRAND``, ``VEGETATION``, ...)

Setting up the example database
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a real study, this step is replaced by a connection to your own database, for instance
``db = sqlite3.connect("assets.db")``. Here, an in-memory SQLite database is filled with
simulated data. The simulation itself is not part of the method, so you can skip the code of
this block:

.. plot::
    :context: reset
    :nofigs:

    >>> import sqlite3
    >>> from datetime import date
    >>> import numpy as np
    >>> import polars as pl
    >>> rng = np.random.default_rng(7)
    >>> ZONES = ["coastal", "plain", "mountain"]
    >>> zone_x, zone_y = np.array([20., 60., 90.]), np.array([60., 40., 80.])
    >>> zone_temp_mean, zone_temp_std = np.array([13., 11., 6.]), np.array([5., 7., 8.])
    >>> zone_wind, zone_snow = np.array([6.5, 4.5, 6.]), np.array([0., 5., 40.])
    >>> zone_sunshine = np.array([2100., 1900., 1700.])
    >>> n = 600
    >>> nature = rng.choice(["conductor", "ground_wire"], n, p=[0.6, 0.4])
    >>> technology = np.where(
    ...     nature == "conductor",
    ...     rng.choice(["AAAC", "ACSR"], n), rng.choice(["GSW", "OPGW"], n),
    ... )
    >>> zone = rng.choice(ZONES, n)
    >>> k = np.array([ZONES.index(z) for z in zone])
    >>> install_year = rng.integers(1955, 2019, n)
    >>> install_month = rng.integers(1, 13, n)
    >>> install_date = ((install_year - 1970) * 12 + install_month - 1).astype(
    ...     "datetime64[M]"
    ... ).astype("datetime64[D]")
    >>> orientation = rng.uniform(0., np.pi, n)
    >>> section_temp_mean = zone_temp_mean[k] + rng.normal(0., 2., n)
    >>> section_temp_std = zone_temp_std[k] + rng.normal(0., 1.5, n)
    >>> section_wind = zone_wind[k] * np.abs(np.sin(orientation - 0.8))
    >>> section_snow = (zone_snow[k] + rng.normal(0., 15., n)).clip(0.)
    >>> section_sunshine = zone_sunshine[k] + rng.normal(0., 150., n)
    >>> nb_spans = rng.integers(3, 13, n)
    >>> s = np.repeat(np.arange(n), nb_spans)
    >>> m = len(s)
    >>> first = np.repeat(np.cumsum(nb_spans) - nb_spans, nb_spans)
    >>> rank = np.arange(m) - first
    >>> span_length = rng.normal(400., 80., m).clip(150., 700.).round(1)
    >>> elevation_diff = np.abs(
    ...     rng.normal(0., np.where(zone[s] == "mountain", 60., 12.))
    ... ).round(1)
    >>> anchor_to = (rng.random(m) < 0.15) | (rank == nb_spans[s] - 1)
    >>> anchor_from = np.where(rank == 0, True, np.roll(anchor_to, 1))
    >>> nb_anchor_towers = anchor_from.astype(int) + anchor_to.astype(int)
    >>> cumulated = np.cumsum(span_length)
    >>> distance = (cumulated - np.concatenate([[0.], cumulated])[first]) / 1000.
    >>> x = (zone_x[k][s] + rng.normal(0., 8., n)[s] + np.cos(orientation[s]) * distance).round(2)
    >>> y = (zone_y[k][s] + rng.normal(0., 8., n)[s] + np.sin(orientation[s]) * distance).round(2)
    >>> temp_mean = (section_temp_mean[s] + rng.normal(0., 0.3, m)).round(2)
    >>> temp_std = (section_temp_std[s] + rng.normal(0., 0.3, m)).round(2)
    >>> wind_perp = (section_wind[s] + rng.normal(0., 0.7, m)).clip(0.).round(2)
    >>> snow_depth = (section_snow[s] + rng.normal(0., 2., m)).clip(0.).round(1)
    >>> sunshine = (section_sunshine[s] + rng.normal(0., 20., m)).round(0)
    >>> p_vibration = (1. / (1. + np.exp(
    ...     -0.6 * (wind_perp - 4.) - 0.006 * (span_length - 400.) + rng.normal(0., 0.8, m)
    ... ))).round(3)
    >>> def std(values):
    ...     return (values - values.mean()) / values.std(ddof=1)
    >>> ground_wire = nature[s] == "ground_wire"
    >>> log_hazard_ratio = (
    ...     1.0 * nb_anchor_towers + 0.6 * std(p_vibration) + 0.3 * std(wind_perp)
    ...     + 0.25 * std(elevation_diff) + 0.15 * std(span_length)
    ...     + np.where(ground_wire, 0.8 * std(snow_depth), 0.8 * std(temp_std))
    ... )
    >>> lifetime = np.minimum(
    ...     np.where(ground_wire, 65., 80.)
    ...     * (-np.log(rng.random(m)) / np.exp(log_hazard_ratio)) ** (1 / 3),
    ...     150.,
    ... )
    >>> event_date = install_date[s] + np.floor(lifetime * 365.25).astype("timedelta64[D]")
    >>> event_year = event_date.astype("datetime64[Y]")
    >>> day_of_year = (event_date - event_year.astype("datetime64[D]")).astype(int) + 1
    >>> year = event_year.astype(int) + 1970 + day_of_year / 366.
    >>> extraction = np.datetime64("2025-03-01")
    >>> recorded = (year >= 1995) & (event_date < extraction) & (
    ...     rng.random(m) < np.where(year >= 2005, 1., 0.4 + 0.06 * (year - 1995))
    ... )
    >>> follow_up = recorded & (rng.random(m) < 0.1)
    >>> follow_up_date = event_date[follow_up] + rng.integers(
    ...     30, 900, follow_up.sum()
    ... ).astype("timedelta64[D]")
    >>> other_span = rng.integers(0, m, 1500)
    >>> other_date = np.datetime64("1995-01-01") + rng.integers(0, 30 * 365, 1500).astype(
    ...     "timedelta64[D]"
    ... )
    >>> other_code = rng.choice(["VEGETATION", "INSULATOR", "CORROSION"], 1500)
    >>> notice_span = np.concatenate([np.arange(m)[recorded], np.arange(m)[follow_up], other_span])
    >>> notice_date = np.concatenate([event_date[recorded], follow_up_date, other_date])
    >>> notice_code = np.concatenate([
    ...     np.full(recorded.sum() + follow_up.sum(), "BROKEN_STRAND"), other_code
    ... ])
    >>> kept = notice_date < extraction
    >>> notice_span, notice_date, notice_code = (
    ...     notice_span[kept], notice_date[kept], notice_code[kept]
    ... )
    >>> missing_span = rng.random(len(notice_span)) < 0.03
    >>> missing_date = rng.random(n) < 0.03
    >>> db = sqlite3.connect(":memory:")
    >>> def create_table(name, columns):
    ...     values = [
    ...         [None if v is None else v.item() if hasattr(v, "item") else v for v in row]
    ...         for row in zip(*columns.values())
    ...     ]
    ...     _ = db.execute(f"CREATE TABLE {name} ({', '.join(columns)})")
    ...     _ = db.executemany(
    ...         f"INSERT INTO {name} VALUES ({', '.join('?' * len(columns))})", values
    ...     )
    >>> create_table("sections", {
    ...     "section_id": np.arange(n), "nature": nature, "technology": technology,
    ...     "zone": zone,
    ...     "install_date": [None if missing else str(d)
    ...                      for d, missing in zip(install_date, missing_date)],
    ... })
    >>> create_table("spans", {
    ...     "span_id": np.arange(m), "section_id": s, "span_length_m": span_length,
    ...     "elevation_diff_m": elevation_diff, "nb_anchor_towers": nb_anchor_towers,
    ...     "x": x, "y": y,
    ... })
    >>> create_table("climate", {
    ...     "span_id": np.arange(m), "temp_mean": temp_mean, "temp_std": temp_std,
    ...     "wind_perp": wind_perp, "snow_depth": snow_depth, "sunshine": sunshine,
    ... })
    >>> create_table("vibration_model", {"span_id": np.arange(m), "p_vibration": p_vibration})
    >>> create_table("notices", {
    ...     "notice_id": np.arange(len(notice_span)),
    ...     "span_id": [None if missing else span
    ...                 for span, missing in zip(notice_span, missing_span)],
    ...     "notice_date": [str(d) for d in notice_date], "code": notice_code,
    ... })

Once connected, `Polars <https://pola.rs/>`_ reads the result of any SQL query into a
dataframe with ``pl.read_database``. A first query gives the size of each table:

.. plot::
    :context: close-figs
    :nofigs:

    >>> for table in ("sections", "spans", "notices"):
    ...     print(table, pl.read_database(f"SELECT COUNT(*) FROM {table}", db).item())
    sections 600
    spans 4539
    notices 2595

Checking the mandatory data
---------------------------

Two pieces of data are mandatory for a survival study, and the study cannot go further without
them:

- the **notices of the event**, attached to a unit, to date the events;
- the **installation dates** of the units, to turn dates into ages.

Start by listing the notice codes, to find the one that describes the event, and count the
notices that cannot be used because they are not attached to a span. Each row reads
``(code, number of notices, number of notices without span)``:

.. plot::
    :context: close-figs
    :nofigs:

    >>> pl.read_database(
    ...     """
    ...     SELECT code, COUNT(*) AS n, SUM(span_id IS NULL) AS without_span
    ...     FROM notices GROUP BY code ORDER BY n DESC
    ...     """,
    ...     db,
    ... ).rows()
    [('BROKEN_STRAND', 1095, 39), ('VEGETATION', 506, 14), ('INSULATOR', 502, 9), ('CORROSION', 492, 21)]

The code of the event is ``BROKEN_STRAND``. About 4 % of its notices have no span, and cannot
be used. Then count the sections without an installation date:

.. plot::
    :context: close-figs
    :nofigs:

    >>> pl.read_database(
    ...     "SELECT COUNT(*) FROM sections WHERE install_date IS NULL", db
    ... ).item()
    17

These rows are dropped. Check that the share of dropped data stays small, and that it does not
concentrate on a technology or a zone: otherwise, the study would be biased.

Choosing the observation window
-------------------------------

Maintenance notices are rarely reliable over the whole history of the database: old notices
were often recorded on paper and only partly digitized. Plot the number of notices of the event
per year:

.. plot::
    :context: close-figs

    >>> import matplotlib.pyplot as plt
    >>> per_year = pl.read_database(
    ...     """
    ...     SELECT CAST(strftime('%Y', notice_date) AS INTEGER) AS year, COUNT(*) AS n
    ...     FROM notices WHERE code = 'BROKEN_STRAND' GROUP BY year
    ...     """,
    ...     db,
    ... )
    >>> fig, ax = plt.subplots(figsize=(10, 4))
    >>> _ = ax.bar(per_year["year"], per_year["n"])
    >>> _ = ax.axvspan(2004.5, 2024.5, color="C2", alpha=0.15, label="observation window")
    >>> _ = ax.set_xlabel("Year of the notice")
    >>> _ = ax.set_ylabel("Number of broken strand notices")
    >>> _ = ax.legend(loc="upper left")
    >>> plt.show()

The number of notices grows steadily until 2005, then stays at a level consistent with the
aging of the fleet: notices are reliable **from 2005**. The extraction was made in March 2025,
so 2025 is incomplete and the window stops **at the end of 2024**. The window has two
consequences on the data (see :doc:`../user_guides/unique_events/censoring_and_truncation`):

- units installed before 2005 only enter the observation at their age in 2005: they are
  **left-truncated**, and this age is their ``entry``;
- units without a broken strand at the end of 2024 are **right-censored** at their age at that
  date.

Units with a notice before 2005 had the event before the window opened: they are removed.
Units with an unrecorded event before 2005 cannot be detected, which is a limit of any window
starting after the installation of the fleet.

Building the lifetime data
--------------------------

A single query joins the description of the spans, their climate and the output of the
vibration model, and takes the **first** broken strand notice of each span with ``MIN``:
several notices can describe the same span, for instance a follow-up after the repair. Rows
with a missing span or installation date are dropped by the joins and the ``WHERE`` clauses.
SQLite stores dates as text, so they are parsed once read:

.. plot::
    :context: close-figs
    :nofigs:

    >>> query = """
    ... SELECT s.span_id, s.section_id, c.nature, c.technology, c.zone, c.install_date,
    ...        s.x, s.y, s.span_length_m AS length_m, s.elevation_diff_m, s.nb_anchor_towers,
    ...        w.temp_mean, w.temp_std, w.wind_perp, w.snow_depth, w.sunshine, v.p_vibration,
    ...        n.first_notice
    ... FROM spans s
    ... JOIN sections c ON c.section_id = s.section_id
    ... JOIN climate w ON w.span_id = s.span_id
    ... JOIN vibration_model v ON v.span_id = s.span_id
    ... LEFT JOIN (
    ...     SELECT span_id, MIN(notice_date) AS first_notice FROM notices
    ...     WHERE code = 'BROKEN_STRAND' AND span_id IS NOT NULL
    ...     GROUP BY span_id
    ... ) n ON n.span_id = s.span_id
    ... WHERE c.install_date IS NOT NULL
    ... ORDER BY s.span_id
    ... """
    >>> raw = pl.read_database(query, db).with_columns(
    ...     pl.col("install_date", "first_notice").str.to_date(),
    ...     pl.col("nb_anchor_towers").cast(pl.Float64),
    ... )

The section mesh is built from the same rows. Each section takes the first notice of all its
spans. Local covariates are aggregated: the anchor towers and the lengths are summed, the
other covariates are averaged:

.. plot::
    :context: close-figs
    :nofigs:

    >>> COVARIATES = [
    ...     "nb_anchor_towers", "elevation_diff_m", "length_m", "temp_mean", "temp_std",
    ...     "wind_perp", "snow_depth", "sunshine", "p_vibration",
    ... ]
    >>> raw_sections = raw.group_by("section_id", maintain_order=True).agg(
    ...     pl.col("nature", "technology", "zone", "install_date").first(),
    ...     pl.col("first_notice").min(),
    ...     pl.col("nb_anchor_towers", "length_m").sum(),
    ...     pl.col("elevation_diff_m", "temp_mean", "temp_std", "wind_perp", "snow_depth",
    ...            "sunshine", "p_vibration").mean(),
    ... )

The same function then turns dates into ages, in years, for both meshes. It applies the
observation window: it removes the units with an event before 2005, computes ``entry`` for
the units installed before 2005, and censors the others at the end of 2024. The resulting
``time``, ``event`` and ``entry`` columns are the ones AssetLife looks for in a dataframe:

.. plot::
    :context: close-figs
    :nofigs:

    >>> START, END = date(2005, 1, 1), date(2024, 12, 31)
    >>> def years_since_installation(day):
    ...     return (day - pl.col("install_date")).dt.total_days() / 365.25
    >>> def to_lifetime_data(df):
    ...     return (
    ...         df.filter(pl.col("first_notice").is_null() | (pl.col("first_notice") >= START))
    ...         .with_columns(event=pl.col("first_notice").is_not_null()
    ...                       & (pl.col("first_notice") <= END))
    ...         .with_columns(
    ...             time=years_since_installation(
    ...                 pl.when("event").then("first_notice").otherwise(pl.lit(END))
    ...             ),
    ...             entry=years_since_installation(pl.lit(START)).clip(lower_bound=0.),
    ...         )
    ...         .filter(pl.col("time") > pl.col("entry"))
    ...     )
    >>> spans_data = to_lifetime_data(raw)
    >>> sections_data = to_lifetime_data(raw_sections)
    >>> for mesh, data in (("span", spans_data), ("section", sections_data)):
    ...     print(mesh, data.group_by("nature").agg(
    ...         size=pl.len(), events=pl.col("event").sum()
    ...     ).sort("nature").rows())
    span [('conductor', 2518, 399), ('ground_wire', 1724, 348)]
    section [('conductor', 267, 124), ('ground_wire', 181, 100)]

The span mesh has about ten times more units than the section mesh, with a lower share of
units having the event, since each span covers a much shorter length of cable.

Descriptive analysis
--------------------

Before any model, look at the data. The histograms below check the installation years, the
technologies, where the events are located, and the map of the observations:

.. plot::
    :context: close-figs

    >>> fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    >>> for nature, color in (("conductor", "C0"), ("ground_wire", "C1")):
    ...     d = sections_data.filter(pl.col("nature") == nature)
    ...     _ = axes[0, 0].hist(d["install_date"].dt.year(), bins=range(1955, 2020, 5),
    ...                         alpha=0.6, color=color, label=nature)
    >>> _ = axes[0, 0].set_xlabel("Installation year")
    >>> _ = axes[0, 0].set_ylabel("Number of sections")
    >>> _ = axes[0, 0].legend()
    >>> counts = sections_data.group_by("technology").len().sort("technology")
    >>> _ = axes[0, 1].bar(counts["technology"], counts["len"],
    ...                    color=["C0", "C0", "C1", "C1"])
    >>> _ = axes[0, 1].set_ylabel("Number of sections")
    >>> _ = axes[0, 1].set_title("Technologies (conductors in blue, ground wires in orange)")
    >>> broken = spans_data.filter("event")
    >>> for i, (nature, color) in enumerate((("conductor", "C0"), ("ground_wire", "C1"))):
    ...     counts = [broken.filter((pl.col("zone") == z) & (pl.col("nature") == nature)).height
    ...               for z in ZONES]
    ...     _ = axes[1, 0].bar(np.arange(3) + 0.4 * i - 0.2, counts, width=0.4, color=color,
    ...                        label=nature)
    >>> _ = axes[1, 0].set_xticks(range(3), ZONES)
    >>> _ = axes[1, 0].set_xlabel("Zone")
    >>> _ = axes[1, 0].set_ylabel("Number of broken strands in the window")
    >>> _ = axes[1, 0].legend(loc="upper left")
    >>> _ = axes[1, 1].scatter(spans_data["x"], spans_data["y"], s=2, color="lightgray",
    ...                        label="span")
    >>> _ = axes[1, 1].scatter(broken["x"], broken["y"], s=6, color="C3",
    ...                        label="broken strand")
    >>> _ = axes[1, 1].set_xlabel("x (km)")
    >>> _ = axes[1, 1].set_ylabel("y (km)")
    >>> _ = axes[1, 1].legend()
    >>> fig.tight_layout()
    >>> plt.show()

Climate covariates are often correlated with each other, since they all depend on the zone.
Strong correlations make the effects of the covariates hard to separate, so check them before
fitting a model:

.. plot::
    :context: close-figs

    >>> corr = spans_data.select(COVARIATES).corr().to_numpy()
    >>> fig, ax = plt.subplots(figsize=(8, 7))
    >>> image = ax.imshow(corr, cmap="RdBu_r", vmin=-1., vmax=1.)
    >>> _ = ax.set_xticks(range(len(COVARIATES)), COVARIATES, rotation=90)
    >>> _ = ax.set_yticks(range(len(COVARIATES)), COVARIATES)
    >>> for i in range(len(COVARIATES)):
    ...     for j in range(len(COVARIATES)):
    ...         _ = ax.text(j, i, f"{round(corr[i, j], 1) + 0.:.1f}", ha="center",
    ...                     va="center", fontsize=8)
    >>> _ = fig.colorbar(image)
    >>> fig.tight_layout()
    >>> plt.show()

The temperature, the snow, the sunshine and the elevation difference are moderately
correlated, because the mountain zone is colder, snowier and steeper. The wind and the output
of the vibration model are strongly correlated (0.8), since the model uses the wind: their
effects will be hard to tell apart.

Survival analysis with Kaplan-Meier
-----------------------------------

The Kaplan-Meier estimator (see :doc:`../user_guides/unique_events/non_parametric_models`)
gives the probability that a unit has no broken strand up to a given age, without assuming
any shape. It reads the ``time``, ``event`` and ``entry`` columns of the dataframe, and so
accounts for the censoring and the truncation defined by the window. Start with the cable
nature, for both meshes:

.. plot::
    :context: close-figs

    >>> from assetlife.lifetime_models import KaplanMeier
    >>> def kaplan_meier(data, ax, column):
    ...     for value in sorted(data[column].unique()):
    ...         km = KaplanMeier(data.filter(pl.col(column) == value))
    ...         _ = km.plot("sf", ax=ax, label=value)
    ...     _ = ax.set_xlabel("Age (years)")
    ...     _ = ax.set_ylabel("Probability of no broken strand")
    ...     _ = ax.legend()
    >>> fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    >>> kaplan_meier(spans_data, ax1, "nature")
    >>> _ = ax1.set_title("Span mesh")
    >>> kaplan_meier(sections_data, ax2, "nature")
    >>> _ = ax2.set_title("Section mesh")
    >>> plt.show()

At the span mesh, ground wires get their first broken strand earlier than conductors. As
expected, the curves of the sections drop much faster than those of the spans: a section has
many spans, and its first broken strand is the first one among all of them. At this mesh, the
difference between the natures shrinks and the confidence bands overlap: there are ten times
fewer units.

The same estimator then compares the technologies and the zones, at the span mesh:

.. plot::
    :context: close-figs

    >>> fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    >>> kaplan_meier(spans_data, ax1, "technology")
    >>> _ = ax1.set_title("By technology")
    >>> kaplan_meier(spans_data, ax2, "zone")
    >>> _ = ax2.set_title("By zone")
    >>> plt.show()

The technologies differ little, apart from the galvanized steel ground wires (GSW), slightly
below the others: the technology does not explain much beyond the nature. The zones differ
much more: spans in the mountain zone get broken strands far earlier. Kaplan-Meier curves only
compare one factor at a time, and the zones differ by several climate variables at once: a
regression is needed to separate them.

Adding covariates
-----------------

The covariates come from the mechanisms of broken strands. Some describe the line itself,
some its environment, and one comes from a separate model:

.. list-table::
    :header-rows: 1
    :widths: 22 40 38

    * - Covariate
      - Description
      - Why it may matter
    * - ``nb_anchor_towers``
      - Number of anchor towers at the ends of the span (summed over the section)
      - Broken strands are known to occur near the clamps of anchor towers
    * - ``elevation_diff_m``
      - Elevation difference between the two towers, in m
      - Unbalanced tensions on the clamps
    * - ``length_m``
      - Span length, or section length, in m
      - Longer spans vibrate at lower frequencies, with larger amplitudes
    * - ``temp_mean``
      - Yearly mean temperature, in °C
      - Corrosion, creep
    * - ``temp_std``
      - Standard deviation of the temperature over the year, in °C
      - Thermal cycling of the wires
    * - ``wind_perp``
      - Mean wind speed perpendicular to the cable, in m/s
      - Aeolian vibrations and galloping
    * - ``snow_depth``
      - Mean snow depth in winter, in cm
      - Snow and ice loads
    * - ``sunshine``
      - Yearly sunshine duration, in h
      - Heating of the cable, ageing of the grease
    * - ``p_vibration``
      - Probability of harmful aeolian vibrations, computed by a separate model
      - Fatigue of the strands

The covariates have different units, so their coefficients cannot be compared as is. They are
**standardized** within each fitted dataset: a one-unit change then means a change of one
standard deviation, and the coefficients become comparable (see
:doc:`../user_guides/unique_events/parametric_regressions`).

Hazard ratios with the Cox model
--------------------------------

The Cox model (see :doc:`../user_guides/unique_events/semi_parametric_regressions`) estimates
the effect of the covariates without assuming the shape of the baseline hazard, which is
convenient at this exploratory stage. The function below standardizes the covariates, fits the
model with ``entry`` for the truncation, and returns for each covariate:

- the coefficient, on the log-hazard scale, and its standard error, from the covariance matrix
  of the fit;
- the **hazard ratio** :math:`HR = e^{\beta}` and its 95 % confidence interval
  :math:`e^{\beta \pm 1.96 \, \sigma}`: one standard deviation more of the covariate
  multiplies the hazard of a broken strand by :math:`HR`, all others held fixed;
- the Wald statistic :math:`z = \beta / \sigma`: a covariate with :math:`|z| > 1.96` has a
  significant effect at the 5 % level.

.. plot::
    :context: close-figs
    :nofigs:

    >>> from assetlife.lifetime_models import SemiParametricProportionalHazard
    >>> def cox(data):
    ...     standardized = data.with_columns(
    ...         (pl.col(c) - pl.col(c).mean()) / pl.col(c).std() for c in COVARIATES
    ...     )
    ...     model = SemiParametricProportionalHazard(standardized, COVARIATES)
    ...     coef = model.get_params()
    ...     se = np.sqrt(np.diag(model.fitting_results.covariance_matrix))
    ...     return pl.DataFrame({
    ...         "covariate": COVARIATES, "coef": coef, "se": se, "hr": np.exp(coef),
    ...         "hr_low": np.exp(coef - 1.96 * se), "hr_high": np.exp(coef + 1.96 * se),
    ...         "z": coef / se,
    ...     })
    >>> results = {
    ...     (mesh, nature): cox(data.filter(pl.col("nature") == nature))
    ...     for mesh, data in (("span", spans_data), ("section", sections_data))
    ...     for nature in ("conductor", "ground_wire")
    ... }
    >>> results["span", "conductor"].with_columns(pl.selectors.float().round(2))
    shape: (9, 7)
    ┌──────────────────┬───────┬──────┬──────┬────────┬─────────┬───────┐
    │ covariate        ┆ coef  ┆ se   ┆ hr   ┆ hr_low ┆ hr_high ┆ z     │
    │ ---              ┆ ---   ┆ ---  ┆ ---  ┆ ---    ┆ ---     ┆ ---   │
    │ str              ┆ f64   ┆ f64  ┆ f64  ┆ f64    ┆ f64     ┆ f64   │
    ╞══════════════════╪═══════╪══════╪══════╪════════╪═════════╪═══════╡
    │ nb_anchor_towers ┆ 0.23  ┆ 0.05 ┆ 1.25 ┆ 1.14   ┆ 1.38    ┆ 4.76  │
    │ elevation_diff_m ┆ 0.17  ┆ 0.05 ┆ 1.18 ┆ 1.07   ┆ 1.31    ┆ 3.24  │
    │ length_m         ┆ 0.12  ┆ 0.06 ┆ 1.13 ┆ 1.01   ┆ 1.26    ┆ 2.08  │
    │ temp_mean        ┆ -0.01 ┆ 0.07 ┆ 0.99 ┆ 0.86   ┆ 1.15    ┆ -0.08 │
    │ temp_std         ┆ 0.27  ┆ 0.06 ┆ 1.31 ┆ 1.18   ┆ 1.46    ┆ 4.85  │
    │ wind_perp        ┆ 0.07  ┆ 0.09 ┆ 1.07 ┆ 0.9    ┆ 1.28    ┆ 0.78  │
    │ snow_depth       ┆ -0.07 ┆ 0.07 ┆ 0.93 ┆ 0.81   ┆ 1.07    ┆ -1.02 │
    │ sunshine         ┆ -0.02 ┆ 0.06 ┆ 0.98 ┆ 0.86   ┆ 1.1     ┆ -0.39 │
    │ p_vibration      ┆ 0.23  ┆ 0.09 ┆ 1.26 ┆ 1.05   ┆ 1.5     ┆ 2.5   │
    └──────────────────┴───────┴──────┴──────┴────────┴─────────┴───────┘
    >>> results["span", "ground_wire"].with_columns(pl.selectors.float().round(2))
    shape: (9, 7)
    ┌──────────────────┬───────┬──────┬──────┬────────┬─────────┬───────┐
    │ covariate        ┆ coef  ┆ se   ┆ hr   ┆ hr_low ┆ hr_high ┆ z     │
    │ ---              ┆ ---   ┆ ---  ┆ ---  ┆ ---    ┆ ---     ┆ ---   │
    │ str              ┆ f64   ┆ f64  ┆ f64  ┆ f64    ┆ f64     ┆ f64   │
    ╞══════════════════╪═══════╪══════╪══════╪════════╪═════════╪═══════╡
    │ nb_anchor_towers ┆ 0.23  ┆ 0.05 ┆ 1.26 ┆ 1.14   ┆ 1.39    ┆ 4.48  │
    │ elevation_diff_m ┆ 0.06  ┆ 0.05 ┆ 1.07 ┆ 0.96   ┆ 1.18    ┆ 1.22  │
    │ length_m         ┆ 0.11  ┆ 0.06 ┆ 1.12 ┆ 0.99   ┆ 1.26    ┆ 1.82  │
    │ temp_mean        ┆ -0.08 ┆ 0.07 ┆ 0.92 ┆ 0.8    ┆ 1.06    ┆ -1.11 │
    │ temp_std         ┆ -0.05 ┆ 0.06 ┆ 0.95 ┆ 0.84   ┆ 1.08    ┆ -0.74 │
    │ wind_perp        ┆ 0.27  ┆ 0.1  ┆ 1.31 ┆ 1.08   ┆ 1.6     ┆ 2.75  │
    │ snow_depth       ┆ 0.19  ┆ 0.07 ┆ 1.2  ┆ 1.05   ┆ 1.38    ┆ 2.64  │
    │ sunshine         ┆ 0.04  ┆ 0.08 ┆ 1.04 ┆ 0.9    ┆ 1.21    ┆ 0.52  │
    │ p_vibration      ┆ 0.16  ┆ 0.1  ┆ 1.17 ┆ 0.96   ┆ 1.43    ┆ 1.57  │
    └──────────────────┴───────┴──────┴──────┴────────┴─────────┴───────┘

For conductors, one standard deviation more of the temperature amplitude multiplies the hazard
of a broken strand by 1.31, with a 95 % confidence interval of 1.18 to 1.46. For ground wires,
the same change has no significant effect (:math:`|z| = 0.74`).

.. note::

    The standard errors are computed from ``fitting_results.covariance_matrix``.
    ``fitting_results.se`` and ``fitting_results.ci`` are not filled after a Cox fit in the
    current version of AssetLife.

Ranking the covariates
----------------------

Two figures rank the covariates. The size of the hazard ratio says how strong an effect is, and
the Wald statistic how sure we are that it exists. The forest plot below shows both at once,
for the span mesh: each point is a hazard ratio, each bar its 95 % confidence interval, and a
bar that does not cross 1 is a significant effect. Covariates are sorted by :math:`|z|`, the
most influential at the top:

.. plot::
    :context: close-figs

    >>> fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    >>> for ax, nature in zip(axes, ("conductor", "ground_wire")):
    ...     r = results["span", nature].sort(pl.col("z").abs())
    ...     _ = ax.errorbar(
    ...         r["hr"], range(r.height),
    ...         xerr=[r["hr"] - r["hr_low"], r["hr_high"] - r["hr"]],
    ...         fmt="o", color="C0" if nature == "conductor" else "C1", capsize=3,
    ...     )
    ...     _ = ax.axvline(1., color="gray", linestyle="--")
    ...     _ = ax.set_yticks(range(r.height), r["covariate"])
    ...     _ = ax.set_xlabel("Hazard ratio per standard deviation")
    ...     _ = ax.set_title(f"{nature}, span mesh")
    >>> fig.tight_layout()
    >>> plt.show()

The ranking reads as a list of priorities: for each nature, the first covariates are the ones
to look at first, both to understand the mechanism and to target inspections. For conductors,
the temperature amplitude and the anchor towers come first, followed by the elevation
difference, the vibration model and the span length. For ground wires, the anchor towers come
first, followed by the perpendicular wind and the snow depth.

Conclusions per cable nature and mesh
-------------------------------------

Fitting the same model on each combination of cable nature and mesh tells which effects hold
everywhere and which are specific. The heatmap below shows the hazard ratio of each covariate
in each case; a star marks a significant effect (:math:`|z| > 1.96`):

.. plot::
    :context: close-figs

    >>> cases = list(results)
    >>> hr = np.column_stack([results[case]["hr"] for case in cases])
    >>> significant = np.column_stack([results[case]["z"].abs() > 1.96 for case in cases])
    >>> fig, ax = plt.subplots(figsize=(9, 7))
    >>> image = ax.imshow(np.log(hr), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    >>> _ = ax.set_xticks(
    ...     range(len(cases)), [f"{n.replace('_', ' ')}\n{m}" for m, n in cases], fontsize=8
    ... )
    >>> _ = ax.set_yticks(range(len(COVARIATES)), COVARIATES)
    >>> for i in range(len(COVARIATES)):
    ...     for j in range(len(cases)):
    ...         star = "*" if significant[i, j] else ""
    ...         _ = ax.text(j, i, f"{hr[i, j]:.2f}{star}", ha="center", va="center",
    ...                     fontsize=9)
    >>> _ = fig.colorbar(image, label="log hazard ratio")
    >>> fig.tight_layout()
    >>> plt.show()

Counting the cases where each covariate is significant separates the general effects from the
specific ones:

.. plot::
    :context: close-figs
    :nofigs:

    >>> nb_cases = significant.sum(axis=1)
    >>> for i in np.argsort(-nb_cases, kind="stable"):
    ...     print(f"{COVARIATES[i]:<18}{nb_cases[i]}")
    nb_anchor_towers  2
    length_m          2
    temp_std          2
    elevation_diff_m  1
    wind_perp         1
    snow_depth        1
    p_vibration       1
    temp_mean         0
    sunshine          0

No covariate is significant in all four cases, mostly because nothing is significant for the
ground wires at the section mesh.

The conclusions of this study, per cable nature and per mesh, are:

.. list-table::
    :header-rows: 1
    :widths: 22 39 39

    * - Case
      - Influential covariates
      - Reading
    * - Conductor, span mesh
      - ``temp_std``, ``nb_anchor_towers``, ``elevation_diff_m``, ``p_vibration``,
        ``length_m``
      - Thermal cycling and the fatigue at the clamps dominate
    * - Ground wire, span mesh
      - ``nb_anchor_towers``, ``wind_perp``, ``snow_depth``
      - Ground wires sit at the top of the towers, exposed to wind and snow loads
    * - Conductor, section mesh
      - ``temp_std``, ``length_m``
      - Only the large-scale effects remain, and longer sections expose more spans
    * - Ground wire, section mesh
      - None
      - Too few sections to conclude

Several lessons hold across the cases:

- **The anchor towers matter for all cables.** They are the only covariate significant for both
  natures at the span mesh, which matches the known mechanism of broken strands near the
  clamps. Spans next to anchor towers are the first to inspect, whatever the cable.
- **Vibrations matter for all cables too, under two names.** The vibration model is significant
  for conductors, the perpendicular wind for ground wires. Both covariates describe the same
  mechanism and are strongly correlated, so the model keeps one or the other: read them
  together, not separately.
- **Some effects are specific to a nature.** The temperature amplitude only matters for
  conductors, which carry the current and heat up with the load: it is the most robust
  conductor-specific factor, significant at both meshes. The snow depth only matters for ground
  wires.
- **The zone itself explains nothing.** The mean temperature and the sunshine are never
  significant: the mountain zone has more broken strands, as Kaplan-Meier showed, because it
  is steeper, snowier and has larger temperature amplitudes.
- **Local factors need a fine mesh.** At the section mesh, there are ten times fewer units and
  the local covariates are averaged over many spans, so only the strongest effects survive.
  Study the factors at the span mesh, and use the section mesh for decisions taken at the
  scale of a section, like a replacement.

Limits and next steps
---------------------

- **Unrecorded events before the window.** A span whose first broken strand was not recorded
  before 2005 enters the study as if it had none. The more reliable the old notices, the
  smaller this bias.
- **Correlated covariates.** Climate covariates depend on the zone and on each other. When two
  covariates are strongly correlated, their individual effects are uncertain even if their
  joint effect is clear: keep one of them, or combine them.
- **Shared environment.** Spans of the same section share their cable and their climate, so
  they are not fully independent. The standard errors of the span mesh are therefore somewhat
  optimistic.
- **Proportional hazards.** The Cox model assumes that each covariate multiplies the hazard by
  the same factor at every age. Compare the Kaplan-Meier curves of groups of units, for
  instance the quartiles of a covariate: curves that cross are a warning sign.

Once the influential covariates are known, the study can go further: fit a
:py:class:`~assetlife.lifetime_models.ParametricProportionalHazard` with them, then
``freeze`` it for each span to compute its probability of a broken strand over the next years,
and rank the spans to inspect first (see :doc:`risk_prioritisation`).
