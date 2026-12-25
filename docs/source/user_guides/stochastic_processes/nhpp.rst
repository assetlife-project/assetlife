Non-homogeneous Poisson process
===============================

A :doc:`renewal process <renewal_process>` assumes that each event is followed by a replacement:
the asset restarts *as good as new*. Many events are **repairs** though, and the repair
does not rejuvenate the asset. Take an SF6 circuit breaker whose seals slowly degrade: when gas
leaks, a technician refills it. Service is restored, but the leaking seal is still there, and the
asset restarts *as bad as old*. Such a repair is called **minimal**. Refills come back more and more 
often as the asset ages, without replacement.

The number of events :math:`N(t)` an asset goes through up to age :math:`t` can be modeled as a
**non-homogeneous Poisson process** (NHPP). Its pace is given by the **intensity**
:math:`\lambda(t)`. A constant intensity gives the (homogeneous) Poisson process. An 
increasing one describes an asset that is aging, the most common case in maintenance.

Repair histories
----------------

An NHPP is not fitted on one duration per asset but on the **sequence** of events observed on
each asset. This information comes as two tables:

* ``failures``: one row per event, with the asset ``id`` and its age ``time`` at the event;
* ``assets``: one row per asset, with its ``id`` and the ages ``start`` and ``end`` at which its
  observation began and ended. An asset without any event appears in this table only.

The *SF6 leaks* dataset, about SF6 refills of circuit breakers, is loaded directly in this format,
as two polars DataFrames:

>>> import numpy as np
>>> import polars as pl
>>> from assetlife.datasets import load_sf6_leaks
>>> failures, assets = load_sf6_leaks()
>>> failures.head(3)
shape: (3, 2)
┌─────┬────────┐
│ id  ┆ time   │
│ --- ┆ ---    │
│ i64 ┆ f64    │
╞═════╪════════╡
│ 4   ┆ 43.088 │
│ 4   ┆ 47.37  │
│ 4   ┆ 49.325 │
└─────┴────────┘
>>> assets.slice(3, 2)
shape: (2, 3)
┌─────┬───────┬──────┐
│ id  ┆ start ┆ end  │
│ --- ┆ ---   ┆ ---  │
│ i64 ┆ f64   ┆ f64  │
╞═════╪═══════╪══════╡
│ 3   ┆ 42.0  ┆ 51.0 │
│ 4   ┆ 42.0  ┆ 51.0 │
└─────┴───────┴──────┘

Equipment 3 was observed from 42 to 51 years without any refill. Equipment 4, observed over the
same ages, was refilled three times.

>>> assets.height, failures.height, failures["id"].n_unique()
(35695, 14154, 6329)

Out of 35,695 circuit breakers, 14,154 happened in total and 6,329 had at least one refill over 
their observation window.

Fitting
-------

The parameters are estimated by maximum likelihood. The intensity function is always the hazard 
function of a lifetime distribution (Weibull for instance):

>>> from assetlife.lifetime_models import Gompertz, Weibull
>>> from assetlife.stochastic_processes import NonHomogeneousPoissonProcess
>>> weibull_nhpp = NonHomogeneousPoissonProcess(Weibull()).fit(failures, assets)
>>> print(weibull_nhpp.fitting_results)
fitted params : [11.5486, 0.0211381]
AIC           : 51741.8
AICc          : 51741.8
BIC           : 51756.9
>>> nhpp = NonHomogeneousPoissonProcess(Gompertz()).fit(failures, assets)
>>> print(nhpp.fitting_results)
fitted params : [0.000101132, 0.194428]
AIC           : 50397.7
AICc          : 50397.7
BIC           : 50412.8

The Gompertz intensity fits better.

The intensity can also depend on covariates: in this case, the NHPP object is created on a 
:doc:`parametric regression <../unique_events/parametric_regressions>` such as
``ParametricProportionalHazard(Gompertz())``. You need to add covariates as columns of 
``assets`` dataframe and pass their names to ``fit`` as ``covar_columns``.

The intensity
-------------

``intensity`` and ``cumulative_intensity`` evaluate :math:`\lambda` and :math:`\Lambda`:

>>> np.round(nhpp.intensity(np.array([30., 40., 50.])), 3)
array([0.007, 0.047, 0.328])

The intensity is the instantaneous rate of events: over a short period :math:`\Delta t` around
age :math:`t`, the expected number of events is

.. math::

    \mathbb{E}[N(t + \Delta t) - N(t)] \approx \lambda(t) \, \Delta t

So, if the intensity stayed at its current value, an event would occur on average every
:math:`1 / \lambda(t)` years. A 30-year-old breaker needs about one refill every
:math:`1 / 0.007 \approx 150` years, a 50-year-old one about one every
:math:`1 / 0.328 \approx 3` years.

The cumulative intensity is the expected number of events up to :math:`t`,
:math:`\mathbb{E}[N(t)] = \Lambda(t)`. For a breaker aged 40, the expected number of refills 
over the next 10 years are:

>>> expected = nhpp.cumulative_intensity(50.) - nhpp.cumulative_intensity(40.)
>>> round(float(expected), 3)
1.445

This expected number is the area under the intensity between the two ages:

.. plot::
    :context: close-figs

    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from assetlife.datasets import load_sf6_leaks
    >>> from assetlife.lifetime_models import Gompertz, Weibull
    >>> from assetlife.stochastic_processes import NonHomogeneousPoissonProcess
    >>> failures, assets = load_sf6_leaks()
    >>> nhpp = NonHomogeneousPoissonProcess(Gompertz()).fit(failures, assets)
    >>> timeline = np.linspace(0., 55., 200)
    >>> _ = plt.plot(timeline, nhpp.intensity(timeline), label="Gompertz intensity")
    >>> window = np.linspace(40., 50., 50)
    >>> _ = plt.fill_between(
    ...     window, nhpp.intensity(window), alpha=0.3,
    ...     label="Λ(50) - Λ(40): expected refills between 40 and 50 years",
    ... )
    >>> _ = plt.xlabel("Age")
    >>> _ = plt.ylabel("Intensity (refills per year)")
    >>> _ = plt.legend(loc="upper left")
    >>> plt.show()

Counts per period
-----------------

Records sometimes give the number of events per period instead of their dates, for instance
from a yearly report. ``partial_observations`` takes these counts, one row per period. The
asset still appears in ``assets`` with its whole observation window, which the periods must
cover. With one more breaker, observed from 40 to 50 years, with one refill in the first 5 years
and two in the next 5:

>>> partial = pl.DataFrame({
...     "id": [35698, 35698], "start": [40., 45.], "end": [45., 50.], "count": [1, 2],
... })
>>> new_asset = pl.DataFrame({"id": [35698], "start": [40.], "end": [50.]})
>>> nhpp_partial = NonHomogeneousPoissonProcess(Gompertz()).fit(
...     failures, pl.concat([assets, new_asset]), partial_observations=partial
... )
>>> print(nhpp_partial.fitting_results)
fitted params : [0.000101162, 0.194425]
AIC           : 50402.2
AICc          : 50402.2
BIC           : 50417.3

An NHPP counts repairs but does not replace the asset. Deciding when replacing becomes cheaper 
than repairing is the subject of :doc:`../maintenance_policies/recurrent_events_policies`.
