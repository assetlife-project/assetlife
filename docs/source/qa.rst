Q&A
===

Short answers to questions that come up often.

.. contents::
    :local:
    :backlinks: none

1. What is censoring or truncation?
-----------------------------------

Lifetime data rarely reads "the event occurred after :math:`t` units of time". Two
observation effects make records less direct:

- **censoring**: the asset is in the data, but it was still working when the observation 
  ended (*right-censoring*): its lifetime is only known to be longer than the observed duration.
- **truncation**: most of the time, observation started when the asset was already in service 
  (*left-truncation*): it is only seen because it survived until then, and assets that failed 
  earlier are missing entirely.

In AssetLife they are encoded by the ``time``, ``event`` and ``entry`` columns of the dataset. 
See :doc:`user_guides/unique_events/censoring_and_truncation` for more information.

2. What does a confidence interval tell me?
-------------------------------------------

The confidence intervals (CI) describe the uncertainty that comes from the **data**, not from 
the underlying model. The width of the band reflects the amount of information in the data. 
Few assets, few observed events or heavy censoring widen it.

For a parametric CI, it *assumes that the chosen model is the right one*. It does not cover 
the error of picking the wrong distribution: a narrow band around a Weibull fit says nothing 
about whether a Weibull is appropriate. For that, compare the AIC of different models.

3. How do I read a Kaplan-Meier curve?
--------------------------------------

The Kaplan-Meier curve estimates the survival function :math:`S(t)`: the probability that an 
asset has not yet experienced the event at age :math:`t`. It starts at 1 and can only decrease.

It has the following characteristics:

- **Step function:** the curve only drops at ages where an event was observed, and stays flat in
  between. Censored assets never create a step, but they leave the at-risk set: the fewer assets 
  remain at risk, the larger each later step. Large steps therefore do not necessarily signal 
  a high failure rate.
- **Reading the values:** vertically, at age :math:`t`: the estimated proportion of assets 
  that reach age :math:`t` without the event. Horizontally, at level :math:`p`: the age by which 
  a proportion :math:`1 - p` of the assets have experienced the event. The confidence band tells 
  how precise each value is and widens where few assets are at risk, typically in the tail.
- **Final value:** the curve reaches zero only if the longest observed duration ends with an 
  event: at that age, every asset still at risk fails. If the longest duration is censored the 
  curve stops above zero at that age. The estimator says nothing beyond the last observed age: 
  it does not extrapolate. Answering questions past that age requires a parametric model, 
  see :doc:`user_guides/unique_events/distributions`.
- **Long plateaus:** a plateau is an age range without any observed event. The event may be rare
  at those ages and many assets are observed there: the plateau is informative and the confidence
  band stays narrow. Another option is that a few assets are observed at those ages: they are mostly 
  censored and the plateau then reflects missing information and the confidence band is wider.

4. Should I model unique events or recurrent events?
----------------------------------------------------

The choice depends on the question you want to answer, not on how often the event happens in
the data.

- **Unique events** (:doc:`user_guides/unique_events/index`): you study the time until *one*
  event of interest, which happens at most once per asset. The data is one duration per
  asset, from a time origin (typically the installation) to the event, possibly censored or
  truncated.
- **Recurrent events** (:doc:`user_guides/stochastic_processes/index`): you study the
  *sequence* of events an asset goes through. The data is the history of events of each
  asset.

An event that recurs in practice can still be modeled as a unique event, **as long as the
event of interest is the first occurrence and not the following ones**. Define the event as
"first occurrence", keep one duration per asset from its time origin to that first
occurrence, and leave the later occurrences out. Assets without any occurrence during the
observation are right-censored, as usual. This is what the :doc:`examples/broken_strands` 
example does: a cable can have several broken strands over its life, but the question is when 
the *first* one appears.

Switch to recurrent events when the following occurrences matter: counting the expected number 
of events over a horizon, calculating the cost of repeated repairs, or evaluating the 
long-term effect of not renewing *as good as new* the assets.
