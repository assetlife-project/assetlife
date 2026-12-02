"""Iterators for stochastic process sampling."""

from abc import ABC, abstractmethod
from typing import TypeVar, final, override

import numpy as np
import optype.numpy as onp
from numpy.lib import recfunctions as rfn

from ._base import StochasticDataIterator, TimeWindowObserver, _get_rvs_shape
from assetlife._rewards import compute_rewards, exp_discounting_factor
from assetlife._typing import CoercibleFloat64_1D, Seed
from assetlife.lifetime_models._base import (
    ParametricLifetimeModel,
)
from assetlife.stochastic_processes import (
    Kijima1Process,
    Kijima2Process,
    NonHomogeneousPoissonProcess,
    RenewalProcess,
)
from assetlife.stochastic_processes._renewal_processes import RenewalRewardProcess


@final
class RenewalProcessIterator(StochasticDataIterator[RenewalProcess]):
    """Iterator for renewal process samples."""

    @property
    @override
    def lifetime_model(self) -> ParametricLifetimeModel[()]:
        return (
            self.process.first_lifetime_model.apply_condition(a0=self.ages)
            if self.replacement_cycle == 0
            else self.process.lifetime_model
        )

    @override
    def update_current_ages(
        self,
        time: onp.ArrayND[np.float64],
    ) -> None:
        """
        In a Renewal process, ages are reset to 0 after each iteration.
        """
        self.ages = np.zeros(self.sample_shape, dtype=np.float64)


@final
class RenewalRewardProcessIterator(StochasticDataIterator[RenewalRewardProcess]):
    """Iterator for renewal reward process samples."""

    cf: onp.ArrayND[np.float64]
    cp: onp.ArrayND[np.float64]
    cf1: onp.ArrayND[np.float64]
    cp1: onp.ArrayND[np.float64]
    discounting_rate: float

    def __init__(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
        self,
        process: RenewalRewardProcess,
        nb_samples: int,
        time_window: tuple[float, float],
        cf: CoercibleFloat64_1D,
        a0: CoercibleFloat64_1D | None = None,
        ar: CoercibleFloat64_1D | None = None,
        cp: CoercibleFloat64_1D | None = None,
        cf1: CoercibleFloat64_1D | None = None,
        cp1: CoercibleFloat64_1D | None = None,
        discounting_rate: float = 0.0,
        seed: Seed = None,
    ) -> None:
        self.process = process
        self.sample_shape = _get_rvs_shape(
            nb_samples, process.lifetime_model.args_shape, a0, ar, cp, cf, cf1, cp1
        )
        self.ar = (
            np.broadcast_to(np.asarray(ar), self.sample_shape).copy().astype(np.float64)
            if ar is not None
            else None
        )
        self.ages = (
            np.broadcast_to(a0, self.sample_shape).copy().astype(np.float64)
            if a0 is not None
            else np.zeros(self.sample_shape)
        )

        self.time_window_observer = TimeWindowObserver(
            time_window[0], time_window[1], sample_shape=self.sample_shape
        )

        self.replacement_cycle = 0
        self.random_generator = np.random.default_rng(seed)
        self.cf = (
            np.broadcast_to(cf, self.sample_shape).copy().astype(np.float64)
            if cf is not None
            else np.zeros(self.sample_shape)
        )
        self.cp = (
            np.broadcast_to(cp, self.sample_shape).copy().astype(np.float64)
            if cp is not None
            else np.zeros(self.sample_shape)
        )
        self.cf1 = (
            np.broadcast_to(cf1, self.sample_shape).copy().astype(np.float64)
            if cf1 is not None
            else self.cf
        )
        self.cp1 = (
            np.broadcast_to(cp1, self.sample_shape).copy().astype(np.float64)
            if cp1 is not None
            else self.cp
        )
        self.discounting_rate = discounting_rate

    @property
    @override
    def lifetime_model(self) -> ParametricLifetimeModel[()]:
        return (
            self.process.first_lifetime_model.apply_condition(a0=self.ages)
            if self.replacement_cycle == 0
            else self.process.lifetime_model
        )

    @override
    def update_current_ages(
        self,
        time: onp.ArrayND[np.float64],
    ) -> None:
        """
        In a Renewal process, ages are reset to 0 after each iteration.
        """
        self.ages = np.zeros(self.sample_shape, dtype=np.float64)

    @override
    def __next__(self) -> onp.ArrayND[np.void]:
        struct_array = super().__next__()
        first_cycle = self.replacement_cycle == 1
        observed_step = self.time_window_observer.observed_step
        cp = self.cp1[observed_step] if first_cycle else self.cp[observed_step]
        cf = self.cf1[observed_step] if first_cycle else self.cf[observed_step]
        ar = self.ar[observed_step] if self.ar is not None else None
        return rfn.append_fields(
            struct_array,
            "reward",
            np.asarray(
                compute_rewards(
                    struct_array["time"],
                    cp=cp,
                    cf=cf,
                    ar=ar,
                )
            )
            * exp_discounting_factor(
                struct_array["timeline"], rate=self.discounting_rate
            )
            * np.asarray(
                struct_array["timeline"] < self.time_window_observer.tf, dtype=float
            ),  # Samples at the end of the timeline don't give rewards
            (np.dtype(np.float64),),
            usemask=False,
            asrecarray=False,
        )


@final
class NonHomogeneousPoissonProcessIterator(
    StochasticDataIterator[NonHomogeneousPoissonProcess[()]]
):
    """Iterator for non-homogeneous Poisson process samples."""

    ages: onp.ArrayND[np.float64]

    @property
    @override
    def lifetime_model(self) -> ParametricLifetimeModel[()]:
        # Apply a Left truncation based on current ages on the model
        # self.ages is always 1d in LeftTruncatedModel
        return self.process.lifetime_model.apply_condition(a0=self.ages)

    @override
    def update_current_ages(
        self,
        time: onp.ArrayND[np.float64],
    ) -> None:
        """
        In a NHPP, ages are reset to 0 only when a replacement is made
        """
        # Update asset ages
        self.ages += time

        if self.ar is not None:
            self.ages[self.ages >= self.ar] = 0


# narrowed typevar
KPT = TypeVar(
    "KPT",
    Kijima1Process[()],
    Kijima2Process[()],
)


class VirtualAgeProcessIterator(StochasticDataIterator[KPT], ABC):
    """Base iterator for virtual age process samples."""

    ages: onp.ArrayND[np.float64]
    virtual_ages: onp.ArrayND[np.float64]

    def __init__(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
        self,
        process: KPT,
        nb_samples: int,
        time_window: tuple[float, float],
        a0: CoercibleFloat64_1D | None = None,
        ar: CoercibleFloat64_1D | None = None,
        seed: Seed = None,
    ) -> None:
        super().__init__(
            process,
            nb_samples,
            time_window,
            ar=ar,
            a0=a0,
            seed=seed,
        )
        self.virtual_ages = self.ages.copy()

    @property
    @override
    def lifetime_model(self) -> ParametricLifetimeModel[()]:
        # Apply a Left truncation based on current ages on the model
        # self.ages is always 1d in LeftTruncatedModel
        return self.process.lifetime_model.apply_condition(a0=self.virtual_ages)

    @override
    def __next__(self) -> onp.ArrayND[np.void]:
        struct_array = super().__next__()
        return rfn.append_fields(
            struct_array,
            "virtual_age",
            self.virtual_ages[self.time_window_observer.observed_step],
            (np.dtype(np.float64),),
            usemask=False,
            asrecarray=False,
        )

    @abstractmethod
    def update_virtual_ages(self, time: onp.ArrayND[np.float64]) -> None:
        """Update virtual ages after a sampled time step."""

    @override
    def update_current_ages(
        self,
        time: onp.ArrayND[np.float64],
    ) -> None:
        """
        In a Kijima Process, the concept of age is virtual.

        It depends on the q parameter of the process.
        """
        # Update asset ages
        self.update_virtual_ages(time)
        self.ages += time

        if self.ar is not None:
            self.virtual_ages[self.ages >= self.ar] = 0
            self.ages[self.ages >= self.ar] = 0


@final
class Kijima1ProcessIterator(VirtualAgeProcessIterator[Kijima1Process[()]]):
    """Iterator for Kijima I process samples."""

    virtual_ages: onp.ArrayND[np.float64]

    @override
    def update_virtual_ages(self, time: onp.ArrayND[np.float64]) -> None:
        self.virtual_ages += self.process.q * time


@final
class Kijima2ProcessIterator(VirtualAgeProcessIterator[Kijima2Process[()]]):
    """Iterator for Kijima II process samples."""

    virtual_ages: onp.ArrayND[np.float64]

    @override
    def update_virtual_ages(self, time: onp.ArrayND[np.float64]) -> None:
        self.virtual_ages = self.process.q * (self.virtual_ages + time)
