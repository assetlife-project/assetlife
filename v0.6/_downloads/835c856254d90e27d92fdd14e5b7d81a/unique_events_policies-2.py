import numpy as np
import matplotlib.pyplot as plt
from assetlife.datasets import load_circuit_breaker
from assetlife.lifetime_models import Weibull
from assetlife.policies import AgeReplacementPolicy, RunToFailurePolicy
dataset = load_circuit_breaker()
weibull = Weibull().fit(dataset)
policy = AgeReplacementPolicy(baseline=weibull)
ar_range = np.linspace(15., 150., 100)
costs = policy.asymptotic_expected_equivalent_annual_cost(ar=ar_range, cf=11., cp=3.)
ar_star = policy.compute_optimal_ar(cf=11., cp=3.)
rtf_cost = RunToFailurePolicy(baseline=weibull).asymptotic_expected_equivalent_annual_cost(
    cf=11.
)
_ = plt.plot(ar_range, costs, label="age replacement")
_ = plt.axhline(rtf_cost, color="k", linestyle="--", label="run to failure")
_ = plt.axvline(ar_star, color="grey", linestyle=":", label="optimal ar")
_ = plt.xlabel("Age of replacement ar")
_ = plt.ylabel("Asymptotic expected equivalent annual cost")
_ = plt.legend()
plt.show()
