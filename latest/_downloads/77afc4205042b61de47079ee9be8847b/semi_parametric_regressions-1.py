import matplotlib.pyplot as plt
import polars as pl
from assetlife.datasets import load_insulator_string
from assetlife.lifetime_models import SemiParametricProportionalHazard
names = ["pHCl", "pH2SO4", "HNO3"]
dataset = load_insulator_string().with_columns(
    (pl.col(name) - pl.col(name).mean()) / pl.col(name).std() for name in names
)
cox = SemiParametricProportionalHazard(dataset, names)
first_two = dataset.head(2)
estimation = cox.sf(*(first_two[name].to_numpy() for name in names), se=False)
timeline, sf_values = estimation.timeline, estimation.values
_ = plt.plot(timeline, sf_values[0], label="asset 0")
_ = plt.plot(timeline, sf_values[1], label="asset 1")
_ = plt.xlabel("time")
_ = plt.ylabel("survival probability")
_ = plt.legend()
plt.show()
