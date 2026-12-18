import pytest
import numpy as np
from assetlife.datasets import load_circuit_breaker
from assetlife.lifetime_models import KaplanMeier, NelsonAalen

@pytest.fixture
def data():
    return load_circuit_breaker()

def test_km_sf_timeline_values_se_same_length(data) -> None:
    #arrange
    km_model = KaplanMeier(data)

    #act
    time, value, se  = km_model.sf()

    #assert 
    assert len(time) == len(value) == len(se)



def test_km_at_time_zero(data) -> None:
    #arrange
    km_model = KaplanMeier(data)

    #act
    time, value, se = km_model.sf()

    #assert
    assert time[0] == 0.0
    assert value[0] == 1.0
    assert se[0] == 0.0


def test_km_decreasing(data) -> None:
    #arrange
    km_model = KaplanMeier(data)

    #act
    time, value, se = km_model.sf()

    #assert
    assert np.all(np.diff(value) <= 0) 


def test_km_range(data) -> None:
    #arrange
    km_model = KaplanMeier(data)

    #act
    time, value, se = km_model.sf()

    #assert
    assert np.all(value >= 0) and np.all(value <= 1)





def test_na_sf_timeline_values_se_same_length(data) -> None:
    #arrange
    na_model = NelsonAalen(data)
    
    #act
    time, value, se  = na_model.chf()

    #assert 
    assert len(time) == len(value) == len(se)



def test_na_at_time_zero(data) -> None:
    #arrange
    na_model = NelsonAalen(data)

    #act
    time, value, se = na_model.chf()

    #assert
    assert time[0] == 0.0
    assert value[0] == 0.0
    assert se[0] == 0.0


def test_na_increasing(data) -> None:
    #arrange
    na_model = NelsonAalen(data)

    #act
    time, value, se = na_model.chf()

    #assert
    assert np.all(np.diff(value) >= 0) 


def test_na_range(data) -> None:
    #arrange
    na_model = NelsonAalen(data)

    #act
    time, value, se = na_model.chf()

    #assert
    assert np.all(value >= 0) 


