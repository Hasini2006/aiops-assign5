import copy

from eta_mlflow import decide

prod = {"mae": 10.0, "mae_rush": 20.0, "mae_rain": 12.0, "p95_ms": 3.0}
good = {"mae": 8.0, "mae_rush": 15.0, "mae_rain": 9.0, "p95_ms": 4.0}     # better on everything


def make_cand(**changes):
    """copy of the good candidate with some values changed."""
    cand = dict(good)
    cand.update(changes)
    return cand

def test_gain_just_inside():
    result = decide(prod, make_cand(mae=9.69))          
    assert result["criteria"]["mae_gain"] is True
    assert result["promote"] is True


def test_gain_just_outside():
    result = decide(prod, make_cand(mae=9.71))          
    assert result["criteria"]["mae_gain"] is False
    assert result["promote"] is False

def test_latency_just_inside():
    result = decide(prod, make_cand(p95_ms=9.99))
    assert result["criteria"]["latency"] is True
    assert result["promote"] is True


def test_latency_just_outside():
    result = decide(prod, make_cand(p95_ms=10.01))
    assert result["criteria"]["latency"] is False
    assert result["promote"] is False

def test_rush_slice_just_inside():
    result = decide(prod, make_cand(mae_rush=20.99))    
    assert result["criteria"]["rush_slice"] is True
    assert result["promote"] is True


def test_rush_slice_just_outside():
    result = decide(prod, make_cand(mae_rush=21.01))
    assert result["criteria"]["rush_slice"] is False
    assert result["promote"] is False

def test_rain_slice_just_inside():
    result = decide(prod, make_cand(mae_rain=12.59))  
    assert result["criteria"]["rain_slice"] is True
    assert result["promote"] is True


def test_rain_slice_just_outside():
    result = decide(prod, make_cand(mae_rain=12.61))
    assert result["criteria"]["rain_slice"] is False
    assert result["promote"] is False

def test_clear_winner_is_promoted():
    result = decide(prod, good)
    assert set(result["criteria"]) == {"mae_gain", "latency", "rush_slice", "rain_slice"}
    assert all(result["criteria"].values())
    assert result["promote"] is True


def test_identical_model_is_not_promoted():
    result = decide(prod, dict(prod))                 
    assert result["criteria"]["mae_gain"] is False
    assert result["promote"] is False


def test_better_overall_but_rush_regresses_is_blocked():
    result = decide(prod, make_cand(mae=6.0, mae_rush=25.0))  
    assert result["criteria"]["mae_gain"] is True
    assert result["criteria"]["rush_slice"] is False
    assert result["promote"] is False


def test_stricter_min_rel_gain():
    cand = make_cand(mae=5.1)                          
    assert decide(prod, cand)["promote"] is True                     
    assert decide(prod, cand, min_rel_gain=0.60)["promote"] is False   


def test_decide_is_pure():
    prod_copy, cand_copy = copy.deepcopy(prod), copy.deepcopy(good)
    first = decide(prod_copy, cand_copy)
    second = decide(prod_copy, cand_copy)
    assert prod_copy == prod and cand_copy == good     
    assert first == second                            