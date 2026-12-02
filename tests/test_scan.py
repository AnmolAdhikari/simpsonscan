import json

import numpy as np
import pandas as pd
import pytest

import simpsonscan as ss


# ------------------------------------------------------------------ Berkeley
@pytest.fixture
def berkeley():
    return ss.load_berkeley()


def test_berkeley_published_numbers(berkeley):
    tot = berkeley.groupby(["gender", "admitted"])["count"].sum().unstack()
    rate = tot[True] / tot.sum(axis=1)
    assert tot.sum().sum() == 4526
    assert round(rate["Male"], 3) == 0.445 and round(rate["Female"], 3) == 0.304


def test_berkeley_paradox_found(berkeley):
    r = ss.scan(berkeley, target="admitted", weights="count")
    assert len(r) == 1
    f = r[0]
    assert f.kind == "rate" and f.predictor == "gender" and f.conditioner == "department"
    assert f.level_a == "Male" and f.level_b == "Female"
    assert f.overall == pytest.approx(0.1416, abs=1e-3)
    assert f.adjusted == pytest.approx(-0.0431, abs=2e-3)
    assert (f.strata_reversed, f.strata_total) == (4, 6)
    assert "concentrated" in f.explanation


def test_berkeley_expanded_rows_give_same_answer(berkeley):
    rows = berkeley.loc[berkeley.index.repeat(berkeley["count"])].drop(columns="count")
    f = ss.scan(rows, target="admitted")[0]
    g = ss.scan(berkeley, target="admitted", weights="count")[0]
    assert f.overall == pytest.approx(g.overall) and f.adjusted == pytest.approx(g.adjusted)
    assert f.z == pytest.approx(g.z, rel=1e-6)


def test_check_single_question(berkeley):
    assert ss.check(berkeley, "gender", "admitted", by="department", weights="count")
    assert not ss.check(berkeley, "department", "admitted", by="gender", weights="count")


# --------------------------------------------------------------------- trend
def test_trend_reversal():
    df = ss.make_example()
    r = ss.scan(df, target="cholesterol")
    f = r[0]
    assert f.kind == "trend" and f.predictor == "exercise_hours" and f.conditioner == "age_group"
    assert f.overall > 0.5 and f.adjusted < -0.3
    assert f.strata_reversed == f.strata_total == 4


def test_binned_numeric_conditioner():
    rng = np.random.default_rng(3)
    n = 2000
    age = rng.uniform(20, 80, n)
    exercise = age / 10 + rng.normal(0, 0.5, n)
    # within an age bin: cov = 0.2*var(age | bin) - 25*var(noise) < 0; overall it is > 0
    chol = 2 * age - 25 * (exercise - age / 10) + rng.normal(0, 3, n)
    df = pd.DataFrame({"age": age, "exercise": exercise, "chol": chol})
    r = ss.scan(df, target="chol", predictors=["exercise"], bins=5)
    assert r.found and r[0].conditioner == "age (binned)"


# ------------------------------------------------------------- no false alarms
def _random_frame(seed, n=800):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "a": rng.choice(list("xyz"), n), "b": rng.choice(list("pq"), n),
        "c": rng.integers(0, 5, n), "num": rng.normal(size=n), "num2": rng.normal(size=n),
    })
    df["y"] = (rng.random(n) < 0.4 + 0.1 * (df.b == "p")).astype(int)
    df["v"] = df.num * 0.5 + rng.normal(size=n)
    return df


@pytest.mark.parametrize("seed", range(40))
def test_no_false_alarms_on_random_data(seed):
    df = _random_frame(seed)
    assert not ss.scan(df, "y").found
    assert not ss.scan(df, "v").found


def test_confounding_without_reversal_is_not_flagged():
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.integers(0, 3, n)
    x = rng.random(n) < 0.3 + 0.2 * z
    y = rng.random(n) < 0.2 + 0.1 * z + 0.1 * x  # x helps in every group AND overall
    df = pd.DataFrame({"x": x, "z": z, "y": y})
    assert not ss.scan(df, "y").found


# ---------------------------------------------------------------- behaviour
def test_numeric_target_mean_difference():
    rng = np.random.default_rng(1)
    n = 3000
    hospital = rng.choice(["small", "large"], n, p=[0.5, 0.5])
    severe = rng.random(n) < np.where(hospital == "large", 0.8, 0.2)
    # large hospitals do better for each severity, but treat sicker patients
    days = np.where(severe, 12, 4) - np.where(hospital == "large", 1.5, 0) + rng.normal(0, 1, n)
    df = pd.DataFrame({"hospital": hospital, "severe": severe, "days": days})
    f = ss.scan(df, "days")[0]
    assert f.predictor == "hospital" and f.conditioner == "severe"
    assert f.level_a == "large" and f.adjusted < 0
    assert not f.binary_target


def test_text_target_gives_helpful_error():
    df = pd.DataFrame({"g": ["a", "b"] * 10, "y": ["yes", "no"] * 10})
    with pytest.raises(ValueError, match="True/False"):
        ss.scan(df, "y")


def test_argument_errors():
    df = pd.DataFrame({"g": ["a", "b"] * 10, "y": [1, 0] * 10})
    with pytest.raises(KeyError):
        ss.scan(df, "nope")
    with pytest.raises(KeyError):
        ss.scan(df, "y", weights="w")
    with pytest.raises(TypeError):
        ss.scan([1, 2], "y")
    with pytest.raises(ValueError):
        ss.scan(df.assign(w=-1), "y", weights="w")


def test_constant_target_and_missing_values():
    df = pd.DataFrame({"g": ["a", "b"] * 10, "z": ["p"] * 10 + ["q"] * 10, "y": [1.0] * 20})
    assert not ss.scan(df, "y").found
    b = ss.load_berkeley()
    b.loc[0, "gender"] = None
    assert ss.scan(b, "admitted", weights="count").pairs_checked >= 1


def test_report_output(berkeley):
    r = ss.scan(berkeley, target="admitted", weights="count")
    text = str(r)
    assert "reverses within 'department'" in text and "+14.2 pp" in text
    assert "<ol>" in r._repr_html_()
    frame = r.to_frame()
    assert list(frame["predictor"]) == ["gender"]
    json.dumps(frame.drop(columns=[]).to_dict(orient="records"), default=str)
    assert "No Simpson's paradox found" in str(ss.scan(_random_frame(0), "y"))


def test_plots():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    f = ss.scan(ss.load_berkeley(), "admitted", weights="count")[0]
    fig = f.plot()
    assert len(fig.axes) == 2
    t = ss.scan(ss.make_example(), "cholesterol")[0]
    fig2 = t.plot()
    assert "within" in fig2.axes[0].get_title()
