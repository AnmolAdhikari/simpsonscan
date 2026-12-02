"""Example datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd

# UC Berkeley graduate admissions, fall 1973, six largest departments.
# Bickel, Hammel & O'Connell (1975), Science 187(4175): 398-404.
# (department, gender) -> (admitted, rejected)
_BERKELEY = {
    ("A", "Male"): (512, 313), ("A", "Female"): (89, 19),
    ("B", "Male"): (353, 207), ("B", "Female"): (17, 8),
    ("C", "Male"): (120, 205), ("C", "Female"): (202, 391),
    ("D", "Male"): (138, 279), ("D", "Female"): (131, 244),
    ("E", "Male"): (53, 138), ("E", "Female"): (94, 299),
    ("F", "Male"): (22, 351), ("F", "Female"): (24, 317),
}


def load_berkeley() -> pd.DataFrame:
    """UC Berkeley 1973 graduate admissions (six largest departments).

    Aggregated: one row per (department, gender, admitted) with a ``count``
    column, so pass ``weights="count"``::

        simpsonscan.scan(load_berkeley(), target="admitted", weights="count")

    Overall, 44.5% of men and 30.4% of women were admitted, yet women had a
    higher admission rate in four of the six departments. Source: Bickel,
    Hammel and O'Connell (1975), *Science* 187(4175).
    """
    rows = []
    for (dept, gender), (adm, rej) in _BERKELEY.items():
        rows.append({"department": dept, "gender": gender, "admitted": True, "count": adm})
        rows.append({"department": dept, "gender": gender, "admitted": False, "count": rej})
    return pd.DataFrame(rows)


def make_example(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Synthetic data with a trend reversal, for demos and teaching.

    Within every age group, more weekly exercise goes with *lower*
    cholesterol; but older people both exercise more and have higher
    cholesterol, so the overall trend looks *positive*.
    """
    rng = np.random.default_rng(seed)
    groups = ["20-34", "35-49", "50-64", "65+"]
    g = rng.integers(0, len(groups), n)
    exercise = 1.5 + 1.2 * g + rng.normal(0, 0.6, n)
    cholesterol = 160 + 25 * g - 6 * (exercise - 1.2 * g) + rng.normal(0, 6, n)
    return pd.DataFrame({
        "age_group": pd.Categorical([groups[i] for i in g], categories=groups, ordered=True),
        "exercise_hours": exercise.round(2),
        "cholesterol": cholesterol.round(1),
    })
