"""Focused proof for the Assignment 4 pipeline and shared features."""

from datetime import date

import numpy as np
import pandas as pd

from app.features import features_for_lot, lookup_lot
from app.pipeline import build_labelled_table


def test_pipeline_reference_counts():
    labelled, counts = build_labelled_table(
        "2024_queens.xlsx",
        "2025_queens.xlsx",
        "pluto_24v2.csv",
    )
    assert counts == {
        "eligible_2025_joined": 7908,
        "labelled_2025": 7894,
        "development_rows": 3750,
        "holdout_rows": 4144,
    }
    development = labelled[labelled["sale_date"] < "2025-07-01"]
    holdout = labelled[labelled["sale_date"] >= "2025-07-01"]
    assert round(development["label"].mean(), 3) == 0.541
    assert round(holdout["label"].mean(), 3) == 0.531


def test_feature_module_treats_zero_yearbuilt_as_unknown():
    features = features_for_lot(
        {
            "zipcode": "11422",
            "bldgclass": "A1",
            "lotarea": 3000,
            "bldgarea": 1800,
            "numfloors": 2,
            "yearbuilt": 0,
        },
        date(2025, 3, 15),
    )
    assert features["building_age"] != features["building_age"]
    assert np.isclose(features["lotarea"], np.log1p(3000))
