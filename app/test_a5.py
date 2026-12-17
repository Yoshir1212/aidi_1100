"""Focused Assignment 5 inference, endpoint, and import contract tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.import_data import import_pluto
from app.inference import build_request_features, load_serving_lots
from app.main import app


ROOT = Path(__file__).resolve().parents[1]


def test_serving_features_match_saved_a4_example():
    with open(ROOT / "app" / "output" / "saved_example.json", encoding="utf-8") as handle:
        saved = json.load(handle)
    raw = saved["raw_inputs"]
    address = f"{raw['address']}, Queens, NY {raw['zipcode']}"

    features, status, bbl = build_request_features(
        load_serving_lots(),
        address,
        raw["proposed_sale_date"],
    )

    assert status == "ok"
    assert bbl == str(raw["bbl"])
    assert list(features) == list(saved["features"])
    for name, expected in saved["features"].items():
        actual = features[name]
        if expected is None:
            assert pd.isna(actual)
        elif isinstance(expected, float):
            assert np.isclose(actual, expected)
        else:
            assert actual == expected


def test_predict_endpoint_returns_acceptance_response():
    response = TestClient(app).post(
        "/predict",
        json={
            "address": "3-10 BEACH 39 STREET, Queens, NY 11691",
            "proposed_sale_date": "2025-12-12",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "probability",
        "classification",
        "model_version",
        "pluto_version",
        "bbl",
    }
    assert body["probability"] == pytest.approx(0.12989485, abs=1e-8)
    assert body["classification"] == "at_or_below_median"
    assert body["model_version"] == "1.0"
    assert body["pluto_version"] == "24v2"
    assert body["bbl"] == "4158280004"


@pytest.mark.parametrize(
    ("payload", "status_code", "message"),
    [
        (
            {
                "address": "999 UNKNOWN STREET, Queens, NY 11691",
                "proposed_sale_date": "2025-12-12",
            },
            404,
            "not found",
        ),
        (
            {
                "address": "1-22 BEACH 91 STREET, Queens, NY 11693",
                "proposed_sale_date": "2025-12-12",
            },
            409,
            "several lots",
        ),
        (
            {
                "address": "3-10 BEACH 39 STREET, Queens, NY 11691",
                "proposed_sale_date": "2025-02-30",
            },
            422,
            "proposed_sale_date",
        ),
    ],
)
def test_predict_endpoint_problem_requests(payload, status_code, message):
    response = TestClient(app).post("/predict", json=payload)

    assert response.status_code == status_code
    assert message in str(response.json()["detail"])


def test_import_rejects_bad_record_and_reruns_without_duplicate_rows(tmp_path):
    source = tmp_path / "pluto.csv"
    clean_output = tmp_path / "serving_pluto.csv"
    rejects_output = tmp_path / "pluto_rejects.csv"
    pd.DataFrame(
        [
            {
                "bbl": 4161360005,
                "address": "1-22 BEACH 91 STREET",
                "zipcode": "11693",
                "bldgclass": "A1",
                "lotarea": 3000,
                "bldgarea": 1800,
                "numfloors": 2,
                "yearbuilt": 1950,
            },
            {
                "bbl": 412345000,
                "address": "",
                "zipcode": "123",
                "bldgclass": "A1",
                "lotarea": -1,
                "bldgarea": 1800,
                "numfloors": 2,
                "yearbuilt": 1950,
            },
        ]
    ).to_csv(source, index=False)

    import_pluto(source, clean_output, rejects_output)
    import_pluto(source, clean_output, rejects_output)
    clean = pd.read_csv(clean_output)
    rejects = pd.read_csv(rejects_output)

    assert len(clean) == 1
    assert clean["bbl"].is_unique
    assert len(rejects) == 1
    reason = rejects.iloc[0]["reason"]
    assert "invalid_bbl" in reason
    assert "missing_address" in reason
    assert "invalid_zipcode" in reason
    assert "invalid_lotarea" in reason
