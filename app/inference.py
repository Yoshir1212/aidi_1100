"""A5 inference pipeline for address and date prediction requests."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
    from app.features import (
        features_for_lot,
        load_pluto,
        lookup_lot,
        normalize_address,
        normalize_zipcode,
    )
except ModuleNotFoundError:
    from features import (
        features_for_lot,
        load_pluto,
        lookup_lot,
        normalize_address,
        normalize_zipcode,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLUTO = ROOT / "app" / "output" / "serving_pluto.csv"
DEFAULT_MODEL = ROOT / "app" / "output" / "chosen_model.joblib"
DEFAULT_METADATA = ROOT / "app" / "output" / "model_metadata.json"


class LookupError(ValueError):
    """One lookup outcome could not resolve a unique prediction lot."""


def split_address_zip(address: str) -> tuple[str, str]:
    """Extract a street address and its trailing five-digit ZIP."""
    text = str(address).strip()
    match = re.search(r"(?<!\d)(\d{5})(?!\d)\s*$", text)
    if not match:
        raise ValueError("Address must include a five-digit ZIP.")

    zipcode = normalize_zipcode(match.group(1))
    street = text[: match.start()].strip().rstrip(",")
    street = re.sub(r",?\s*(Queens,\s*NY)\s*$", "", street, flags=re.IGNORECASE)
    street = street.strip().rstrip(",").strip()
    if not street:
        raise ValueError("Address must include a street address.")
    return street, zipcode


def load_serving_lots(pluto_csv: str | Path = DEFAULT_PLUTO) -> pd.DataFrame:
    """Load lookup records only from the imported A5 serving table."""
    return load_pluto(pluto_csv)


def build_request_features(
    pluto: pd.DataFrame,
    address: str,
    proposed_sale_date: date | str,
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Resolve one lot and build the shared A4 feature values."""
    street, zipcode = split_address_zip(address)
    lot, status = lookup_lot(pluto, street, zipcode)
    if status != "ok":
        return None, status, None

    record = lot.iloc[0].to_dict()
    bbl = str(int(record["bbl"]))
    features = features_for_lot(record, proposed_sale_date)
    return features, "ok", bbl


def predict_request(
    pluto: pd.DataFrame,
    address: str,
    proposed_sale_date: date | str,
    model_path: str | Path = DEFAULT_MODEL,
    metadata_path: str | Path = DEFAULT_METADATA,
) -> dict[str, Any]:
    """Build exact features, load the saved model, and return traceable output."""
    features, status, bbl = build_request_features(
        pluto,
        address,
        proposed_sale_date,
    )
    if status == "not_found":
        raise LookupError("Address not found in the PLUTO 24v2 data.")
    if status == "ambiguous_address":
        raise LookupError(
            "Address matches several lots; provide a complete, unique address."
        )
    if status != "ok" or features is None or bbl is None:
        raise LookupError("Address could not be resolved.")

    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    feature_frame = pd.DataFrame(
        [features],
        columns=["zipcode", "bldgclass", "lotarea", "bldgarea", "numfloors", "building_age"],
    )
    class_prediction = int(model.predict(feature_frame)[0])
    probability = float(model.predict_proba(feature_frame)[0, 1])
    return {
        "probability": probability,
        "class": "above_median" if class_prediction == 1 else "at_or_below_median",
        "model_version": str(metadata["model_version"]),
        "pluto_version": str(metadata["pluto_version"]),
        "bbl": bbl,
        "features": features,
    }
