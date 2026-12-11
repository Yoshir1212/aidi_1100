"""Shared address normalization, PLUTO lookup, and prediction feature builder.

Keep this module reusable by both A4 training and the A5 address/date endpoint.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "zipcode",
    "bldgclass",
    "lotarea",
    "bldgarea",
    "numfloors",
    "building_age",
]

PLUTO_COLUMNS = [
    "bbl",
    "address",
    "zipcode",
    "bldgclass",
    "lotarea",
    "bldgarea",
    "numfloors",
    "yearbuilt",
]


def normalize_zipcode(value: Any) -> str:
    """Return a five-digit ZIP string, or an empty string when unavailable."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    match = re.search(r"\d{5}", text)
    return match.group(0) if match else ""


def normalize_address(value: Any) -> str:
    """Normalize address text for exact PLUTO address matching."""
    text = str(value).upper().strip()
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    return " ".join(text.split())


def sale_year(value: date | datetime | str | pd.Timestamp) -> int:
    """Return the calendar year from a supported date representation."""
    if isinstance(value, pd.Timestamp):
        return value.year
    if isinstance(value, datetime):
        return value.year
    if isinstance(value, date):
        return value.year
    return pd.Timestamp(value).year


def features_for_lot(
    pluto_record: Mapping[str, Any],
    proposed_sale_date: date | datetime | str | pd.Timestamp,
) -> dict[str, Any]:
    """Build ordered model features from a PLUTO record and proposed sale date.

    Area fields are log1p-transformed; zero or missing construction years yield
    a missing building age for the training-fold imputer to handle.
    """

    zipcode = normalize_zipcode(pluto_record.get("zipcode"))
    bldgclass = str(pluto_record.get("bldgclass") or "").strip().upper()
    if not bldgclass:
        bldgclass = "UNKNOWN"

    lotarea = pd.to_numeric(pd.Series([pluto_record.get("lotarea")]), errors="coerce").iloc[0]
    bldgarea = pd.to_numeric(pd.Series([pluto_record.get("bldgarea")]), errors="coerce").iloc[0]
    numfloors = pd.to_numeric(pd.Series([pluto_record.get("numfloors")]), errors="coerce").iloc[0]
    yearbuilt = pd.to_numeric(pd.Series([pluto_record.get("yearbuilt")]), errors="coerce").iloc[0]

    building_age = np.nan
    if pd.notna(yearbuilt) and float(yearbuilt) > 0:
        building_age = sale_year(proposed_sale_date) - float(yearbuilt)

    return {
        "zipcode": zipcode,
        "bldgclass": bldgclass,
        "lotarea": float(np.log1p(lotarea)) if pd.notna(lotarea) else np.nan,
        "bldgarea": float(np.log1p(bldgarea)) if pd.notna(bldgarea) else np.nan,
        "numfloors": float(numfloors) if pd.notna(numfloors) else np.nan,
        "building_age": float(building_age) if pd.notna(building_age) else np.nan,
    }


def load_pluto(pluto_csv: str | Path) -> pd.DataFrame:
    """Read only the needed PLUTO columns and add normalized lookup keys."""
    pluto = pd.read_csv(
        pluto_csv,
        usecols=lambda column: column in PLUTO_COLUMNS,
        low_memory=False,
    )
    pluto["zipcode"] = pluto["zipcode"].map(normalize_zipcode)
    pluto["bbl"] = pd.to_numeric(pluto["bbl"], errors="coerce").round().astype("Int64")
    pluto["address_key"] = pluto["address"].map(normalize_address)
    return pluto


def lookup_lot(
    pluto: pd.DataFrame,
    address: str,
    zipcode: str,
) -> tuple[pd.DataFrame | None, str]:
    """Resolve address plus ZIP; return the row only for exactly one BBL.

    The status is ``ok``, ``not_found``, or ``ambiguous_address``.
    """

    address_key = normalize_address(address)
    zipcode_key = normalize_zipcode(zipcode)
    matches = pluto[
        (pluto["address_key"] == address_key)
        & (pluto["zipcode"] == zipcode_key)
    ]
    bbls = matches["bbl"].dropna().drop_duplicates()
    if bbls.empty:
        return None, "not_found"
    if len(bbls) != 1:
        return None, "ambiguous_address"
    return matches[matches["bbl"] == bbls.iloc[0]].iloc[[0]], "ok"
