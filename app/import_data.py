"""Build the rerunnable, validated PLUTO serving table for Assignment 5."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from app.features import load_pluto
except ModuleNotFoundError:
    from features import load_pluto


ROOT = Path(__file__).resolve().parents[1]
SERVING_COLUMNS = [
    "bbl",
    "address",
    "address_key",
    "zipcode",
    "bldgclass",
    "lotarea",
    "bldgarea",
    "numfloors",
    "yearbuilt",
]


def validate_pluto_record(record: pd.Series) -> list[str]:
    """Return contract errors; no record with errors enters the clean table."""
    errors: list[str] = []

    bbl = record.get("bbl")
    if pd.isna(bbl) or not str(int(bbl)).isdigit() or len(str(int(bbl))) != 10:
        errors.append("invalid_bbl")

    address = str(record.get("address") or "").strip()
    if not address:
        errors.append("missing_address")

    zipcode = str(record.get("zipcode") or "")
    if not zipcode.isdigit() or len(zipcode) != 5:
        errors.append("invalid_zipcode")

    for column in ("lotarea", "bldgarea", "numfloors"):
        value = pd.to_numeric(pd.Series([record.get(column)]), errors="coerce").iloc[0]
        source_value = record.get(column)
        if pd.notna(source_value) and (pd.isna(value) or float(value) < 0):
            errors.append(f"invalid_{column}")

    yearbuilt = pd.to_numeric(pd.Series([record.get("yearbuilt")]), errors="coerce").iloc[0]
    if pd.notna(yearbuilt) and float(yearbuilt) < 0:
        errors.append("invalid_yearbuilt")

    return errors


def import_pluto(
    source: str | Path,
    clean_output: str | Path,
    rejects_output: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Import Queens PLUTO rows, replace the clean file, and append no duplicates."""
    pluto = load_pluto(source)

    # Queens is borough code 4 in the 10-digit BBL; load_pluto carries all boroughs.
    pluto = pluto[
        pluto["bbl"].notna()
        & pluto["bbl"].astype(str).str.startswith("4")
    ].copy()

    reasons = pd.Series("", index=pluto.index, dtype="string")
    bbl_text = pluto["bbl"].astype("string")
    invalid_bbl = pluto["bbl"].isna() | ~bbl_text.str.fullmatch(r"\d{10}", na=False)
    missing_address = pluto["address"].fillna("").astype("string").str.strip().eq("")
    invalid_zipcode = ~pluto["zipcode"].astype("string").str.fullmatch(r"\d{5}", na=False)

    numeric_invalid: dict[str, pd.Series] = {}
    for column in ("lotarea", "bldgarea", "numfloors"):
        numeric = pd.to_numeric(pluto[column], errors="coerce")
        source_values = pluto[column]
        numeric_invalid[column] = source_values.notna() & (numeric.isna() | numeric.lt(0))

    yearbuilt = pd.to_numeric(pluto["yearbuilt"], errors="coerce")
    invalid_yearbuilt = yearbuilt.notna() & yearbuilt.lt(0)

    for mask, reason in (
        (invalid_bbl, "invalid_bbl"),
        (missing_address, "missing_address"),
        (invalid_zipcode, "invalid_zipcode"),
        (numeric_invalid["lotarea"], "invalid_lotarea"),
        (numeric_invalid["bldgarea"], "invalid_bldgarea"),
        (numeric_invalid["numfloors"], "invalid_numfloors"),
        (invalid_yearbuilt, "invalid_yearbuilt"),
    ):
        reasons.loc[mask] = reasons.loc[mask].map(
            lambda current, reason=reason: (
                current + (";" if current else "") + reason
            )
        )

    rejected = pluto.loc[reasons.ne("")].copy()
    rejects = rejected[
        ["bbl", "address", "zipcode", "lotarea", "bldgarea", "numfloors", "yearbuilt"]
    ].copy()
    rejects["reason"] = reasons.loc[rejects.index].astype("string")

    clean = pluto.loc[reasons.eq("")][SERVING_COLUMNS].copy()
    if not clean.empty:
        clean = clean.drop_duplicates(subset=["bbl"], keep="first")
        clean = clean.sort_values(["bbl"]).reset_index(drop=True)

    clean_path = Path(clean_output)
    reject_path = Path(rejects_output)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(clean_path, index=False)
    rejects.to_csv(reject_path, index=False)
    return clean, rejects


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "pluto_24v2.csv"))
    parser.add_argument(
        "--output",
        default=str(ROOT / "app" / "output" / "serving_pluto.csv"),
    )
    parser.add_argument(
        "--rejects",
        default=str(ROOT / "app" / "output" / "pluto_rejects.csv"),
    )
    args = parser.parse_args()

    clean, rejects = import_pluto(args.input, args.output, args.rejects)
    print(f"clean_rows={len(clean)} rejected_rows={len(rejects)}")
    print(f"clean_output={args.output}")
    print(f"rejects_output={args.rejects}")


if __name__ == "__main__":
    main()
