"""Build the labelled 2025 Queens training table from supplied source files.

Run ``python app/pipeline.py`` from the repository root to write the default
CSV under ``app/output``; source workbook and PLUTO paths are configurable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from app.features import features_for_lot, load_pluto
except ModuleNotFoundError:
    from features import features_for_lot, load_pluto


ROOT = Path(__file__).resolve().parents[1]


def make_bbl(borough: object, block: object, lot: object) -> int | None:
    """Combine borough, block, and lot values into a numeric BBL."""
    values = pd.to_numeric(
        pd.Series([borough, block, lot]),
        errors="coerce",
    )
    if values.isna().any():
        return None
    borough_number, block_number, lot_number = (int(value) for value in values)
    return int(f"{borough_number}{block_number:05d}{lot_number:04d}")


def read_sales(workbook: str | Path) -> pd.DataFrame:
    """Read workbook sales and derive dates, prices, eligibility class, and BBL."""
    sales = pd.read_excel(workbook, header=6)
    required = [
        "BOROUGH",
        "BLOCK",
        "LOT",
        "BUILDING CLASS CATEGORY",
        "SALE PRICE",
        "SALE DATE",
        "ADDRESS",
    ]
    missing = [column for column in required if column not in sales.columns]
    if missing:
        raise ValueError(f"Missing sales columns: {missing}")

    sales = sales[required].copy()
    sales["sale_date"] = pd.to_datetime(sales["SALE DATE"], errors="coerce")
    sales["sale_price"] = pd.to_numeric(sales["SALE PRICE"], errors="coerce")
    sales["borough"] = pd.to_numeric(sales["BOROUGH"], errors="coerce")
    sales["block"] = pd.to_numeric(sales["BLOCK"], errors="coerce")
    sales["lot"] = pd.to_numeric(sales["LOT"], errors="coerce")
    sales["building_category"] = (
        sales["BUILDING CLASS CATEGORY"].astype("string").str[:2]
    )
    sales["bbl"] = [
        make_bbl(row["borough"], row["block"], row["lot"])
        for _, row in sales.iterrows()
    ]
    sales["address"] = sales["ADDRESS"].astype("string")
    return sales[
        ["bbl", "building_category", "sale_price", "sale_date", "address"]
    ].copy()


def build_labelled_table(
    sales_2024: str | Path,
    sales_2025: str | Path,
    pluto_csv: str | Path,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join eligible 2024–2025 sales to PLUTO and label eligible 2025 targets.

    Each target uses eligible same-ZIP sales from the prior 365 days, excluding
    the target date; targets with fewer than 20 comparisons are skipped.
    """
    pluto = load_pluto(pluto_csv)
    pluto_by_bbl = pluto.drop_duplicates("bbl", keep="first").set_index("bbl")

    sales = pd.concat(
        [read_sales(sales_2024), read_sales(sales_2025)],
        ignore_index=True,
    )
    eligible_mask = (
        sales["building_category"].isin(["01", "02", "03"])
        & (sales["sale_price"] >= 10_000)
        & sales["bbl"].notna()
        & sales["sale_date"].notna()
    )
    sales = sales.loc[eligible_mask].copy()
    sales["bbl"] = pd.to_numeric(sales["bbl"], errors="coerce").astype("Int64")
    sales = sales.join(pluto_by_bbl[["zipcode"]], on="bbl")
    sales = sales[
        sales["zipcode"].astype("string").str.fullmatch(r"\d{5}", na=False)
    ].copy()

    eligible_2025 = sales[sales["sale_date"].dt.year == 2025].copy()
    eligible_2025_joined = len(eligible_2025)

    zip_sales: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for zipcode, group in sales.groupby("zipcode", sort=False):
        zip_sales[str(zipcode)] = sorted(
            (pd.Timestamp(sale_date), float(price))
            for sale_date, price in zip(group["sale_date"], group["sale_price"])
        )

    target_rows = []
    for target in eligible_2025.itertuples(index=False):
        target_bbl = int(target.bbl)
        target_date = pd.Timestamp(target.sale_date)
        target_price = float(target.sale_price)
        target_zip = str(target.zipcode)
        lower = target_date - pd.Timedelta(days=365)
        comparison_prices = [
            price
            for sale_date, price in zip_sales[target_zip]
            if lower <= sale_date < target_date
        ]
        if len(comparison_prices) < 20:
            continue

        median_price = float(np.median(comparison_prices))
        label = int(target_price > median_price)
        pluto_record = pluto_by_bbl.loc[target_bbl]
        feature_values = features_for_lot(pluto_record, target_date)
        feature_values.update(
            {
                "zipcode": target_zip,
                "label": label,
                "sale_date": target_date,
                "sale_price": target_price,
                "bbl": target_bbl,
                "address": str(target.address),
            }
        )
        target_rows.append(feature_values)

    labelled = pd.DataFrame(target_rows)
    counts = {
        "eligible_2025_joined": eligible_2025_joined,
        "labelled_2025": len(labelled),
        "development_rows": int((labelled["sale_date"] < "2025-07-01").sum()),
        "holdout_rows": int((labelled["sale_date"] >= "2025-07-01").sum()),
    }
    return labelled, counts


def main() -> None:
    """Parse input/output paths, rebuild the table, and print reference counts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sales-2024", default=str(ROOT / "2024_queens.xlsx"))
    parser.add_argument("--sales-2025", default=str(ROOT / "2025_queens.xlsx"))
    parser.add_argument("--pluto", default=str(ROOT / "pluto_24v2.csv"))
    parser.add_argument("--output", default=str(ROOT / "app" / "output" / "labelled_2025.csv"))
    args = parser.parse_args()

    labelled, counts = build_labelled_table(
        args.sales_2024,
        args.sales_2025,
        args.pluto,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(output, index=False)
    print(
        f"eligible_2025_joined={counts['eligible_2025_joined']} "
        f"labelled_2025={counts['labelled_2025']} "
        f"development_rows={counts['development_rows']} "
        f"holdout_rows={counts['holdout_rows']}"
    )


if __name__ == "__main__":
    main()
