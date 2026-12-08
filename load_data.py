"""Load the Olist e-commerce CSV files into PostgreSQL.

Usage:
    python load_data.py            # reads CSVs from data/raw, settings from .env

Each CSV becomes one table, for example:
    olist_orders_dataset.csv  ->  orders
    olist_order_reviews_dataset.csv  ->  order_reviews
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()  # read DATABASE_URL from the .env file

DATA_DIR = Path("data/raw")
DATABASE_URL = os.environ["DATABASE_URL"]  # e.g. postgresql+psycopg://ngajula@localhost:5433/olist


def table_name(csv_path: Path) -> str:
    """Turn 'olist_orders_dataset.csv' into 'orders'."""
    name = csv_path.stem
    name = name.removeprefix("olist_").removesuffix("_dataset")
    return name


def main() -> None:
    engine = create_engine(DATABASE_URL)
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No CSV files found in {DATA_DIR}. Download the dataset first.")

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)

        # Columns with dates are stored as real timestamps, so SQL date functions work.
        for col in df.columns:
            if "date" in col or "timestamp" in col or col.endswith("_at"):
                df[col] = pd.to_datetime(df[col], errors="coerce")

        name = table_name(csv_path)
        df.to_sql(name, engine, if_exists="replace", index=False, chunksize=5000, method="multi")
        print(f"Loaded {len(df):>7,} rows into table '{name}'")

    # Quick check: count rows in every table we just created.
    with engine.connect() as conn:
        print("\nRow counts in the database:")
        for csv_path in csv_files:
            name = table_name(csv_path)
            count = conn.execute(text(f'SELECT COUNT(*) FROM "{name}"')).scalar()
            print(f"  {name:<35} {count:>7,}")


if __name__ == "__main__":
    main()
