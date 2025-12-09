from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/personal_finance_data.csv")  # change filename if needed
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = PROCESSED_DIR / "transactions_labeled_v2.csv"

MIN_CATEGORY_COUNT = 30  # rarely needed for this dataset, but good to have


def load_raw(path: Path) -> pd.DataFrame:
    print(f"📥 Loading dataset from: {path}")
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows with columns: {list(df.columns)}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df_out = pd.DataFrame()

    df_out["date"] = df["Date"]
    df_out["description"] = df["Transaction Description"].fillna("").astype(str).str.strip()
    df_out["amount"] = df["Amount"]
    df_out["type"] = df["Type"]

    # Target label
    df_out["category_raw"] = df["Category"].astype(str).str.strip().str.title()

    # Merge rare categories → Other
    value_counts = df_out["category_raw"].value_counts()
    rare_cats = value_counts[value_counts < MIN_CATEGORY_COUNT].index

    print("\n📊 Category distribution BEFORE merging rare categories:")
    print(value_counts)

    df_out["category_clean"] = df_out["category_raw"].where(
        ~df_out["category_raw"].isin(rare_cats),
        "Other"
    )

    print("\n📊 Category distribution AFTER merging rare categories:")
    print(df_out["category_clean"].value_counts())

    # Create final text field
    df_out["text"] = df_out["description"]

    # Reorder
    df_out = df_out[["date", "description", "amount", "type", "text", "category_clean"]]

    return df_out


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw(RAW_PATH)
    df_proc = clean_data(df_raw)

    print("\n🔍 Sample processed rows:")
    print(df_proc.head())

    df_proc.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✅ Saved processed dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
