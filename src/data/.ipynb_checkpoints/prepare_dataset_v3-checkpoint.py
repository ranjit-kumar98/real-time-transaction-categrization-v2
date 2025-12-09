from pathlib import Path
import pandas as pd

RAW_A = Path("data/raw/bank-transaction-categorization-sample.csv")         # your 200-row dataset
RAW_B = Path("data/raw/personal_transactions.csv")        # your 807-row dataset
OUTPUT = Path("data/processed/transactions_combined_v3.csv")

MIN_CATEGORY_COUNT = 15   # to drop ultra-rare categories in Dataset B

def load_dataset_A():
    df = pd.read_csv(RAW_A)

    df_out = pd.DataFrame()
    df_out["date"] = df["transaction_date"]
    df_out["description"] = df["description"].fillna("")
    df_out["merchant_name"] = df["merchant_name"].fillna(df["description"])
    df_out["amount"] = df["amount"]
    df_out["transaction_type"] = df["transaction_type"]
    df_out["category_raw"] = df["category"].astype(str)

    # Combine text for ML model
    df_out["text"] = (df_out["merchant_name"].astype(str) + " " +
                      df_out["description"].astype(str)).str.strip()

    return df_out


def load_dataset_B():
    df = pd.read_csv(RAW_B)

    df_out = pd.DataFrame()
    df_out["date"] = df["Date"]
    df_out["description"] = df["Description"].fillna("")
    df_out["merchant_name"] = df["Description"]     # no merchant column here
    df_out["amount"] = df["Amount"]
    df_out["transaction_type"] = df["Transaction Type"]
    df_out["category_raw"] = df["Category"].astype(str)

    # Build text for ML
    df_out["text"] = df_out["description"].astype(str)

    return df_out


def clean_and_merge():
    print("📥 Loading Dataset A (200 rows)...")
    dfA = load_dataset_A()
    print("Rows:", len(dfA))

    print("\n📥 Loading Dataset B (807 rows)...")
    dfB = load_dataset_B()
    print("Rows:", len(dfB))

    # Merge datasets
    df = pd.concat([dfA, dfB], axis=0).reset_index(drop=True)
    print("\n📦 Total rows after merging:", len(df))

    # Standardize categories
    df["category_clean"] = df["category_raw"].str.strip().str.title()

    # Remove extremely rare categories (not in dataset A)
    counts = df["category_clean"].value_counts()
    rare = counts[counts < MIN_CATEGORY_COUNT].index
    df["category_clean"] = df["category_clean"].where(
        ~df["category_clean"].isin(rare), "Other"
    )

    print("\n📊 Category counts after cleaning:")
    print(df["category_clean"].value_counts())

    return df


def main():
    df = clean_and_merge()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"\n✅ Saved combined dataset to {OUTPUT}")


if __name__ == "__main__":
    main()
