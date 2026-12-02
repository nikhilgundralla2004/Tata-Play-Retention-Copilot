"""Part A: audit the raw subscriber and recharge exports."""
import pandas as pd


def audit(df, name):
    """Print shape, dtypes, missing counts and percentages, and duplicate rows."""
    print(f"\n===== {name} =====")
    print("Shape:", df.shape)
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())
    print("Exact duplicate rows:", int(df.duplicated().sum()))


def main():
    """Audit both raw tables and print the figures the brief asks for."""
    subs = pd.read_csv("data/raw/subscribers.csv")
    rech = pd.read_csv("data/raw/recharges.csv")
    audit(subs, "subscribers")
    audit(rech, "recharges")

    ages = subs["age"].dropna()
    print("\nDistinct subscriber_id:", subs["subscriber_id"].nunique())
    print("Ages outside 10-100:", int((~ages.between(10, 100)).sum()))
    print("Distinct raw city spellings:", subs["city"].nunique())
    print("Distinct raw auto_renew spellings:", subs["auto_renew"].nunique())
    print("Distinct recharge_id:", rech["recharge_id"].nunique())
    plain = pd.to_numeric(rech["amount_inr"], errors="coerce")
    print("amount_inr values that are not plain numbers:", int(plain.isna().sum()))
    print("Distinct raw status spellings:", rech["status"].nunique())
    unknown = ~rech["subscriber_id"].isin(subs["subscriber_id"])
    print("Recharge rows with unknown subscriber_id:", int(unknown.sum()))


if __name__ == "__main__":
    main()
