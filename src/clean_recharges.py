
import pandas as pd
import os

# 1. Load datasets
recharges = pd.read_csv("data/raw/recharges.csv")

subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Original shape:", recharges.shape)

# 2. Remove exact duplicates
before = len(recharges)

recharges = recharges.drop_duplicates()

duplicates_removed = before - len(recharges)

print("Duplicates removed:", duplicates_removed)


# 3. Remove unknown subscribers
valid_ids = set(subscribers["subscriber_id"])

before = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

unknown_removed = before - len(recharges)

print("Unknown subscribers removed:", unknown_removed)


# 4. Convert status into lowercase
recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

print("\nStatus values after cleaning:")
print(recharges["status"].value_counts())


# 5. Convert amount into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

invalid_amounts = recharges["amount_inr"].isna().sum()

print("\nInvalid amounts found:", invalid_amounts)


# 6. Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

recharges["amount_inr"] = recharges["amount_inr"].fillna(
    recharges["subscriber_id"].map(monthly_amounts)
)

print("Invalid amounts rebuilt:", invalid_amounts)


# 7. Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

print("\nRecharge date data type:")
print(recharges["recharge_date"].dtype)


# 8. Save cleaned dataset
os.makedirs("data/clean", exist_ok=True)

recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)


# 9. Final verification
print("\n========== FINAL RESULTS ==========")

print("Final shape:", recharges.shape)
print("Duplicates removed:", duplicates_removed)
print("Unknown subscribers removed:", unknown_removed)
print("Invalid amounts rebuilt:", invalid_amounts)

print("\nMissing values:")
print(recharges.isnull().sum())

print("\nData types:")
print(recharges.dtypes)

print("\nCleaned recharge dataset saved successfully!")
