
import pandas as pd
import os

# 1. Load original dataset
df = pd.read_csv("data/raw/subscribers.csv")

print("Original shape:", df.shape)

# 2. Remove exact duplicates
before = len(df)

df = df.drop_duplicates()

duplicates_removed = before - len(df)

print("Duplicates removed:", duplicates_removed)


# 3. Standardise city names

city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",

    "mumbai": "Mumbai",
    "bombay": "Mumbai",

    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",

    "delhi": "Delhi",
    "new delhi": "Delhi",

    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",

    "pune": "Pune",

    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

df["city"] = (
    df["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

print("\nUnique cities after cleaning:")
print(sorted(df["city"].unique()))


# 4. Standardise auto_renew

auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

df["auto_renew"] = (
    df["auto_renew"]
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

print("\nAuto renew values:")
print(df["auto_renew"].value_counts())


# 5. Convert invalid ages into missing values

invalid_age_count = (
    (df["age"].notna()) &
    ((df["age"] < 10) | (df["age"] > 100))
).sum()

df.loc[
    (df["age"] < 10) | (df["age"] > 100),
    "age"
] = float("nan")

print("\nInvalid ages converted:", invalid_age_count)


# 6. Save cleaned dataset

os.makedirs("data/clean", exist_ok=True)

df.to_csv("data/clean/subscribers.csv", index=False)

print("\nCleaned dataset saved successfully!")

print("Final shape:", df.shape)
print("Unique cities:", df["city"].nunique())
print("Missing ages:", df["age"].isna().sum())
print("Missing payment modes:", df["payment_mode"].isna().sum())
print("Missing next cycle recharge:",
      df["next_cycle_recharge_inr"].isna().sum())
