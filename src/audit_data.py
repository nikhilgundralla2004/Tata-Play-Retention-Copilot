
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")


def audit_dataset(df, name):

    print("\n" + "=" * 60)
    print("DATASET:", name)
    print("=" * 60)

    # 1. Shape
    print("\n1. Dataset Shape:")
    print(df.shape)

    # 2. Data types
    print("\n2. Data Types:")
    print(df.dtypes)

    # 3. Missing values count
    print("\n3. Missing Values:")
    missing = df.isnull().sum()
    print(missing)

    # 4. Missing percentage
    print("\n4. Missing Percentage:")
    percentage = (df.isnull().sum() / len(df)) * 100
    print(percentage.round(2))

    # 5. Duplicate rows
    print("\n5. Exact Duplicate Rows:")
    print(df.duplicated().sum())


# Audit both datasets
audit_dataset(subscribers, "SUBSCRIBERS")
audit_dataset(recharges, "RECHARGES")
