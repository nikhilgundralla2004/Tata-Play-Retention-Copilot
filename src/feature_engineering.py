"""Part B: build the modelling table with the shared feature function."""
import pandas as pd

from features import ROOT, build_feature_frame


def main():
    """Read the clean tables and save data/clean/churn_features.csv."""
    subscribers = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")
    recharges = pd.read_csv(ROOT / "data" / "clean" / "recharges.csv")
    frame = build_feature_frame(subscribers, recharges)
    frame.to_csv(ROOT / "data" / "clean" / "churn_features.csv", index=False)
    print("Shape:", frame.shape)
    print("recency_days missing:", int(frame["recency_days"].isna().sum()))


if __name__ == "__main__":
    main()
