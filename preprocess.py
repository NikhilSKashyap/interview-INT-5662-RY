"""Feature engineering for Titanic survival prediction.

Pattern: fit_preprocessor(train) computes lookups from training data only,
preprocess(df, lookups) applies the engineered features to any dataframe.
This prevents test-set statistics from leaking into training.
"""

import re
import pandas as pd

DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"

TITLE_RE = re.compile(r" ([A-Za-z]+)\.")
TITLE_NORMALIZE = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}

AGE_BINS = [0, 12, 18, 35, 55, 200]
AGE_LABELS = ["Child", "Teen", "YoungAdult", "Middle", "Senior"]


def extract_title(name: str) -> str:
    m = TITLE_RE.search(name)
    if not m:
        return "Rare"
    raw = m.group(1)
    norm = TITLE_NORMALIZE.get(raw, raw)
    return norm if norm in COMMON_TITLES else "Rare"


def _add_title(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    return df


def fit_preprocessor(train: pd.DataFrame) -> dict:
    """Compute imputation lookups from training data only."""
    t = _add_title(train)

    age_lookup = (
        t.dropna(subset=["Age"])
         .groupby(["Title", "Pclass"])["Age"]
         .median()
         .to_dict()
    )
    age_global_median = t["Age"].median()

    fare_by_pclass = t.groupby("Pclass")["Fare"].median().to_dict()
    fare_global_median = t["Fare"].median()

    embarked_mode = t["Embarked"].mode().iloc[0]

    return {
        "age_by_title_pclass": age_lookup,
        "age_global_median": age_global_median,
        "fare_by_pclass": fare_by_pclass,
        "fare_global_median": fare_global_median,
        "embarked_mode": embarked_mode,
    }


def preprocess(df: pd.DataFrame, lookups: dict) -> pd.DataFrame:
    """Apply engineered features. Pure function — does not modify input."""
    df = _add_title(df)

    # --- Missingness flags (BEFORE imputation, so signal is preserved) ---
    df["AgeMissing"] = df["Age"].isna().astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    # --- Age imputation: group median by (Title, Pclass) ---
    def impute_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        key = (row["Title"], row["Pclass"])
        return lookups["age_by_title_pclass"].get(key, lookups["age_global_median"])

    df["Age"] = df.apply(impute_age, axis=1)

    # --- Fare imputation: median by Pclass (only test has 1 NaN) ---
    if df["Fare"].isna().any():
        df["Fare"] = df.apply(
            lambda r: lookups["fare_by_pclass"].get(r["Pclass"], lookups["fare_global_median"])
            if pd.isna(r["Fare"]) else r["Fare"],
            axis=1,
        )

    # --- Embarked imputation: mode from train ---
    df["Embarked"] = df["Embarked"].fillna(lookups["embarked_mode"])

    # --- Deck from Cabin ---
    df["Deck"] = df["Cabin"].astype(str).str[0].where(df["Cabin"].notna(), "Unknown")

    # --- Family features ---
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # --- Fare per person ---
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

    # --- Age bins ---
    df["AgeBin"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)

    return df


if __name__ == "__main__":
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")

    lookups = fit_preprocessor(train)

    print("=" * 60)
    print("FITTED LOOKUPS")
    print("=" * 60)
    print("\nAge median by (Title, Pclass):")
    age_lk = pd.Series(lookups["age_by_title_pclass"]).rename("median_age")
    age_lk.index = pd.MultiIndex.from_tuples(age_lk.index, names=["Title", "Pclass"])
    print(age_lk.unstack().round(1))

    print(f"\nFare median by Pclass: {lookups['fare_by_pclass']}")
    print(f"Embarked mode: '{lookups['embarked_mode']}'")
    print(f"Global age median (fallback): {lookups['age_global_median']}")

    train_p = preprocess(train, lookups)
    test_p = preprocess(test, lookups)

    print()
    print("=" * 60)
    print("ENGINEERED FEATURE OUTPUT — TRAIN (first 5 rows)")
    print("=" * 60)
    cols = ["PassengerId", "Survived", "Title", "Age", "AgeMissing", "AgeBin",
            "FamilySize", "IsAlone", "HasCabin", "Deck", "FarePerPerson", "Embarked"]
    print(train_p[cols].head().to_string())

    print()
    print("=" * 60)
    print("SANITY CHECKS")
    print("=" * 60)

    print("\nTrain — Title value counts:")
    print(train_p["Title"].value_counts())
    print("\nTrain — survival rate by Title:")
    print(train_p.groupby("Title")["Survived"].agg(["count", "mean"]).round(4))

    print("\nTrain — survival rate by AgeBin:")
    print(train_p.groupby("AgeBin", observed=True)["Survived"].agg(["count", "mean"]).round(4))

    print("\nTrain — survival rate by FamilySize:")
    print(train_p.groupby("FamilySize")["Survived"].agg(["count", "mean"]).round(4))

    print("\nTrain — survival rate by Deck:")
    print(train_p.groupby("Deck")["Survived"].agg(["count", "mean"]).round(4))

    print("\nNaN check on engineered features — TRAIN:")
    eng_cols = ["Title", "Age", "AgeMissing", "AgeBin", "FamilySize",
                "IsAlone", "HasCabin", "Deck", "FarePerPerson", "Embarked"]
    print(train_p[eng_cols].isna().sum())

    print("\nNaN check on engineered features — TEST:")
    print(test_p[eng_cols].isna().sum())

    print(f"\nShapes — train: {train_p.shape}, test: {test_p.shape}")
