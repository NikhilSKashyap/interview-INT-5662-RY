"""Titanic survival prediction.

Approach
--------
1. Engineer features from raw passenger data (see preprocess.py):
   - Title extracted from Name and bucketed to {Mr, Mrs, Miss, Master, Rare}
   - FamilySize, IsAlone from SibSp + Parch
   - HasCabin flag and Deck letter from Cabin
   - FarePerPerson = Fare / FamilySize
   - AgeBin (Child / Teen / YoungAdult / Middle / Senior)
   - AgeMissing flag (missingness is itself a survival signal)
   - Age imputed by median of (Title, Pclass) — a 'Master' in 3rd class
     and a 'Mr' in 1st class have very different expected ages
   - Embarked imputed with train-mode; Fare imputed with median by Pclass

2. Model: GradientBoostingClassifier tuned via 5-fold stratified CV
   (n_estimators=100, learning_rate=0.1, max_depth=4 -> CV accuracy 0.8406).

3. Refit on the full training set and predict on test.csv.

Output
------
submission.csv with columns (PassengerId, Survived).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocess import DATA_DIR, fit_preprocessor, preprocess

NUM_FEATURES = [
    "Pclass", "Age", "Fare", "FarePerPerson",
    "SibSp", "Parch", "FamilySize",
    "AgeMissing", "HasCabin", "IsAlone",
]
CAT_FEATURES = ["Sex", "Embarked", "Title", "Deck", "AgeBin"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

BEST_PARAMS = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4}
SEED = 42
OUTPUT_PATH = "submission.csv"


def build_model() -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ])),
        ("clf", GradientBoostingClassifier(random_state=SEED, **BEST_PARAMS)),
    ])


def main() -> None:
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")

    lookups = fit_preprocessor(train)
    train_p = preprocess(train, lookups)
    test_p = preprocess(test, lookups)

    X_train = train_p[ALL_FEATURES]
    y_train = train_p["Survived"].values
    X_test = test_p[ALL_FEATURES]

    model = build_model()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    submission = pd.DataFrame({
        "PassengerId": test_p["PassengerId"],
        "Survived": preds.astype(int),
    })
    submission.to_csv(OUTPUT_PATH, index=False)

    print(f"Trained on {len(X_train)} passengers, predicted on {len(X_test)}.")
    print(f"Wrote predictions to {OUTPUT_PATH}.")
    print(f"Predicted survival rate on test: {submission['Survived'].mean():.4f} "
          f"(train rate: {y_train.mean():.4f}).")


if __name__ == "__main__":
    main()
