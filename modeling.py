"""5-fold stratified CV comparison of LogReg, RandomForest, GradientBoosting."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocess import DATA_DIR, fit_preprocessor, preprocess

NUM_FEATURES = [
    "Pclass", "Age", "Fare", "FarePerPerson",
    "SibSp", "Parch", "FamilySize",
    "AgeMissing", "HasCabin", "IsAlone",
]
CAT_FEATURES = ["Sex", "Embarked", "Title", "Deck", "AgeBin"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

SEED = 42


def make_preprocessor_for_logreg():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])


def make_preprocessor_for_trees():
    return ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])


def build_models():
    return {
        "LogisticRegression": Pipeline([
            ("prep", make_preprocessor_for_logreg()),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]),
        "RandomForest": Pipeline([
            ("prep", make_preprocessor_for_trees()),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        ]),
        "GradientBoosting": Pipeline([
            ("prep", make_preprocessor_for_trees()),
            ("clf", GradientBoostingClassifier(random_state=SEED)),
        ]),
    }


def print_confusion(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    n = len(y_true)
    print(f"\n{name} — out-of-fold confusion matrix (aggregate over 5 folds):")
    print(f"                Pred Died  Pred Survived")
    print(f"  Actual Died    {tn:>9}      {fp:>9}")
    print(f"  Actual Surv    {fn:>9}      {tp:>9}")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    print(f"  Accuracy: {(tn+tp)/n:.4f}  Precision(surv): {precision:.4f}  "
          f"Recall(surv): {recall:.4f}  F1(surv): {f1:.4f}")


def main():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    lookups = fit_preprocessor(train)
    train_p = preprocess(train, lookups)

    X = train_p[ALL_FEATURES]
    y = train_p["Survived"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()

    print("=" * 65)
    print("5-FOLD STRATIFIED CV — ACCURACY")
    print("=" * 65)
    print(f"{'Model':<22} {'Mean':>8} {'Std':>8}    Per-fold")

    results = {}
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        results[name] = scores
        per_fold = " ".join(f"{s:.4f}" for s in scores)
        print(f"{name:<22} {scores.mean():>8.4f} {scores.std():>8.4f}    {per_fold}")

    print()
    print("=" * 65)
    print("OUT-OF-FOLD CONFUSION MATRICES")
    print("=" * 65)
    for name, pipe in models.items():
        y_pred = cross_val_predict(pipe, X, y, cv=cv, n_jobs=-1)
        print_confusion(name, y, y_pred)

    print()
    print("=" * 65)
    print("RANDOM FOREST — FEATURE IMPORTANCES")
    print("=" * 65)
    rf_pipe = models["RandomForest"]
    rf_pipe.fit(X, y)
    feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    fi = (pd.Series(importances, index=feat_names)
            .sort_values(ascending=False))
    print(f"\nAll {len(fi)} features (descending):")
    for name, imp in fi.items():
        bar = "█" * int(imp * 200)
        print(f"  {name:<35} {imp:.4f}  {bar}")

    # Aggregate by original feature (sum one-hot columns back together)
    def base_name(col: str) -> str:
        # ColumnTransformer prefixes with 'num__' or 'cat__'
        stripped = col.split("__", 1)[1] if "__" in col else col
        # OneHotEncoder uses 'Feature_value' format
        for cat in CAT_FEATURES:
            if stripped.startswith(cat + "_"):
                return cat
        return stripped

    fi_grouped = fi.groupby(base_name).sum().sort_values(ascending=False)
    print("\nGrouped by original feature (one-hot encodings summed):")
    for name, imp in fi_grouped.items():
        bar = "█" * int(imp * 200)
        print(f"  {name:<20} {imp:.4f}  {bar}")


if __name__ == "__main__":
    main()
