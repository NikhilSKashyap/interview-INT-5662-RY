"""Grid search on GradientBoosting + OOF error analysis."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocess import DATA_DIR, fit_preprocessor, preprocess
from modeling import ALL_FEATURES, CAT_FEATURES, NUM_FEATURES, SEED


def main():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    lookups = fit_preprocessor(train)
    train_p = preprocess(train, lookups)

    X = train_p[ALL_FEATURES]
    y = train_p["Survived"].values

    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ])),
        ("clf", GradientBoostingClassifier(random_state=SEED)),
    ])

    # 3 * 3 * 3 = 27 combinations
    grid = {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.05, 0.1, 0.15],
        "clf__max_depth": [3, 4, 5],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1, return_train_score=True)
    gs.fit(X, y)

    print("=" * 65)
    print("GRID SEARCH RESULTS (sorted by mean CV accuracy)")
    print("=" * 65)
    res = pd.DataFrame(gs.cv_results_)[
        ["param_clf__n_estimators", "param_clf__learning_rate", "param_clf__max_depth",
         "mean_test_score", "std_test_score", "mean_train_score"]
    ].sort_values("mean_test_score", ascending=False)
    res.columns = ["n_est", "lr", "depth", "cv_mean", "cv_std", "train_mean"]
    print(res.to_string(index=False))

    print()
    print("=" * 65)
    print(f"BEST PARAMS: {gs.best_params_}")
    print(f"BEST CV ACCURACY: {gs.best_score_:.4f}")
    print("=" * 65)

    # OOF predictions with best model
    best_pipe = gs.best_estimator_
    y_pred = cross_val_predict(best_pipe, X, y, cv=cv, n_jobs=-1)

    print("\nClassification report (out-of-fold):")
    print(classification_report(y, y_pred, target_names=["Died", "Survived"], digits=4))

    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"Confusion matrix:")
    print(f"                Pred Died   Pred Survived")
    print(f"  Actual Died    {tn:>9}       {fp:>9}     (FP = {fp})")
    print(f"  Actual Surv    {fn:>9}       {tp:>9}     (FN = {fn})")
    print()
    print(f"Errors: {fn + fp} of {len(y)} ({(fn+fp)/len(y):.1%})")
    print(f"  False Negatives (predicted died, actually survived): {fn}")
    print(f"  False Positives (predicted survived, actually died): {fp}")

    # ---- Error breakdown ----
    train_p = train_p.copy()
    train_p["Predicted"] = y_pred
    train_p["ErrorType"] = "Correct"
    train_p.loc[(y == 1) & (y_pred == 0), "ErrorType"] = "FN (missed survivor)"
    train_p.loc[(y == 0) & (y_pred == 1), "ErrorType"] = "FP (false survivor)"

    fn_rows = train_p[train_p["ErrorType"] == "FN (missed survivor)"]
    fp_rows = train_p[train_p["ErrorType"] == "FP (false survivor)"]

    print()
    print("=" * 65)
    print("FALSE NEGATIVES — passengers who SURVIVED but model predicted DIED")
    print("=" * 65)
    print(f"\nN = {len(fn_rows)}")
    print("\nBy Sex × Pclass:")
    print(pd.crosstab(fn_rows["Sex"], fn_rows["Pclass"], margins=True))
    print("\nBy Title:")
    print(fn_rows["Title"].value_counts())
    print("\nBy AgeBin:")
    print(fn_rows["AgeBin"].value_counts())
    print("\nBy FamilySize:")
    print(fn_rows["FamilySize"].value_counts().sort_index())

    print()
    print("=" * 65)
    print("FALSE POSITIVES — passengers who DIED but model predicted SURVIVED")
    print("=" * 65)
    print(f"\nN = {len(fp_rows)}")
    print("\nBy Sex × Pclass:")
    print(pd.crosstab(fp_rows["Sex"], fp_rows["Pclass"], margins=True))
    print("\nBy Title:")
    print(fp_rows["Title"].value_counts())
    print("\nBy AgeBin:")
    print(fp_rows["AgeBin"].value_counts())
    print("\nBy FamilySize:")
    print(fp_rows["FamilySize"].value_counts().sort_index())

    # Compare: error rate within each Sex × Pclass cell vs overall
    print()
    print("=" * 65)
    print("ERROR RATE BY SEX × PCLASS (where does the model break down?)")
    print("=" * 65)
    train_p["IsError"] = (y != y_pred).astype(int)
    err_rate = train_p.groupby(["Sex", "Pclass"]).agg(
        n=("IsError", "size"),
        errors=("IsError", "sum"),
        err_rate=("IsError", "mean"),
        surv_rate=("Survived", "mean"),
    ).round(4)
    print(err_rate)


if __name__ == "__main__":
    main()
