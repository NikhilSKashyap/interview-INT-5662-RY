import pandas as pd

DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"
train = pd.read_csv(f"{DATA_DIR}/train.csv")

print("=" * 60)
print("SHAPE & DTYPES")
print("=" * 60)
print(f"Shape: {train.shape}")
print()
print(train.dtypes)

print()
print("=" * 60)
print("MISSING VALUES (count, %)")
print("=" * 60)
missing = train.isna().sum()
missing_pct = (train.isna().mean() * 100).round(2)
print(pd.DataFrame({"missing": missing, "pct": missing_pct}).sort_values("missing", ascending=False))

print()
print("=" * 60)
print("HEAD")
print("=" * 60)
print(train.head().to_string())

print()
print("=" * 60)
print("NUMERIC DESCRIBE")
print("=" * 60)
print(train.describe().round(2).to_string())

print()
print("=" * 60)
print("OVERALL SURVIVAL RATE")
print("=" * 60)
print(f"Overall: {train['Survived'].mean():.4f}  ({train['Survived'].sum()} / {len(train)})")

print()
print("=" * 60)
print("SURVIVAL BY SEX")
print("=" * 60)
g = train.groupby("Sex")["Survived"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "survived", "rate"]
print(g)

print()
print("=" * 60)
print("SURVIVAL BY PCLASS")
print("=" * 60)
g = train.groupby("Pclass")["Survived"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "survived", "rate"]
print(g)

print()
print("=" * 60)
print("SURVIVAL BY EMBARKED")
print("=" * 60)
g = train.groupby("Embarked", dropna=False)["Survived"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "survived", "rate"]
print(g)

print()
print("=" * 60)
print("SURVIVAL BY SEX x PCLASS (cross-tab)")
print("=" * 60)
ct = train.groupby(["Sex", "Pclass"])["Survived"].mean().unstack().round(4)
print(ct)
