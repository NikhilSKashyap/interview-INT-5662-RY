import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"
train = pd.read_csv(f"{DATA_DIR}/train.csv")

train["HasCabin"] = train["Cabin"].notna().astype(int)
train["AgeMissing"] = train["Age"].isna().astype(int)

print("=" * 60)
print("CABIN PRESENCE AS SIGNAL")
print("=" * 60)
g = train.groupby("HasCabin")["Survived"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "survived", "rate"]
print(g)

print()
print("HasCabin × Pclass (counts):")
print(pd.crosstab(train["HasCabin"], train["Pclass"]))

print()
print("HasCabin × Pclass — survival rate:")
ct = train.groupby(["HasCabin", "Pclass"])["Survived"].mean().unstack().round(4)
print(ct)

print()
print("HasCabin survival rate WITHIN each Pclass (does signal survive controlling for class?):")
for pc in [1, 2, 3]:
    sub = train[train["Pclass"] == pc]
    by_cabin = sub.groupby("HasCabin")["Survived"].agg(["count", "mean"]).round(4)
    print(f"\n  Pclass={pc}")
    print(by_cabin.to_string())

print()
print("=" * 60)
print("AGE MISSINGNESS — is it random?")
print("=" * 60)
print("\nAge missing rate by Pclass:")
g = train.groupby("Pclass")["AgeMissing"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "n_missing", "miss_rate"]
print(g)

print("\nAge missing rate by Sex:")
g = train.groupby("Sex")["AgeMissing"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "n_missing", "miss_rate"]
print(g)

print("\nSurvival rate for Age-missing vs Age-present:")
g = train.groupby("AgeMissing")["Survived"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "survived", "rate"]
print(g)

print("\nAge missing rate by HasCabin:")
g = train.groupby("HasCabin")["AgeMissing"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "n_missing", "miss_rate"]
print(g)

print()
print("=" * 60)
print("AGE DISTRIBUTION SUMMARIES")
print("=" * 60)
print("\nAge by Survived:")
print(train.groupby("Survived")["Age"].describe().round(2))

print("\nAge by Pclass:")
print(train.groupby("Pclass")["Age"].describe().round(2))

# --- Plots ---
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# (1) Age dist by survival
ax = axes[0, 0]
bins = np.arange(0, 85, 5)
ax.hist(train.loc[train["Survived"] == 0, "Age"].dropna(), bins=bins, alpha=0.55, label="Died", color="#c0392b")
ax.hist(train.loc[train["Survived"] == 1, "Age"].dropna(), bins=bins, alpha=0.55, label="Survived", color="#27ae60")
ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.set_title("Age distribution by survival")
ax.legend(); ax.grid(alpha=0.3)

# (2) Age dist by Pclass
ax = axes[0, 1]
colors = {1: "#2c3e50", 2: "#2980b9", 3: "#8e44ad"}
for pc in [1, 2, 3]:
    ax.hist(train.loc[train["Pclass"] == pc, "Age"].dropna(), bins=bins, alpha=0.5, label=f"Pclass {pc}", color=colors[pc])
ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.set_title("Age distribution by Pclass")
ax.legend(); ax.grid(alpha=0.3)

# (3) Survival rate by age bin
ax = axes[1, 0]
train["AgeBin"] = pd.cut(train["Age"], bins=bins)
rate_by_bin = train.groupby("AgeBin", observed=True)["Survived"].agg(["count", "mean"])
centers = [interval.mid for interval in rate_by_bin.index]
ax.bar(centers, rate_by_bin["mean"], width=4.5, color="#16a085", edgecolor="black")
ax.axhline(train["Survived"].mean(), color="red", linestyle="--", alpha=0.7, label=f"Overall = {train['Survived'].mean():.2f}")
ax.set_xlabel("Age (bin midpoint)"); ax.set_ylabel("Survival rate"); ax.set_title("Survival rate by age bin")
ax.legend(); ax.grid(alpha=0.3)

# (4) Age missing rate by Pclass (bar)
ax = axes[1, 1]
miss_by_pc = train.groupby("Pclass")["AgeMissing"].mean()
ax.bar(miss_by_pc.index.astype(str), miss_by_pc.values, color="#e67e22", edgecolor="black")
for i, v in enumerate(miss_by_pc.values):
    ax.text(i, v + 0.005, f"{v:.1%}", ha="center")
ax.set_xlabel("Pclass"); ax.set_ylabel("Fraction missing")
ax.set_title("Age missing rate by Pclass")
ax.grid(alpha=0.3)

plt.tight_layout()
out = "/Users/nikhilkashyap/Downloads/interview/age_plots.png"
plt.savefig(out, dpi=110)
print(f"\nSaved plot: {out}")
