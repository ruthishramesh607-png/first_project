"""
Airline Passenger Satisfaction — Machine Learning Pipeline
========================================================
Organized in Jupyter-notebook-style sections (# %%) so each step can be
inspected and executed interactively or run end-to-end as a Python script.
"""

# %% [markdown]
# ## Step 1: Import Libraries & Set Reproducibility Seed

# %%
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend so charts save cleanly in headless runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Fix random seed everywhere so splits and model training remain reproducible across runs
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Make pandas output easier to read in terminal logs
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

print("Step 1 complete: All required libraries imported successfully.")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"pandas={pd.__version__}, numpy={np.__version__}, seaborn={sns.__version__}")


# %% [markdown]
# ## Step 2: Load Dataset

# %%
# Resolve project root relative to notebooks/ so the script works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "airline_passenger_satisfaction.csv"
EDA_DIR = PROJECT_ROOT / "eda_charts"
MODELS_DIR = PROJECT_ROOT / "models"
EDA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    # Fallback: detect CSV in parent working directory if not yet inside data/
    fallback_csvs = list(PROJECT_ROOT.parent.glob("*.csv"))
    if not fallback_csvs:
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH} or {PROJECT_ROOT.parent}")
    DATA_PATH = fallback_csvs[0]

df_raw = pd.read_csv(DATA_PATH)
print(f"\n--- Step 2: Dataset Loaded from {DATA_PATH} ---")
print(f"Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
print("\nData Types:")
print(df_raw.dtypes)
print("\nFirst 5 rows:")
print(df_raw.head())


# %% [markdown]
# ## Step 3: Initial Data Exploration

# %%
print("\n--- Step 3: Initial Data Exploration ---")
print("\nDataset .info():")
df_raw.info()

print("\nNumeric Summary (.describe()):")
print(df_raw.describe().round(2))

TARGET_COL = "Satisfaction"
print(f"\nTarget Column ('{TARGET_COL}') Value Counts:")
target_counts = df_raw[TARGET_COL].value_counts(dropna=False)
target_pct = df_raw[TARGET_COL].value_counts(normalize=True, dropna=False) * 100
print(pd.DataFrame({"count": target_counts, "percent": target_pct.round(2)}))

print("\nMissing Values per Column:")
missing = df_raw.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values")

print(f"\nExact duplicate rows: {df_raw.duplicated().sum()}")
if "ID" in df_raw.columns:
    print(f"Duplicate IDs: {df_raw['ID'].duplicated().sum()}")

cat_cols = df_raw.select_dtypes(include=["object", "category"]).columns.tolist()
print("\nUnique Values in Every Categorical Column:")
for col in cat_cols:
    print(f"  {col}: {df_raw[col].unique().tolist()}")

# Check rating columns (columns with values typically 0-5)
rating_cols = [
    c for c in df_raw.select_dtypes(include=[np.number]).columns
    if c not in {"ID", "Age", "Flight Distance", "Departure Delay", "Arrival Delay"}
]
print(f"\nIdentified {len(rating_cols)} service-rating columns: {rating_cols}")
zero_counts = (df_raw[rating_cols] == 0).sum()
print("Zero counts ('Not Applicable') in rating columns:")
print(zero_counts[zero_counts > 0])


# %% [markdown]
# ## Step 4: Data Cleaning

# %%
print("\n--- Step 4: Data Cleaning ---")
df_clean = df_raw.copy()

# 1. Drop pure identifier column so models cannot memorize row order / IDs
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped pure identifier column: 'ID'")

# 2. Drop duplicate rows if any exist
before_dups = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print(f"Removed {before_dups - len(df_clean)} duplicate rows (remaining: {len(df_clean):,})")

# 3. Impute missing values in 'Arrival Delay' with the median
# Why median? Arrival Delay is strongly right-skewed (mean ~15.1 min, median 0.0 min, max 1584 min);
# median is robust to extreme delay outliers and represents the typical on-time flight.
arrival_delay_median = float(df_clean["Arrival Delay"].median())
missing_arrival = int(df_clean["Arrival Delay"].isnull().sum())
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_delay_median)
print(
    f"Imputed {missing_arrival} missing values in 'Arrival Delay' with median = {arrival_delay_median:.1f} min"
)
print(f"Remaining NaNs in entire dataset: {int(df_clean.isnull().sum().sum())}")

# 4. Inspect and document handling of 0 ('Not Applicable') in service-rating columns
# We keep 0 as-is on the 0-5 scale rather than one-hot encoding all 14 rating columns (which would
# add ~70 sparse columns and break the natural 1-5 ordinal scale) or dropping rows (~15k rows lost).
# Tree-based models (Decision Tree, Random Forest, XGBoost) can split 0 vs 1-5 cleanly at threshold 0.5.
print("\nSatisfaction rate for rating == 0 ('Not Applicable') vs rating 1-5 (top columns with zeros):")
temp_target = (df_clean[TARGET_COL] == "Satisfied").astype(int)
for col in ["Departure and Arrival Time Convenience", "Ease of Online Booking", "In-flight Wifi Service", "Online Boarding"]:
    rate_zero = temp_target[df_clean[col] == 0].mean() * 100
    rate_nonzero = temp_target[df_clean[col] > 0].mean() * 100
    print(f"  {col}: score=0 -> {rate_zero:.1f}% satisfied | score 1-5 -> {rate_nonzero:.1f}% satisfied")


# %% [markdown]
# ## Step 5: Exploratory Data Analysis (EDA)

# %%
print("\n--- Step 5: Exploratory Data Analysis (saving charts to eda_charts/) ---")
sns.set_theme(style="whitegrid", palette="Set2")

df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda[TARGET_COL] == "Satisfied").astype(int)

# Chart 1: Target distribution count plot
fig, ax = plt.subplots(figsize=(7, 5))
order = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df_eda, x=TARGET_COL, order=order, hue=TARGET_COL, palette=["#e07a5f", "#2a9d8f"], legend=False, ax=ax)
total_n = len(df_eda)
for p in ax.patches:
    count = int(p.get_height())
    pct = 100.0 * count / total_n
    ax.annotate(f"{count:,}\n({pct:.1f}%)", (p.get_x() + p.get_width() / 2.0, count),
                ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Target Distribution: Passenger Satisfaction", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Passenger Count")
ax.set_ylim(0, total_n * 0.66)
plt.tight_layout()
plt.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

# Chart 2: Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
for ax, col in zip(axes.flat, cat_features):
    rates = (
        df_eda.groupby(col)["Satisfied_Flag"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    rates["pct"] = rates["mean"] * 100
    bars = sns.barplot(data=rates, x=col, y="pct", hue=col, palette="viridis", legend=False, ax=ax)
    for bar, (_, row) in zip(bars.patches, rates.iterrows()):
        ax.annotate(f"{row['pct']:.1f}%\n(n={int(row['count']):,})",
                    (bar.get_x() + bar.get_width() / 2.0, row["pct"]),
                    ha="center", va="bottom", fontsize=9)
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)
plt.suptitle("Satisfaction Rate Across Categorical Segments", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Chart 3: Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_eda, x="Age", hue=TARGET_COL, bins=35, kde=True, stat="density",
    common_norm=False, palette={"Neutral or Dissatisfied": "#e07a5f", "Satisfied": "#2a9d8f"}, ax=axes[0]
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(
    data=df_eda, x="Flight Distance", hue=TARGET_COL, bins=40, kde=True, stat="density",
    common_norm=False, palette={"Neutral or Dissatisfied": "#e07a5f", "Satisfied": "#2a9d8f"}, ax=axes[1]
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance (miles)")
plt.tight_layout()
plt.savefig(EDA_DIR / "03_age_and_distance_distributions.png", dpi=150)
plt.close(fig)

# Chart 4: Correlation heatmap of all numeric features (+ target flag)
numeric_df = df_eda.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    annot_kws={"size": 7}, linewidths=0.4, ax=ax
)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold", pad=12)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close(fig)

# Chart 5: Average satisfaction vs each of the 14 service-rating columns (0-5)
fig, axes = plt.subplots(4, 4, figsize=(18, 15))
for idx, col in enumerate(rating_cols):
    ax = axes.flat[idx]
    score_rates = df_eda.groupby(col)["Satisfied_Flag"].mean().mul(100).reset_index()
    sns.barplot(data=score_rates, x=col, y="Satisfied_Flag", hue=col, palette="crest", legend=False, ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1–5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)
for unused_idx in range(len(rating_cols), 16):
    axes.flat[unused_idx].axis("off")
plt.suptitle("Average Satisfaction Rate (%) by Service Rating (0–5)", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

saved_charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"Saved {len(saved_charts)} EDA charts to {EDA_DIR}: {saved_charts}")


# %% [markdown]
# ## Step 6: Feature Engineering & Encoding

# %%
print("\n--- Step 6: Feature Engineering & Encoding ---")
df_encoded = df_clean.copy()

# Encode target: Satisfied = 1, Neutral or Dissatisfied = 0
target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
df_encoded[TARGET_COL] = df_encoded[TARGET_COL].map(target_mapping)

# Use LabelEncoder for binary categorical columns (only 2 values -> clean 0/1 encoding without extra columns)
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
label_encoders = {}
for col in binary_cat_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le
    mapping_str = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"LabelEncoded '{col}': {mapping_str}")

# Use One-Hot Encoding for 'Class' (3 categories: Business, Economy, Economy Plus)
# Why? Alphabetical LabelEncoding would put Economy (1) between Business (0) and Economy Plus (2),
# creating a false ordering for linear models; one-hot encoding treats each cabin class cleanly.
class_categories = sorted(df_clean["Class"].unique().tolist())
df_encoded = pd.get_dummies(df_encoded, columns=["Class"], prefix="Class", dtype=int)
# Ensure deterministic column order for all Class_* columns
for cat in class_categories:
    col_name = f"Class_{cat}"
    if col_name not in df_encoded.columns:
        df_encoded[col_name] = 0
print(f"One-Hot Encoded 'Class' categories: {class_categories}")

X = df_encoded.drop(columns=[TARGET_COL])
y = df_encoded[TARGET_COL]
feature_columns = X.columns.tolist()
print(f"Total model features: {len(feature_columns)}")
print(f"Feature columns: {feature_columns}")


# %% [markdown]
# ## Step 7: Train-Test Split (80/20 Stratified)

# %%
print("\n--- Step 7: Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
print(f"Train satisfied rate: {y_train.mean():.4f} | Test satisfied rate: {y_test.mean():.4f}")


# %% [markdown]
# ## Step 8: Feature Scaling (StandardScaler fit on train only)

# %%
print("\n--- Step 8: Feature Scaling ---")
scaler = StandardScaler()
# Fit ONLY on training data to prevent test-set distribution leakage
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"StandardScaler fitted on X_train and saved to {MODELS_DIR / 'scaler.joblib'}")


# %% [markdown]
# ## Step 9: Model Building

# %%
print("\n--- Step 9: Training Classifiers ---")
# Regularized hyperparameters chosen to prevent tree overfitting while capturing non-linear patterns
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12, min_samples_leaf=20, min_samples_split=40, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=18, min_samples_leaf=4, min_samples_split=10,
        random_state=RANDOM_STATE, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=250, max_depth=6, learning_rate=0.1,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
    ),
}

trained_models = {}
for name, clf in models.items():
    clf.fit(X_train_scaled, y_train)
    trained_models[name] = clf
    print(f"  Trained {name}")


# %% [markdown]
# ## Step 10: Model Evaluation & Comparison (including Overfitting / Underfitting Check)

# %%
print("\n--- Step 10: Model Evaluation & Comparison ---")
comparison_rows = []
roc_data = {}

for name, clf in trained_models.items():
    y_train_pred = clf.predict(X_train_scaled)
    y_test_pred = clf.predict(X_test_scaled)
    y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_prob)
    cm = confusion_matrix(y_test, y_test_pred)
    gap = train_acc - test_acc

    comparison_rows.append({
        "Model": name,
        "Train Accuracy": round(train_acc, 4),
        "Test Accuracy": round(test_acc, 4),
        "Train-Test Gap": round(gap, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4),
    })

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_data[name] = (fpr, tpr, roc_auc)

    print(f"\n=== {name} ===")
    print(f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Gap: {gap:+.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_test_pred, target_names=["Neutral/Dissatisfied", "Satisfied"]))

comparison_df = pd.DataFrame(comparison_rows).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Model Comparison Table ===")
print(comparison_df.to_string(index=False))

# Check overfitting/underfitting health
max_gap = comparison_df["Train-Test Gap"].max()
print(f"\nOverfitting check: max (Train Acc - Test Acc) gap across all models = {max_gap:.4f}")
if max_gap > 0.03:
    print("WARNING: Potential overfitting detected (gap > 0.03).")
else:
    print("PASS: All models generalize well with train-test gap <= 0.03 and no underfitting.")

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = trained_models[best_model_name]
print(f"\nWINNER (Highest Test Accuracy): {best_model_name} (Test Accuracy = {best_row['Test Accuracy']:.4f}, F1 = {best_row['F1-Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f})")

# Grouped bar chart of Accuracy, F1-Score, and ROC-AUC across the 4 models
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1-Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
bars = sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_ylim(0.75, 1.03)
ax.legend(title="Metric", loc="lower right")
plt.tight_layout()
plt.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# Also save ROC Curves comparison chart
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (AUC = 0.5000)")
ax.set_title("ROC Curves Comparison (Test Set)", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)


# %% [markdown]
# ## Step 11: Feature Importance & Model Persistence

# %%
print("\n--- Step 11: Feature Importance & Artifact Persistence ---")

def get_feature_importance_df(model, cols):
    """Extract normalized feature importances from tree or linear models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        importances = importances / importances.sum()
    else:
        raise ValueError("Model does not expose feature_importances_ or coef_")
    return (
        pd.DataFrame({"Feature": cols, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

best_fi = get_feature_importance_df(best_model, feature_columns)
rf_fi = get_feature_importance_df(trained_models["Random Forest"], feature_columns)

print(f"\nTop 10 Features — {best_model_name} (Winner):")
print(best_fi.head(10).to_string(index=False))

print("\nTop 10 Features — Random Forest (Comparison):")
print(rf_fi.head(10).to_string(index=False))

# Plot top 12 features side-by-side for Winner and Random Forest
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.barplot(data=best_fi.head(12), y="Feature", x="Importance", hue="Feature", palette="viridis", legend=False, ax=axes[0])
axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score")
axes[0].set_ylabel("")

sns.barplot(data=rf_fi.head(12), y="Feature", x="Importance", hue="Feature", palette="magma", legend=False, ax=axes[1])
axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Importance Score")
axes[1].set_ylabel("")

plt.tight_layout()
plt.savefig(EDA_DIR / "08_feature_importance.png", dpi=150)
plt.close(fig)

# Persist winning model, encoders, feature column list, and metadata for inference API
encoders_bundle = {
    "label_encoders": label_encoders,
    "class_categories": class_categories,
    "target_mapping": target_mapping,
    "inverse_target_mapping": {0: "Neutral or Dissatisfied", 1: "Satisfied"},
    "arrival_delay_median": arrival_delay_median,
}
model_metadata = {
    "best_model_name": best_model_name,
    "metrics": comparison_df.to_dict(orient="records"),
    "top_features": best_fi.head(10).to_dict(orient="records"),
}

joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
joblib.dump(model_metadata, MODELS_DIR / "model_metadata.joblib")

print(f"\nSaved artifacts to {MODELS_DIR}:")
for fname in ["best_model.joblib", "scaler.joblib", "encoders.joblib", "feature_columns.joblib", "model_metadata.joblib"]:
    print(f"  - {fname}")
