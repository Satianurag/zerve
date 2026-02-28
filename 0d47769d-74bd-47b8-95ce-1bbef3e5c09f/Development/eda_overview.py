
import pandas as pd
import numpy as np

# Load the dataset
print("=" * 65)
print("  ZERVE HACKATHON DATASET — EXPLORATORY DATA ANALYSIS")
print("=" * 65)

hackathon_df = pd.read_csv("zerve_hackathon_for_reviewc8fa7c7.csv")

# ── 1. SHAPE & SIZE ────────────────────────────────────────────
print("\n📐 SHAPE & SIZE")
print(f"  Rows      : {hackathon_df.shape[0]:,}")
print(f"  Columns   : {hackathon_df.shape[1]:,}")
print(f"  Total cells: {hackathon_df.size:,}")
print(f"  Memory usage: {hackathon_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ── 2. COLUMN NAMES & DATA TYPES ──────────────────────────────
print("\n📋 COLUMN NAMES & DATA TYPES")
dtype_df = pd.DataFrame({
    "Column": hackathon_df.columns,
    "DType":  hackathon_df.dtypes.values,
    "Non-Null": hackathon_df.notnull().sum().values,
    "Null":     hackathon_df.isnull().sum().values,
    "Null%":   (hackathon_df.isnull().mean() * 100).round(2).values
})
print(dtype_df.to_string(index=False))

# ── 3. SAMPLE ROWS ─────────────────────────────────────────────
print("\n👀 SAMPLE ROWS (first 5)")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(hackathon_df.head(5).to_string(index=True))

# ── 4. MISSING VALUES ──────────────────────────────────────────
print("\n🔍 MISSING VALUES PER COLUMN")
missing = hackathon_df.isnull().sum()
missing_pct = (hackathon_df.isnull().mean() * 100).round(2)
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing %", ascending=False)
if missing_df.empty:
    print("  ✅ No missing values found!")
else:
    print(missing_df.to_string())

# ── 5. BASIC STATISTICS FOR NUMERIC COLUMNS ───────────────────
print("\n📊 BASIC STATISTICS — NUMERIC COLUMNS")
numeric_cols = hackathon_df.select_dtypes(include=[np.number])
if not numeric_cols.empty:
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.float_format", "{:.4f}".format):
        print(numeric_cols.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.to_string())
else:
    print("  No numeric columns found.")

# ── 6. CATEGORICAL COLUMNS — UNIQUE VALUE COUNTS & DISTRIBUTIONS ──
print("\n🗂️  CATEGORICAL COLUMNS — UNIQUE VALUE COUNTS & TOP VALUES")
cat_cols = hackathon_df.select_dtypes(include=["object", "category", "bool"])
if not cat_cols.empty:
    for col in cat_cols.columns:
        n_unique = hackathon_df[col].nunique()
        top_vals = hackathon_df[col].value_counts(dropna=False).head(10)
        print(f"\n  Column: '{col}'  |  Unique values: {n_unique:,}")
        for val, cnt in top_vals.items():
            pct = cnt / len(hackathon_df) * 100
            print(f"    {str(val):<35} {cnt:>8,}  ({pct:.2f}%)")
else:
    print("  No categorical columns found.")

# ── 7. DATETIME COLUMNS ───────────────────────────────────────
print("\n📅 DATETIME DETECTION (object columns that look like dates)")
obj_cols = hackathon_df.select_dtypes(include="object").columns
for col in obj_cols[:10]:  # check first 10 object cols
    sample = hackathon_df[col].dropna().head(5).tolist()
    try:
        parsed = pd.to_datetime(hackathon_df[col], infer_datetime_format=True, errors="coerce")
        valid_frac = parsed.notnull().mean()
        if valid_frac > 0.8:
            print(f"  📅 '{col}' looks like a datetime (valid parse rate: {valid_frac:.0%})")
            print(f"     Range: {parsed.min()} → {parsed.max()}")
    except Exception:
        pass

# ── 8. DUPLICATE ROWS ─────────────────────────────────────────
print("\n🔁 DUPLICATE ROWS")
n_dupes = hackathon_df.duplicated().sum()
print(f"  Duplicate rows: {n_dupes:,}  ({n_dupes/len(hackathon_df)*100:.2f}%)")

# ── 9. NOTABLE PATTERNS & OBSERVATIONS ──────────────────────
print("\n💡 NOTABLE PATTERNS & OBSERVATIONS")
# High-cardinality object columns
for col in hackathon_df.select_dtypes(include="object").columns:
    ratio = hackathon_df[col].nunique() / len(hackathon_df)
    if ratio > 0.9:
        print(f"  ⚠️  '{col}' is very high-cardinality ({ratio:.0%} unique) — possible ID/free-text column")

# Columns with a single unique value
single_val_cols = [col for col in hackathon_df.columns if hackathon_df[col].nunique() <= 1]
if single_val_cols:
    print(f"  ⚠️  Constant/empty columns (only 1 unique value): {single_val_cols}")

# Numeric columns with high skew
for col in numeric_cols.columns:
    skew = hackathon_df[col].skew()
    if abs(skew) > 2:
        print(f"  ⚠️  '{col}' is highly skewed (skew={skew:.2f}) — consider log transform")

# Columns with >50% missing
heavily_missing = [col for col in hackathon_df.columns if hackathon_df[col].isnull().mean() > 0.5]
if heavily_missing:
    print(f"  ⚠️  Columns with >50% missing values: {heavily_missing}")

# Summarise numeric vs categorical split
n_num = len(numeric_cols.columns)
n_cat = len(cat_cols.columns)
n_other = hackathon_df.shape[1] - n_num - n_cat
print(f"\n  🧮 Column type breakdown:")
print(f"     Numeric    : {n_num}")
print(f"     Categorical: {n_cat}")
print(f"     Other      : {n_other}")

print("\n" + "=" * 65)
print("  ✅ EDA COMPLETE")
print("=" * 65)
