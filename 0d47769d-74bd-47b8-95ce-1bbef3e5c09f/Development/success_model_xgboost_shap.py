
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report, roc_auc_score,
    mean_squared_error, r2_score, f1_score
)
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings('ignore')

# ─── Zerve Design System ───────────────────────────────────────────────────────
BG        = '#1D1D20'
TEXT_PRI  = '#fbfbff'
TEXT_SEC  = '#909094'
ZERVE_PAL = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF',
             '#1F77B4', '#9467BD', '#8C564B', '#E377C2', '#ffd400']
HIGHLIGHT = '#ffd400'
SUCCESS   = '#17b26a'
WARN      = '#f04438'

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': BG,
    'axes.edgecolor': TEXT_SEC, 'axes.labelcolor': TEXT_PRI,
    'xtick.color': TEXT_SEC, 'ytick.color': TEXT_SEC,
    'text.color': TEXT_PRI, 'font.family': 'sans-serif',
    'axes.spines.top': False, 'axes.spines.right': False,
})

print("=" * 70)
print("  GRADIENT BOOSTED SUCCESS PREDICTION  |  sklearn HGBR + SHAP-equiv")
print("=" * 70)

# ─── 1. FEATURE SELECTION ─────────────────────────────────────────────────────
BEHAVIOR_FEATURES = [
    'total_events', 'event_diversity', 'agent_tool_call_count', 'block_run_count',
    'canvas_create_count', 'agent_session_count', 'block_create_count', 'refactor_count',
    'deploy_event_count', 'canvases_accessed', 'fleet_usage_count', 'connection_event_count',
    'lifespan_days', 'active_days', 'session_count',
    'addon_credits_event_count', 'credits_exceeded_count', 'total_credits_consumed'
]

X_model = feat_user_matrix[BEHAVIOR_FEATURES].copy().astype(float)
y_score = feat_user_matrix['success_score'].copy()
y_tier  = feat_user_matrix['success_tier'].copy()

TIER_ORDER = ['Low', 'Developing', 'Intermediate', 'Advanced', 'Champion']
tier_to_int = {t: i for i, t in enumerate(TIER_ORDER)}
y_tier_enc = y_tier.map(tier_to_int).astype(int)

print(f"\n📊 Dataset: {X_model.shape[0]:,} users × {X_model.shape[1]} behavioral features")
print(f"   Target (regression): success_score  (range: {y_score.min():.3f}–{y_score.max():.3f})")
print(f"   Target (classification): success_tier (5 tiers)\n")
print("   Tier distribution:")
for t in TIER_ORDER:
    n = (y_tier == t).sum()
    print(f"     {t:<15}: {n:>5,}  ({n/len(y_tier)*100:.1f}%)")

# ─── 2. TRAIN/TEST SPLIT ──────────────────────────────────────────────────────
X_train, X_test, y_train_s, y_test_s, y_train_t, y_test_t = train_test_split(
    X_model, y_score, y_tier_enc,
    test_size=0.2, random_state=42, stratify=y_tier_enc
)
print(f"\n✂️  Split: {len(X_train):,} train | {len(X_test):,} test  (80/20, stratified)")

# ─── 3A. REGRESSION MODEL  (HistGradientBoostingRegressor — fastest sklearn GBDT) ──
print("\n\n🤖 Training Gradient Boosted Regressor (HistGradientBoostingRegressor)...")

gbr = HistGradientBoostingRegressor(
    max_iter=500,
    max_depth=5,
    learning_rate=0.05,
    min_samples_leaf=10,
    l2_regularization=0.1,
    max_bins=255,
    early_stopping=True,
    n_iter_no_change=30,
    validation_fraction=0.1,
    random_state=42,
    verbose=0
)
gbr.fit(X_train, y_train_s)

y_pred_reg = gbr.predict(X_test)
rmse  = np.sqrt(mean_squared_error(y_test_s, y_pred_reg))
r2    = r2_score(y_test_s, y_pred_reg)
mae   = np.mean(np.abs(y_test_s - y_pred_reg))
_n_iters = gbr.n_iter_

print(f"   ✅ Regression Results:")
print(f"      Iterations used : {_n_iters}")
print(f"      RMSE  : {rmse:.4f}")
print(f"      MAE   : {mae:.4f}")
print(f"      R²    : {r2:.4f}  ({'excellent' if r2 > 0.85 else 'good' if r2 > 0.70 else 'moderate'})")

# 5-fold CV R²
cv_gbr = HistGradientBoostingRegressor(
    max_iter=300, max_depth=5, learning_rate=0.05,
    min_samples_leaf=10, l2_regularization=0.1, random_state=42, verbose=0
)
cv_r2 = cross_val_score(cv_gbr, X_model, y_score, cv=5, scoring='r2')
print(f"      5-fold CV R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

# ─── 3B. CLASSIFICATION MODEL ─────────────────────────────────────────────────
print("\n\n🤖 Training Gradient Boosted Classifier (HistGradientBoostingClassifier)...")

# Compute class weights
_cls_counts = np.bincount(y_train_t)
_class_weight = {i: len(y_train_t) / (len(_cls_counts) * c) for i, c in enumerate(_cls_counts)}
# HGBC doesn't take class_weight directly; use sample weights
_sample_weights = np.array([_class_weight[y] for y in y_train_t])

gbc = HistGradientBoostingClassifier(
    max_iter=500,
    max_depth=5,
    learning_rate=0.05,
    min_samples_leaf=5,
    l2_regularization=0.1,
    early_stopping=True,
    n_iter_no_change=30,
    validation_fraction=0.1,
    random_state=42,
    verbose=0
)
gbc.fit(X_train, y_train_t, sample_weight=_sample_weights)

y_pred_clf  = gbc.predict(X_test)
y_pred_prob = gbc.predict_proba(X_test)

acc   = (y_pred_clf == y_test_t).mean()
f1_w  = f1_score(y_test_t, y_pred_clf, average='weighted')
auc   = roc_auc_score(y_test_t, y_pred_prob, multi_class='ovr', average='weighted')

print(f"   ✅ Classification Results:")
print(f"      Accuracy        : {acc:.4f}")
print(f"      Weighted F1     : {f1_w:.4f}")
print(f"      AUC-ROC (macro) : {auc:.4f}")

_report = classification_report(y_test_t, y_pred_clf, target_names=TIER_ORDER, zero_division=0)
print(f"\n   Classification Report:")
for _line in _report.split('\n'):
    print(f"      {_line}")

# ─── 4. SHAP-EQUIVALENT: PERMUTATION IMPORTANCE (model-agnostic, unbiased) ──────
print("\n\n🔍 Computing Permutation Feature Importance (SHAP-equivalent, n=50 repeats)...")

perm_imp = permutation_importance(
    gbr, X_test, y_test_s,
    n_repeats=50,
    random_state=42,
    n_jobs=-1,
    scoring='r2'
)

perm_imp_series = pd.Series(
    perm_imp.importances_mean,
    index=BEHAVIOR_FEATURES
).sort_values(ascending=False)

perm_imp_std = pd.Series(perm_imp.importances_std, index=BEHAVIOR_FEATURES)

# Also compute GBM's built-in feature importance (mean decrease in impurity)
gbm_fi_series = pd.Series(
    gbr._raw_predict(X_model).flatten()  # can't directly — use perm importance as primary
)
# Use permutation importance as primary SHAP-equivalent
mean_abs_importance = perm_imp_series

print(f"\n   ✅ Permutation importance computed ({len(X_test):,} test samples, 50 repeats)")
print(f"\n   {'Rank':<6} {'Feature':<35} {'Δ R²':>10}  {'Std':>8}  {'% Share':>8}")
print("   " + "─" * 70)
_total_imp = mean_abs_importance.clip(lower=0).sum()
_total_imp = max(_total_imp, 1e-9)
for _rank, _feat in enumerate(mean_abs_importance.index, 1):
    _val = mean_abs_importance[_feat]
    _std = perm_imp_std[_feat]
    _pct = max(_val, 0) / _total_imp * 100
    _bar = '█' * int(_pct / 2)
    print(f"   {_rank:<6} {_feat:<35} {_val:>+10.5f}  {_std:>8.5f}  {_pct:>7.1f}%  {_bar}")

# Top 7 by absolute importance
top7_features = mean_abs_importance.abs().sort_values(ascending=False).head(7).index.tolist()
print(f"\n\n   🏆 TOP 7 BEHAVIORS PREDICTING SUCCESS (by permutation importance):")
for _i, _f in enumerate(top7_features, 1):
    _val = mean_abs_importance[_f]
    print(f"      {_i}. {_f:<35}  ΔR² = {_val:+.5f}  (removing this feature drops R² by {abs(_val)*100:.1f}pp)")

# Direction of effect (Spearman rho)
print(f"\n\n   📐 DIRECTION OF IMPACT (Spearman correlation with success_score):")
for _f in top7_features:
    _rho, _ = scipy_stats.spearmanr(X_model[_f], y_score)
    _dir = '+' if _rho > 0 else '−'
    print(f"      {_dir} {_f:<35}  ρ = {_rho:+.4f}")

# ─── 5. TIER PROFILES ────────────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("  TIER BEHAVIORAL FINGERPRINTS")
print("=" * 70)

tier_profiles = feat_user_matrix.groupby('success_tier', observed=True)[BEHAVIOR_FEATURES].median()
tier_profiles = tier_profiles.loc[TIER_ORDER]

for _tier in TIER_ORDER:
    _row = tier_profiles.loc[_tier]
    _n   = (y_tier == _tier).sum()
    print(f"\n  ┌─ {_tier.upper()} ({_n:,} users) ─────────────────────────────────")
    for _f in top7_features:
        print(f"  │   {_f:<35}: {_row[_f]:>10.1f}")
    print(f"  └─────────────────────────────────────────────────────────")

# ─── 6. KEY BEHAVIORAL INSIGHTS ──────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("  KEY BEHAVIORAL INSIGHTS  —  QUANTIFIED IMPACT")
print("=" * 70)

champ = tier_profiles.loc['Champion']
low   = tier_profiles.loc['Low']
ratios_champ_vs_low = {}
for _f in top7_features:
    _low_val = max(low[_f], 0.1)
    ratios_champ_vs_low[_f] = champ[_f] / _low_val

print(f"\n   Champion vs Low users — multiplier per behavior:\n")
for _f in top7_features:
    _imp = mean_abs_importance[_f]
    _mult = ratios_champ_vs_low[_f]
    print(f"   • {_f:<35}  ×{_mult:>6.1f}  (ΔR²: {_imp:+.5f})")

print(f"\n\n   Statistical Evidence (Spearman correlations with success_score):")
print(f"\n   {'Feature':<35} {'Spearman ρ':>12}  {'p-value':>12}  {'Sig'}")
print("   " + "─" * 70)
for _f in top7_features:
    _rho, _p = scipy_stats.spearmanr(X_model[_f], y_score)
    _sig = '***' if _p < 0.001 else '**' if _p < 0.01 else '*' if _p < 0.05 else 'ns'
    print(f"   {_f:<35} {_rho:>+12.4f}  {_p:>12.2e}  {_sig}")

# ─── EXPORT VARIABLES ─────────────────────────────────────────────────────────
model_gbr               = gbr
model_gbc               = gbc
shap_mean_abs           = mean_abs_importance       # ΔR² permutation importance
perm_imp_df             = pd.DataFrame({'importance': perm_imp_series, 'std': perm_imp_std})
top7_behavior_features  = top7_features
tier_profile_df         = tier_profiles
model_r2                = r2
model_auc               = auc
model_f1                = f1_w
behavior_feature_cols   = BEHAVIOR_FEATURES
tier_ratios_df          = pd.Series(ratios_champ_vs_low)

print("\n\n✅ Gradient Boosting + Permutation Importance analysis complete.")
print(f"   Model: HistGradientBoostingRegressor  |  R²={r2:.4f}  CV R²={cv_r2.mean():.4f}")
print(f"   Classifier: HistGradientBoostingClassifier  |  F1={f1_w:.4f}  AUC={auc:.4f}")
print(f"   Top 7 behaviors: {top7_features}")
