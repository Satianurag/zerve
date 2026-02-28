
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ─── Zerve Design System ───────────────────────────────────────────────────────
BG        = '#1D1D20'
TEXT_PRI  = '#fbfbff'
TEXT_SEC  = '#909094'
HIGHLIGHT = '#ffd400'
SUCCESS   = '#17b26a'
WARN      = '#f04438'
TIER_COLORS = {
    'Low': '#FF9F9B', 'Developing': '#FFB482',
    'Intermediate': '#A1C9F4', 'Advanced': '#8DE5A1', 'Champion': '#ffd400'
}

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': BG,
    'axes.edgecolor': TEXT_SEC, 'axes.labelcolor': TEXT_PRI,
    'xtick.color': TEXT_SEC, 'ytick.color': TEXT_SEC,
    'text.color': TEXT_PRI, 'font.family': 'sans-serif',
    'axes.spines.top': False, 'axes.spines.right': False,
})

TIER_ORDER = ['Low', 'Developing', 'Intermediate', 'Advanced', 'Champion']

_LABEL_MAP = {
    'total_events': 'Total Events',
    'event_diversity': 'Event Diversity',
    'lifespan_days': 'Lifespan (days)',
    'block_create_count': 'Block Creates',
    'agent_session_count': 'Agent Sessions',
    'agent_tool_call_count': 'AI Tool Calls',
    'session_count': 'Sessions',
    'active_days': 'Active Days',
    'block_run_count': 'Block Runs',
    'refactor_count': 'Refactors',
    'addon_credits_event_count': 'Addon Credits',
    'credits_exceeded_count': 'Credits Exceeded',
    'connection_event_count': 'Connections',
    'total_credits_consumed': 'Credits Used',
    'fleet_usage_count': 'Fleet Usage',
    'deploy_event_count': 'Deploy Events',
    'canvases_accessed': 'Canvases',
    'canvas_create_count': 'Canvas Creates',
}

# Recompute champion vs low ratios locally (avoids serialization edge cases)
_champ_row = tier_profile_df.loc['Champion']
_low_row   = tier_profile_df.loc['Low']
_ratios_local = {f: _champ_row[f] / max(_low_row[f], 0.1) for f in top7_behavior_features}

# ─────────────────────────────────────────────────────────────────────────────
# CHART 1: Feature Importance
# ─────────────────────────────────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(11, 7))
fig1.patch.set_facecolor(BG)
ax1.set_facecolor(BG)

_sorted_imp = perm_imp_df.sort_values('importance', ascending=True)
_labels     = [_LABEL_MAP.get(f, f) for f in _sorted_imp.index]
_vals       = _sorted_imp['importance'].values
_stds       = _sorted_imp['std'].values
_colors     = [HIGHLIGHT if v >= 0.03 else '#A1C9F4' if v >= 0.01 else TEXT_SEC for v in _vals]

_bars = ax1.barh(_labels, _vals, xerr=_stds, color=_colors,
                  error_kw=dict(ecolor=TEXT_SEC, capsize=3, linewidth=1), height=0.6)
for _bar, _v in zip(_bars, _vals):
    if _v > 0.001:
        ax1.text(_v + 0.003, _bar.get_y() + _bar.get_height()/2,
                 f'{_v:.3f}', va='center', ha='left', color=TEXT_PRI, fontsize=9)

ax1.set_xlabel('Permutation Importance (ΔR² when feature is shuffled)', color=TEXT_SEC, fontsize=11)
ax1.set_title('Behavioral Drivers of User Success\nGradient Boosted Model  |  Permutation Importance (50 repeats)',
              color=TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
ax1.axvline(0, color=TEXT_SEC, linewidth=0.5)
_patches = [
    mpatches.Patch(color=HIGHLIGHT, label='High impact (ΔR² ≥ 0.03)'),
    mpatches.Patch(color='#A1C9F4',  label='Moderate impact (ΔR² ≥ 0.01)'),
    mpatches.Patch(color=TEXT_SEC,   label='Low impact (ΔR² < 0.01)'),
]
ax1.legend(handles=_patches, loc='lower right', framealpha=0.2, fontsize=9,
           labelcolor=TEXT_PRI, facecolor=BG, edgecolor=TEXT_SEC)
plt.tight_layout()
feature_importance_chart = fig1
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# CHART 2: Tier Behavioral Fingerprint
# ─────────────────────────────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(13, 6))
fig2.patch.set_facecolor(BG)
ax2.set_facecolor(BG)

_top7_labels   = [_LABEL_MAP.get(f, f) for f in top7_behavior_features]
_tier_data_log = np.log1p(tier_profile_df[top7_behavior_features])
_n_feats = len(top7_behavior_features)
_n_tiers = len(TIER_ORDER)
_x_pos   = np.arange(_n_feats)
_width   = 0.14

for _i, _tier in enumerate(TIER_ORDER):
    _offset = (_i - _n_tiers // 2) * _width
    ax2.bar(_x_pos + _offset, _tier_data_log.loc[_tier].values, _width,
            label=_tier, color=TIER_COLORS[_tier], alpha=0.85)

ax2.set_xticks(_x_pos)
ax2.set_xticklabels(_top7_labels, rotation=30, ha='right', fontsize=10)
ax2.set_ylabel('Median Value  (log₁₊ scale)', color=TEXT_SEC, fontsize=11)
ax2.set_title('Behavioral Fingerprint by Success Tier\nTop 7 Predictive Behaviors  |  Median per Tier  (log scale)',
              color=TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
ax2.legend(loc='upper right', framealpha=0.2, fontsize=9,
           labelcolor=TEXT_PRI, facecolor=BG, edgecolor=TEXT_SEC)
plt.tight_layout()
tier_fingerprint_chart = fig2
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# CHART 3: Champion vs Low multiplier
# ─────────────────────────────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(10, 5))
fig3.patch.set_facecolor(BG)
ax3.set_facecolor(BG)

_ratio_vals  = [_ratios_local[f] for f in top7_behavior_features]
_ratio_labels = [_LABEL_MAP.get(f, f) for f in top7_behavior_features]
_ratio_colors = [HIGHLIGHT if r > 50 else '#8DE5A1' if r > 10 else '#A1C9F4' for r in _ratio_vals]

_bars3 = ax3.bar(_ratio_labels, _ratio_vals, color=_ratio_colors, alpha=0.9, width=0.6)
for _b3, _r in zip(_bars3, _ratio_vals):
    ax3.text(_b3.get_x() + _b3.get_width()/2, _b3.get_height() + 0.5,
             f'×{_r:.0f}', ha='center', va='bottom', color=TEXT_PRI, fontsize=10, fontweight='bold')

ax3.set_ylabel('Champion ÷ Low User Ratio (median)', color=TEXT_SEC, fontsize=11)
ax3.set_title('How Much More Champions Do vs Low Users\nMedian Champion ÷ Median Low per Top Behavior',
              color=TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
ax3.set_xticks(range(len(_ratio_labels)))
ax3.set_xticklabels(_ratio_labels, rotation=25, ha='right', fontsize=10)
ax3.axhline(1, color=TEXT_SEC, linewidth=0.8, linestyle='--', alpha=0.6)
plt.tight_layout()
champion_vs_low_chart = fig3
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# CHART 4: Model performance
# ─────────────────────────────────────────────────────────────────────────────
fig4, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 5))
fig4.patch.set_facecolor(BG)
ax_l.set_facecolor(BG)
ax_r.set_facecolor(BG)

# Predicted vs actual
_y_pred_v = model_gbr.predict(X_test)
_y_test_v = y_test_s.values
_pred_bins = pd.cut(_y_pred_v, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01],
                    labels=TIER_ORDER, include_lowest=True)
_dot_cols = [TIER_COLORS.get(str(t), TEXT_SEC) for t in _pred_bins]
ax_l.scatter(_y_test_v, _y_pred_v, c=_dot_cols, alpha=0.35, s=15, linewidths=0)
ax_l.plot([0, 1], [0, 1], color=HIGHLIGHT, linewidth=1.5, linestyle='--')
ax_l.set_xlabel('Actual Success Score', color=TEXT_SEC, fontsize=11)
ax_l.set_ylabel('Predicted Success Score', color=TEXT_SEC, fontsize=11)
ax_l.set_title(f'Predicted vs Actual\nR² = {model_r2:.4f}  |  RMSE = {rmse:.4f}',
               color=TEXT_PRI, fontsize=11, fontweight='bold', pad=10)
ax_l.spines['top'].set_visible(False); ax_l.spines['right'].set_visible(False)
ax_l.tick_params(colors=TEXT_SEC)

# CV R² from cv_r2 array
_cv_mean = float(np.mean(cv_r2))

_metric_names  = ['R²\n(Regressor)', '5-fold CV R²', 'AUC-ROC\n(Classifier)', 'Weighted F1\n(Classifier)']
_metric_values = [model_r2, _cv_mean, model_auc, model_f1]
_metric_colors = [SUCCESS, SUCCESS, '#A1C9F4', '#8DE5A1']

_mbars = ax_r.bar(_metric_names, _metric_values, color=_metric_colors, alpha=0.9, width=0.5)
for _mb, _mv in zip(_mbars, _metric_values):
    ax_r.text(_mb.get_x() + _mb.get_width()/2, _mv + 0.003,
              f'{_mv:.4f}', ha='center', va='bottom', color=TEXT_PRI, fontsize=11, fontweight='bold')

ax_r.set_ylim(0.9, 1.015)
ax_r.set_ylabel('Score', color=TEXT_SEC, fontsize=11)
ax_r.set_title('Model Performance Summary\nHistGradientBoosting  |  sklearn 1.2',
               color=TEXT_PRI, fontsize=11, fontweight='bold', pad=10)
ax_r.spines['top'].set_visible(False); ax_r.spines['right'].set_visible(False)
ax_r.tick_params(colors=TEXT_SEC)
ax_r.axhline(0.95, color=TEXT_SEC, linewidth=0.7, linestyle=':', alpha=0.6)

plt.tight_layout()
model_performance_chart = fig4
plt.show()

print("✅ All 4 visualizations generated:")
print("   1. feature_importance_chart  — permutation importance ranking (ΔR²)")
print("   2. tier_fingerprint_chart    — behavioral fingerprints per tier (log scale)")
print("   3. champion_vs_low_chart     — Champion÷Low multiplier per top behavior")
print("   4. model_performance_chart   — R², CV R², AUC, F1 + predicted vs actual")
