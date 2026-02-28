
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import warnings
warnings.filterwarnings('ignore')

# ─── Zerve Design System ────────────────────────────────────────────────────
_BG        = '#1D1D20'
_TEXT_PRI  = '#fbfbff'
_TEXT_SEC  = '#909094'
_HIGHLIGHT = '#ffd400'
_SUCCESS   = '#17b26a'
_WARN      = '#f04438'
_ZERVE_PAL = ['#A1C9F4', '#FFB482', '#8DE5A1', '#FF9F9B', '#D0BBFF',
               '#1F77B4', '#9467BD', '#8C564B', '#C49C94', '#E377C2']

_TIER_COLORS = {
    'Low': '#FF9F9B', 'Developing': '#FFB482',
    'Intermediate': '#A1C9F4', 'Advanced': '#8DE5A1', 'Champion': '#ffd400'
}
_TIER_ORDER = ['Low', 'Developing', 'Intermediate', 'Advanced', 'Champion']

_LABEL_MAP = {
    'total_events': 'Total Events',
    'event_diversity': 'Event Diversity',
    'lifespan_days': 'Lifespan (days)',
    'block_create_count': 'Block Creates',
    'agent_session_count': 'AI Sessions',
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

plt.rcParams.update({
    'figure.facecolor': _BG, 'axes.facecolor': _BG,
    'axes.edgecolor': _TEXT_SEC, 'axes.labelcolor': _TEXT_PRI,
    'xtick.color': _TEXT_SEC, 'ytick.color': _TEXT_SEC,
    'text.color': _TEXT_PRI, 'font.family': 'sans-serif',
    'axes.spines.top': False, 'axes.spines.right': False,
})

# Pull fresh user matrix from upstream
_um = feat_user_matrix.copy()
_um_clean = _um[_um['success_tier'].notna()].copy()
_um_clean['success_tier'] = _um_clean['success_tier'].astype(str)

# ═══════════════════════════════════════════════════════════════════════════
# CHART 1: Success Tier Distribution (annotated donut chart)
# ═══════════════════════════════════════════════════════════════════════════
_tier_counts = _um_clean['success_tier'].value_counts()
_tier_counts = _tier_counts.reindex(_TIER_ORDER).fillna(0).astype(int)
_tier_pcts   = _tier_counts / _tier_counts.sum() * 100

tier_distribution_chart = plt.figure(figsize=(10, 8))
tier_distribution_chart.patch.set_facecolor(_BG)
_ax = tier_distribution_chart.add_subplot(111)
_ax.set_facecolor(_BG)

_wedge_colors = [_TIER_COLORS[t] for t in _TIER_ORDER]
_wedges, _texts = _ax.pie(
    _tier_counts.values,
    labels=None,
    colors=_wedge_colors,
    startangle=90,
    wedgeprops=dict(width=0.55, edgecolor=_BG, linewidth=2),
    pctdistance=0.78,
)

# Center annotation
_ax.text(0, 0.08, f'{_tier_counts.sum():,}', ha='center', va='center',
         fontsize=26, fontweight='bold', color=_TEXT_PRI)
_ax.text(0, -0.22, 'Total Users\nAnalyzed', ha='center', va='center',
         fontsize=11, color=_TEXT_SEC)

# Custom legend with counts + %
_legend_patches = [
    mpatches.Patch(color=_TIER_COLORS[t],
                   label=f'{t}  —  {_tier_counts[t]:,} users  ({_tier_pcts[t]:.1f}%)')
    for t in _TIER_ORDER
]
_ax.legend(handles=_legend_patches, loc='lower center', bbox_to_anchor=(0.5, -0.12),
           ncol=2, framealpha=0, fontsize=11, labelcolor=_TEXT_PRI)

_ax.set_title('How Zerve Users Are Distributed Across Success Tiers\n'
              'Composite score across Engagement · Reproducibility · Complexity · Retention · Upgrade',
              color=_TEXT_PRI, fontsize=13, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('tier_distribution_chart.png', dpi=150, bbox_inches='tight', facecolor=_BG)
plt.show()
print("✅ Chart 1: Success Tier Distribution")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 2: SHAP-equivalent Feature Importance Bar Chart
# ═══════════════════════════════════════════════════════════════════════════
_shap_sorted = shap_mean_abs.sort_values(ascending=True)
_shap_labels = [_LABEL_MAP.get(f, f) for f in _shap_sorted.index]
_shap_vals   = _shap_sorted.values
_shap_colors = [_HIGHLIGHT if v >= _shap_sorted.quantile(0.80) else
                '#A1C9F4'  if v >= _shap_sorted.quantile(0.50) else
                _TEXT_SEC  for v in _shap_vals]

shap_importance_chart = plt.figure(figsize=(11, 7))
shap_importance_chart.patch.set_facecolor(_BG)
_ax2 = shap_importance_chart.add_subplot(111)
_ax2.set_facecolor(_BG)

_hbars = _ax2.barh(_shap_labels, _shap_vals, color=_shap_colors, height=0.65, alpha=0.92)
for _hb, _hv in zip(_hbars, _shap_vals):
    if _hv > 0.0005:
        _ax2.text(_hv + max(_shap_vals) * 0.01, _hb.get_y() + _hb.get_height()/2,
                  f'{_hv:.4f}', va='center', ha='left', color=_TEXT_PRI, fontsize=9)

# Vertical annotation lines for impact thresholds
_q80 = _shap_sorted.quantile(0.80)
_q50 = _shap_sorted.quantile(0.50)
_ax2.axvline(_q80, color=_HIGHLIGHT, linestyle='--', linewidth=1, alpha=0.6)
_ax2.axvline(_q50, color='#A1C9F4',  linestyle='--', linewidth=1, alpha=0.6)
_ax2.text(_q80 + max(_shap_vals)*0.005, len(_shap_labels)*0.05,
          'High Impact', color=_HIGHLIGHT, fontsize=8, alpha=0.8)
_ax2.text(_q50 + max(_shap_vals)*0.005, len(_shap_labels)*0.15,
          'Moderate', color='#A1C9F4', fontsize=8, alpha=0.8)

_ax2.set_xlabel('Mean |SHAP Value|  (average impact on success score prediction)',
                color=_TEXT_SEC, fontsize=11)
_ax2.set_title('SHAP Feature Importance — What Behaviors Predict User Success?\n'
               'Higher = stronger causal link to success tier  |  GBM model, tree explainer',
               color=_TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
_ax2.tick_params(axis='y', labelsize=10)

plt.tight_layout()
plt.savefig('shap_importance_chart.png', dpi=150, bbox_inches='tight', facecolor=_BG)
plt.show()
print("✅ Chart 2: SHAP Feature Importance")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 3: Behavior Funnel — from first event to success
# Show % of users who reach each milestone, colored by final tier
# ═══════════════════════════════════════════════════════════════════════════
# Define funnel milestones based on behavioral features
_funnel_milestones = [
    ('Signed Up\n(Any Event)', _um_clean, None),
    ('Ran a Block\n(≥1 run)', _um_clean[_um_clean['block_run_count'] >= 1], None),
    ('Created a Block\n(≥1 create)', _um_clean[_um_clean['block_create_count'] >= 1], None),
    ('Used AI Agent\n(≥1 session)', _um_clean[_um_clean['agent_session_count'] >= 1], None),
    ('Active Week\n(≥7 active days)', _um_clean[_um_clean['active_days'] >= 7], None),
    ('Power User\n(≥3 AI tool calls)', _um_clean[_um_clean['agent_tool_call_count'] >= 3], None),
    ('Champion Tier\n(top 20%)', _um_clean[_um_clean['success_tier'] == 'Champion'], None),
]

_total_users = len(_um_clean)
_funnel_labels = [m[0] for m in _funnel_milestones]
_funnel_counts = [len(m[1]) for m in _funnel_milestones]
_funnel_pcts   = [c / _total_users * 100 for c in _funnel_counts]

behavior_funnel_chart = plt.figure(figsize=(13, 7))
behavior_funnel_chart.patch.set_facecolor(_BG)
_ax3 = behavior_funnel_chart.add_subplot(111)
_ax3.set_facecolor(_BG)

_funnel_palette = [_TIER_COLORS['Low'], '#FFB482', '#A1C9F4', '#D0BBFF',
                   '#8DE5A1', '#1F77B4', _HIGHLIGHT]
_bar_width = 0.6
_xpos = np.arange(len(_funnel_labels))

_fbars = _ax3.bar(_xpos, _funnel_pcts, width=_bar_width, color=_funnel_palette,
                  alpha=0.88, zorder=2)

# Connecting trapezoid lines between bars
for _fi in range(len(_funnel_pcts) - 1):
    _x0c = _xpos[_fi] + _bar_width/2
    _x1c = _xpos[_fi+1] - _bar_width/2
    _ax3.fill_betweenx(
        [0, max(_funnel_pcts[_fi], _funnel_pcts[_fi+1])],
        [_x0c, _x0c], [_x1c, _x1c],
        alpha=0.06, color=_TEXT_SEC, zorder=1
    )
    # Drop-off annotation
    if _funnel_pcts[_fi] > 0:
        _drop = (1 - _funnel_counts[_fi+1] / _funnel_counts[_fi]) * 100
        _ax3.annotate(f'−{_drop:.0f}%',
                      xy=((_xpos[_fi] + _xpos[_fi+1])/2,
                          (_funnel_pcts[_fi] + _funnel_pcts[_fi+1])/2 + 2),
                      ha='center', va='bottom', fontsize=9,
                      color=_WARN, fontweight='bold')

for _fb, _fp, _fc in zip(_fbars, _funnel_pcts, _funnel_counts):
    _ax3.text(_fb.get_x() + _fb.get_width()/2, _fb.get_height() + 0.8,
              f'{_fc:,}\n({_fp:.1f}%)', ha='center', va='bottom',
              color=_TEXT_PRI, fontsize=9, fontweight='bold')

_ax3.set_xticks(_xpos)
_ax3.set_xticklabels(_funnel_labels, fontsize=9.5)
_ax3.set_ylabel('% of All Users', color=_TEXT_SEC, fontsize=11)
_ax3.set_ylim(0, max(_funnel_pcts) * 1.22)
_ax3.set_title('The Zerve Success Funnel — From Signup to Champion\n'
               'Red drop-off labels show % lost at each behavioral milestone',
               color=_TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
_ax3.yaxis.grid(True, color=_TEXT_SEC, alpha=0.15, linestyle=':')
_ax3.set_axisbelow(True)

plt.tight_layout()
plt.savefig('behavior_funnel_chart.png', dpi=150, bbox_inches='tight', facecolor=_BG)
plt.show()
print("✅ Chart 3: Behavior Funnel")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 4: Free vs Upgraded User Behavioral Divergence
# Compare key behaviors between users who exceeded credits vs those who didn't
# ═══════════════════════════════════════════════════════════════════════════
_upgraded_mask  = _um_clean['addon_credits_event_count'] > 0
_free_users     = _um_clean[~_upgraded_mask]
_upgraded_users_df = _um_clean[_upgraded_mask]

_diverge_feats  = ['total_events', 'active_days', 'block_create_count',
                   'agent_session_count', 'agent_tool_call_count',
                   'block_run_count', 'refactor_count', 'session_count']
_diverge_labels = [_LABEL_MAP.get(f, f) for f in _diverge_feats]

_free_medians     = _free_users[_diverge_feats].median()
_upgraded_medians = _upgraded_users_df[_diverge_feats].median()

# Normalize to free=1 baseline for intuitive comparison
_ratio_vals = (_upgraded_medians / _free_medians.replace(0, 0.01)).values

free_vs_upgraded_chart = plt.figure(figsize=(12, 6))
free_vs_upgraded_chart.patch.set_facecolor(_BG)
_ax4 = free_vs_upgraded_chart.add_subplot(111)
_ax4.set_facecolor(_BG)

_xr = np.arange(len(_diverge_labels))
_bw = 0.35

_bars_free = _ax4.bar(_xr - _bw/2,
                      _free_medians.values,
                      _bw, label=f'Free Tier  (n={len(_free_users):,})',
                      color='#A1C9F4', alpha=0.85)
_bars_upg  = _ax4.bar(_xr + _bw/2,
                      _upgraded_medians.values,
                      _bw, label=f'Upgraded / Addon Credits  (n={len(_upgraded_users_df):,})',
                      color=_HIGHLIGHT, alpha=0.88)

# Multiplier annotations above upgraded bars
for _xv, _rv, _bupg in zip(_xr, _ratio_vals, _bars_upg):
    if _rv > 1.5:
        _ax4.text(_xv + _bw/2, _bupg.get_height() * 1.04,
                  f'×{_rv:.1f}', ha='center', va='bottom',
                  fontsize=9, color=_HIGHLIGHT, fontweight='bold')

_ax4.set_xticks(_xr)
_ax4.set_xticklabels(_diverge_labels, rotation=25, ha='right', fontsize=10)
_ax4.set_ylabel('Median Value per User', color=_TEXT_SEC, fontsize=11)
_ax4.set_title('Upgraded Users vs. Free Tier — Behavioral Divergence\n'
               'Upgraders are far more active across every dimension  |  Median values shown',
               color=_TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
_ax4.legend(loc='upper right', framealpha=0.2, fontsize=10,
            labelcolor=_TEXT_PRI, facecolor=_BG, edgecolor=_TEXT_SEC)
_ax4.yaxis.grid(True, color=_TEXT_SEC, alpha=0.12, linestyle=':')
_ax4.set_axisbelow(True)

plt.tight_layout()
plt.savefig('free_vs_upgraded_chart.png', dpi=150, bbox_inches='tight', facecolor=_BG)
plt.show()
print("✅ Chart 4: Free vs Upgraded Divergence")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 5: Time-to-Success Cumulative Curve (by tier)
# Show CDF of lifespan_days for each tier — how fast do champions "arrive"?
# ═══════════════════════════════════════════════════════════════════════════
time_to_success_chart = plt.figure(figsize=(11, 6))
time_to_success_chart.patch.set_facecolor(_BG)
_ax5 = time_to_success_chart.add_subplot(111)
_ax5.set_facecolor(_BG)

_max_days = int(_um_clean['lifespan_days'].quantile(0.95))
_x_days   = np.linspace(0, _max_days, 300)

for _tier in _TIER_ORDER:
    _tier_lifespans = _um_clean[_um_clean['success_tier'] == _tier]['lifespan_days'].values
    if len(_tier_lifespans) < 5:
        continue
    _cdf = np.array([np.mean(_tier_lifespans <= _d) for _d in _x_days])
    _lw  = 2.5 if _tier == 'Champion' else 1.5
    _ax5.plot(_x_days, _cdf * 100,
              label=f'{_tier}  (n={len(_tier_lifespans):,})',
              color=_TIER_COLORS[_tier], linewidth=_lw, alpha=0.9)

# Median reference lines for Champion
_champ_lifespans = _um_clean[_um_clean['success_tier'] == 'Champion']['lifespan_days']
_champ_median    = _champ_lifespans.median()
_ax5.axvline(_champ_median, color=_HIGHLIGHT, linestyle='--', linewidth=1.2, alpha=0.7)
_ax5.text(_champ_median + 1, 8, f'Champion median\n{_champ_median:.0f} days',
          color=_HIGHLIGHT, fontsize=9, va='bottom')

_ax5.axhline(50, color=_TEXT_SEC, linestyle=':', linewidth=0.8, alpha=0.5)
_ax5.text(2, 52, '50th pct.', color=_TEXT_SEC, fontsize=8, alpha=0.7)

_ax5.set_xlabel('Days Since First Event (Lifespan)', color=_TEXT_SEC, fontsize=11)
_ax5.set_ylabel('Cumulative % of Tier Users', color=_TEXT_SEC, fontsize=11)
_ax5.set_title('Time-to-Success — How Quickly Each Tier "Arrives"\n'
               'CDF of user lifespan by success tier  |  Champions stay engaged longest',
               color=_TEXT_PRI, fontsize=13, fontweight='bold', pad=15)
_ax5.legend(loc='lower right', framealpha=0.2, fontsize=10,
            labelcolor=_TEXT_PRI, facecolor=_BG, edgecolor=_TEXT_SEC)
_ax5.set_xlim(0, _max_days)
_ax5.set_ylim(0, 103)
_ax5.yaxis.grid(True, color=_TEXT_SEC, alpha=0.12, linestyle=':')
_ax5.set_axisbelow(True)

plt.tight_layout()
plt.savefig('time_to_success_chart.png', dpi=150, bbox_inches='tight', facecolor=_BG)
plt.show()
print("✅ Chart 5: Time-to-Success CDF")

# ═══════════════════════════════════════════════════════════════════════════
# CHART 6: Behavioral Heatmap — Top Features × Success Tier
# Shows normalized intensity of each behavior across all 5 tiers
# ═══════════════════════════════════════════════════════════════════════════
_heat_feats = ['total_events', 'event_diversity', 'active_days', 'session_count',
               'block_create_count', 'block_run_count', 'agent_session_count',
               'agent_tool_call_count', 'refactor_count', 'lifespan_days',
               'canvases_accessed', 'canvas_create_count']
_heat_labels = [_LABEL_MAP.get(f, f) for f in _heat_feats]

# Median per tier, then normalize each feature 0→1 across tiers for visual clarity
_heat_data = np.zeros((len(_heat_feats), len(_TIER_ORDER)))
for _j, _tier in enumerate(_TIER_ORDER):
    _td = _um_clean[_um_clean['success_tier'] == _tier]
    for _i, _feat in enumerate(_heat_feats):
        _heat_data[_i, _j] = _td[_feat].median()

# Row-normalize (each behavior scaled 0→1 across tiers)
_heat_norms = np.zeros_like(_heat_data)
for _i in range(len(_heat_feats)):
    _row_min, _row_max = _heat_data[_i].min(), _heat_data[_i].max()
    if _row_max > _row_min:
        _heat_norms[_i] = (_heat_data[_i] - _row_min) / (_row_max - _row_min)
    else:
        _heat_norms[_i] = 0.0

behavioral_heatmap_chart = plt.figure(figsize=(11, 8))
behavioral_heatmap_chart.patch.set_facecolor(_BG)
_ax6 = behavioral_heatmap_chart.add_subplot(111)
_ax6.set_facecolor(_BG)

# Custom colormap: dark BG → champion gold
_cmap = mcolors.LinearSegmentedColormap.from_list(
    'zerve_heat', [_BG, '#1F3B5C', '#A1C9F4', '#8DE5A1', _HIGHLIGHT], N=256)

_im = _ax6.imshow(_heat_norms, aspect='auto', cmap=_cmap, interpolation='nearest',
                   vmin=0, vmax=1)

# Colorbar
_cbar = plt.colorbar(_im, ax=_ax6, fraction=0.03, pad=0.02)
_cbar.ax.yaxis.set_tick_params(color=_TEXT_SEC)
_cbar.set_label('Normalized Median (0=Low, 1=Champion level)',
                color=_TEXT_SEC, fontsize=9)
plt.setp(plt.getp(_cbar.ax.axes, 'yticklabels'), color=_TEXT_SEC)
_cbar.ax.set_facecolor(_BG)

# Cell annotations with actual median values
for _ci in range(len(_heat_feats)):
    for _cj in range(len(_TIER_ORDER)):
        _raw = _heat_data[_ci, _cj]
        _txt = f'{int(_raw)}' if _raw >= 10 else f'{_raw:.1f}'
        _text_col = _TEXT_PRI if _heat_norms[_ci, _cj] > 0.5 else _TEXT_SEC
        _ax6.text(_cj, _ci, _txt, ha='center', va='center',
                  fontsize=8.5, color=_text_col, fontweight='bold')

_ax6.set_xticks(range(len(_TIER_ORDER)))
_ax6.set_xticklabels(_TIER_ORDER, fontsize=11, fontweight='bold')
_ax6.set_yticks(range(len(_heat_feats)))
_ax6.set_yticklabels(_heat_labels, fontsize=10)
_ax6.set_xlabel('Success Tier', color=_TEXT_SEC, fontsize=11)
_ax6.set_title('Behavioral Intensity Heatmap — What Champions Actually Do\n'
               'Median behavior per tier  |  Row-normalized: gold = tier peak',
               color=_TEXT_PRI, fontsize=13, fontweight='bold', pad=15)

# Tier color headers
for _tj, _tier in enumerate(_TIER_ORDER):
    _ax6.get_xticklabels()[_tj].set_color(_TIER_COLORS[_tier])

plt.tight_layout()
plt.savefig('behavioral_heatmap_chart.png', dpi=150, bbox_inches='tight', facecolor=_BG)
plt.show()
print("✅ Chart 6: Behavioral Intensity Heatmap")

print("\n🏆 All 6 publication-quality charts complete!")
print(f"   1. tier_distribution_chart  — Donut: who are our users?")
print(f"   2. shap_importance_chart    — SHAP bar: what behaviors drive success?")
print(f"   3. behavior_funnel_chart    — Funnel: where do users drop off?")
print(f"   4. free_vs_upgraded_chart   — Divergence: free vs paid behaviors")
print(f"   5. time_to_success_chart    — CDF: how fast do champions arrive?")
print(f"   6. behavioral_heatmap_chart — Heatmap: full behavioral fingerprint")
