
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

print("=" * 70)
print("  USER-LEVEL FEATURE ENGINEERING & COMPOSITE SUCCESS SCORE")
print("=" * 70)

# ── SETUP: use the enriched df from upstream ─────────────────────────────
_base = df.copy()  # df has ts, user_id already parsed

# ═══════════════════════════════════════════════════════════════════════════
# PART 1: FEATURE ENGINEERING (18 behavioral features per user)
# ═══════════════════════════════════════════════════════════════════════════
print("\n🔧 Engineering 18 behavioral features per user...\n")

uid = 'user_id'

# ── A. DEPTH OF ENGAGEMENT ───────────────────────────────────────────────
# A1: total event count per user
feat_total_events = _base.groupby(uid).size().rename('total_events')

# A2: unique event types per user (event diversity)
feat_event_diversity = _base.groupby(uid)['event'].nunique().rename('event_diversity')

# A3: agent tool call count (AI depth)
_agent_mask = _base['event'].str.startswith('agent_tool_call_', na=False)
feat_agent_tool_calls = _base[_agent_mask].groupby(uid).size().rename('agent_tool_call_count')

# A4: block run count (execution depth)
_run_mask = _base['event'].isin(['run_block', 'run_all_blocks', 'agent_tool_call_run_block_tool'])
feat_block_runs = _base[_run_mask].groupby(uid).size().rename('block_run_count')

# A5: canvas creation count
_canvas_mask = _base['event'].isin(['canvas_create'])
feat_canvas_creates = _base[_canvas_mask].groupby(uid).size().rename('canvas_create_count')

# ── B. REPRODUCIBILITY SIGNALS ─────────────────────────────────────────
# B1: agent session count (repeated AI workflow initiations)
_agent_new = _base['event'].isin(['agent_new_chat', 'agent_start_from_prompt', 'agent_suprise_me', 'agent_worker_created'])
feat_agent_sessions = _base[_agent_new].groupby(uid).size().rename('agent_session_count')

# B2: repeated block creation (workflow iteration)
_block_create = _base['event'].isin(['block_create', 'agent_tool_call_create_block_tool'])
feat_block_creates = _base[_block_create].groupby(uid).size().rename('block_create_count')

# B3: refactor events (iterative improvement signal)
_refactor = _base['event'].isin(['agent_tool_call_refactor_block_tool', 'block_update'])
feat_refactors = _base[_refactor].groupby(uid).size().rename('refactor_count')

# ── C. WORKFLOW COMPLEXITY ─────────────────────────────────────────────
# C1: deployment event count (scripts/deploy actions)
_deploy_mask = _base['event'].str.contains('script|deploy', case=False, na=False)
feat_deploy_events = _base[_deploy_mask].groupby(uid).size().rename('deploy_event_count')

# C2: unique canvases opened
_canvas_open = _base[_base['event'].isin(['canvas_open', 'canvas_create'])]
feat_canvases = _canvas_open.groupby(uid)['prop_session_id'].nunique().rename('canvases_accessed')

# C3: fleet/spread usage (advanced parallel execution)
_fleet_mask = _base['event'].str.contains('fleet|spread|aggregat', case=False, na=False)
feat_fleet_usage = _base[_fleet_mask].groupby(uid).size().rename('fleet_usage_count')

# C4: connection events (integrations setup)
_conn_mask = _base['event'].str.contains('connection', case=False, na=False)
feat_connections = _base[_conn_mask].groupby(uid).size().rename('connection_event_count')

# ── D. RETENTION ───────────────────────────────────────────────────────
# D1: lifespan in days (from lifecycle_summary_df computed upstream)
feat_lifespan = lifecycle_summary_df.set_index('user_id')['lifespan_days'].rename('lifespan_days')

# D2: active days count (unique calendar days with any event)
feat_active_days = _base.groupby(uid)['ts'].apply(lambda x: x.dt.date.nunique()).rename('active_days')

# D3: sessions count
_sesh_key = _base['prop_$session_id'].fillna(_base['prop_session_id'])
_base_with_sesh = _base.copy()
_base_with_sesh['_session_key'] = _sesh_key
feat_session_count = _base_with_sesh[_base_with_sesh['_session_key'].notna()].groupby(uid)['_session_key'].nunique().rename('session_count')

# ── E. UPGRADE / MONETIZATION SIGNALS ────────────────────────────────
# E1: addon_credits_used count (paid tier proxy)
feat_addon_credits = (_base['event'] == 'addon_credits_used').groupby(_base[uid]).sum().rename('addon_credits_event_count')

# E2: credits_exceeded events (high usage, potential upgrade signal)
feat_credits_exceeded = (_base['event'] == 'credits_exceeded').groupby(_base[uid]).sum().rename('credits_exceeded_count')

# E3: total credits consumed (from prop_credits_used)
_credits_rows = _base[_base['prop_credits_used'].notna()]
feat_total_credits_used = _credits_rows.groupby(uid)['prop_credits_used'].sum().rename('total_credits_consumed')

# ═══════════════════════════════════════════════════════════════════════════
# PART 2: ASSEMBLE USER-LEVEL FEATURE MATRIX
# ═══════════════════════════════════════════════════════════════════════════
print("📦 Assembling user-level feature matrix...")

all_users = _base[uid].dropna().unique()
feat_user_matrix = pd.DataFrame(index=all_users)
feat_user_matrix.index.name = 'user_id'

for _feat in [
    feat_total_events, feat_event_diversity, feat_agent_tool_calls, feat_block_runs,
    feat_canvas_creates, feat_agent_sessions, feat_block_creates, feat_refactors,
    feat_deploy_events, feat_canvases, feat_fleet_usage, feat_connections,
    feat_lifespan, feat_active_days, feat_session_count,
    feat_addon_credits, feat_credits_exceeded, feat_total_credits_used
]:
    feat_user_matrix = feat_user_matrix.join(_feat, how='left')

feat_user_matrix = feat_user_matrix.fillna(0)

print(f"\n   ✅ Feature matrix shape: {feat_user_matrix.shape}")
print(f"   Features: {list(feat_user_matrix.columns)}")

# ═══════════════════════════════════════════════════════════════════════════
# PART 3: COMPOSITE SUCCESS SCORE (5 dimensions)
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n🎯 Computing composite success score (5 dimensions)...")

_scaler = MinMaxScaler()

def _scale(series):
    """Min-max scale a series, handling zero-variance."""
    vals = series.values.reshape(-1, 1)
    if vals.max() == vals.min():
        return pd.Series(0.0, index=series.index)
    return pd.Series(_scaler.fit_transform(vals).flatten(), index=series.index)

# DIM 1: Depth of Engagement (25%)
# Combines event diversity + total events + agent tool calls + block runs
_d1_raw = (
    _scale(np.log1p(feat_user_matrix['total_events'])) * 0.25 +
    _scale(np.log1p(feat_user_matrix['event_diversity'])) * 0.35 +
    _scale(np.log1p(feat_user_matrix['agent_tool_call_count'])) * 0.20 +
    _scale(np.log1p(feat_user_matrix['block_run_count'])) * 0.20
)
feat_user_matrix['dim_engagement'] = _d1_raw

# DIM 2: Reproducibility (20%)
# Agent sessions + block creates + refactors
_d2_raw = (
    _scale(np.log1p(feat_user_matrix['agent_session_count'])) * 0.40 +
    _scale(np.log1p(feat_user_matrix['block_create_count'])) * 0.35 +
    _scale(np.log1p(feat_user_matrix['refactor_count'])) * 0.25
)
feat_user_matrix['dim_reproducibility'] = _d2_raw

# DIM 3: Workflow Complexity (20%)
# Deploy events + fleet usage + connections + canvases
_d3_raw = (
    _scale(np.log1p(feat_user_matrix['deploy_event_count'])) * 0.35 +
    _scale(np.log1p(feat_user_matrix['fleet_usage_count'])) * 0.25 +
    _scale(np.log1p(feat_user_matrix['connection_event_count'])) * 0.20 +
    _scale(np.log1p(feat_user_matrix['canvases_accessed'])) * 0.20
)
feat_user_matrix['dim_complexity'] = _d3_raw

# DIM 4: Retention (20%)
# Lifespan days + active days + session count
_d4_raw = (
    _scale(np.log1p(feat_user_matrix['lifespan_days'])) * 0.40 +
    _scale(np.log1p(feat_user_matrix['active_days'])) * 0.40 +
    _scale(np.log1p(feat_user_matrix['session_count'])) * 0.20
)
feat_user_matrix['dim_retention'] = _d4_raw

# DIM 5: Upgrade Conversion (15%)
# addon_credits_used + credits_exceeded + total_credits_consumed
_d5_raw = (
    _scale(np.log1p(feat_user_matrix['addon_credits_event_count'])) * 0.40 +
    _scale(np.log1p(feat_user_matrix['credits_exceeded_count'])) * 0.30 +
    _scale(np.log1p(feat_user_matrix['total_credits_consumed'])) * 0.30
)
feat_user_matrix['dim_upgrade'] = _d5_raw

# COMPOSITE SCORE (weighted sum)
feat_user_matrix['success_score'] = (
    feat_user_matrix['dim_engagement']     * 0.25 +
    feat_user_matrix['dim_reproducibility'] * 0.20 +
    feat_user_matrix['dim_complexity']     * 0.20 +
    feat_user_matrix['dim_retention']      * 0.20 +
    feat_user_matrix['dim_upgrade']        * 0.15
)

# Normalize final score to [0, 1]
feat_user_matrix['success_score'] = _scale(feat_user_matrix['success_score'])

# ── Label tiers ───────────────────────────────────────────────────────────
feat_user_matrix['success_tier'] = pd.cut(
    feat_user_matrix['success_score'],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01],
    labels=['Low', 'Developing', 'Intermediate', 'Advanced', 'Champion'],
    include_lowest=True
)

# ═══════════════════════════════════════════════════════════════════════════
# PART 4: DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n📐 FEATURE MATRIX SUMMARY")
print(f"   Shape      : {feat_user_matrix.shape}")
print(f"   Users      : {len(feat_user_matrix):,}")
print(f"   Features   : {len([c for c in feat_user_matrix.columns if not c.startswith('dim_') and c not in ['success_score', 'success_tier']]):,} behavioral features + 5 dimension scores + success_score + tier")

print("\n\n📊 SUCCESS SCORE DISTRIBUTION:")
_ss = feat_user_matrix['success_score']
for _pct in [0, 10, 25, 50, 75, 90, 95, 99, 100]:
    print(f"   P{str(_pct):<4}: {np.percentile(_ss, _pct):.4f}")

print(f"\n   Mean   : {_ss.mean():.4f}")
print(f"   Median : {_ss.median():.4f}")
print(f"   Std    : {_ss.std():.4f}")

print("\n\n🏆 SUCCESS TIER DISTRIBUTION:")
_tier_counts = feat_user_matrix['success_tier'].value_counts().sort_index()
for _tier, _cnt in _tier_counts.items():
    _pct = _cnt / len(feat_user_matrix) * 100
    print(f"   {str(_tier):<15}: {_cnt:>5,}  ({_pct:>5.1f}%)")

print("\n\n🔗 TOP CORRELATED FEATURES WITH SUCCESS SCORE:")
_feature_cols = [c for c in feat_user_matrix.columns if c not in ['success_score', 'success_tier'] and not c.startswith('dim_')]
_corr = feat_user_matrix[_feature_cols + ['success_score']].corr()['success_score'].drop('success_score')
_corr_sorted = _corr.abs().sort_values(ascending=False)
print(f"\n   {'Feature':<40} {'Pearson r':>10}  {'|r|':>8}")
print("   " + "-" * 60)
for _f in _corr_sorted.index[:15]:
    print(f"   {_f:<40} {_corr[_f]:>+10.4f}  {abs(_corr[_f]):>8.4f}")

print("\n\n📋 DIMENSION CONTRIBUTION SUMMARY:")
print(f"   {'Dimension':<25} {'Weight':>8}  {'Rationale'}")
print("   " + "-" * 70)
print(f"   {'Engagement':<25} {'25%':>8}  Event diversity + run counts + AI tool depth")
print(f"   {'Reproducibility':<25} {'20%':>8}  Repeated agent sessions + block creates + refactors")
print(f"   {'Complexity':<25} {'20%':>8}  Deploy events + fleet usage + connections")
print(f"   {'Retention':<25} {'20%':>8}  Lifespan + active days + session count")
print(f"   {'Upgrade/Monetization':<25} {'15%':>8}  Addon credits + exceeded events + total consumed")

print("\n\n🔍 TOP 20 USERS BY SUCCESS SCORE:")
_top20 = feat_user_matrix.nlargest(20, 'success_score')[['success_score', 'success_tier', 'total_events',
    'event_diversity', 'agent_tool_call_count', 'block_run_count', 'lifespan_days', 'active_days',
    'addon_credits_event_count']]
print(_top20.to_string())

print("\n\n✅ SUCCESS SCORE DEFENSIBILITY:")
print("   • Engagement (25%): Captures WHAT users do & how broadly they use the platform")
print("   • Reproducibility (20%): Signals HABIT — repeated workflows = sticky users")
print("   • Complexity (20%): Rewards POWER USERS who deploy, fleet-run, connect data sources")
print("   • Retention (20%): How long & consistently they stick around = lifetime value proxy")
print("   • Upgrade/Monetization (15%): Most direct proxy for revenue generation")
print("   → Balanced across behavioral depth, habit formation, technical sophistication,")
print("     longitudinal engagement, and commercial intent.")

print("\n" + "=" * 70)
print("  ✅ FEATURE ENGINEERING COMPLETE")
print("=" * 70)
