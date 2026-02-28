
import pandas as pd
import numpy as np

# ─── TEMPORAL & SESSION ANALYSIS ────────────────────────────────────────────
print("=" * 70)
print("  TEMPORAL PATTERNS & SESSION AGGREGATIONS")
print("=" * 70)

# Re-parse timestamps
_df = df.copy()

# ── 1. DAILY ACTIVITY PATTERNS ──────────────────────────────────────────────
print("\n📅 DAILY ACTIVITY (events per day)")
daily_events = _df.groupby(_df['ts'].dt.date).size()
print(f"\n   Date range     : {daily_events.index.min()} → {daily_events.index.max()}")
print(f"   Total days     : {len(daily_events)}")
print(f"   Mean/day       : {daily_events.mean():.0f} events")
print(f"   Median/day     : {daily_events.median():.0f} events")
print(f"   Peak day       : {daily_events.idxmax()} → {daily_events.max():,} events")
print(f"   Lowest day     : {daily_events.idxmin()} → {daily_events.min():,} events")
print(f"   Std deviation  : {daily_events.std():.0f}")

# Daily user activity
daily_users = _df.groupby(_df['ts'].dt.date)['user_id'].nunique()
print(f"\n   Daily active users:")
print(f"     Mean   : {daily_users.mean():.0f} users/day")
print(f"     Median : {daily_users.median():.0f} users/day")
print(f"     Max    : {daily_users.max()} (on {daily_users.idxmax()})")

print("\n\n   TOP 15 MOST ACTIVE DAYS:")
print(f"   {'Date':<15} {'Events':>10}  {'Users':>8}")
print("   " + "-" * 38)
for d in daily_events.nlargest(15).index:
    print(f"   {str(d):<15} {daily_events[d]:>10,}  {daily_users[d]:>8,}")

# ── 2. WEEKLY PATTERNS ────────────────────────────────────────────────────
print("\n\n📆 WEEKLY PATTERNS (events by day of week)")
_df['dow'] = _df['ts'].dt.day_name()
_df['dow_num'] = _df['ts'].dt.dayofweek
dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
weekly_events = _df.groupby('dow').size().reindex(dow_order)
weekly_users = _df.groupby('dow')['user_id'].nunique().reindex(dow_order)

print(f"\n   {'Day':<12} {'Events':>10}  {'% Total':>8}  {'Unique Users':>14}")
print("   " + "-" * 50)
for day in dow_order:
    if day in weekly_events.index:
        n = weekly_events[day]
        pct = n / len(_df) * 100
        u = weekly_users[day]
        print(f"   {day:<12} {n:>10,}  ({pct:>5.1f}%)  {u:>14,}")

# ── 3. HOURLY PATTERNS ────────────────────────────────────────────────────
print("\n\n⏰ HOURLY PATTERNS (UTC)")
hourly_events = _df.groupby(_df['ts'].dt.hour).size()
print(f"\n   {'Hour':>5}  {'Events':>10}  {'% Total':>8}")
print("   " + "-" * 30)
for h in range(24):
    if h in hourly_events.index:
        n = hourly_events[h]
        pct = n / len(_df) * 100
        bar = "█" * int(pct * 2)
        print(f"   {h:>5}h  {n:>10,}  ({pct:>5.1f}%)  {bar}")

peak_hour = hourly_events.idxmax()
print(f"\n   Peak hour: {peak_hour}:00 UTC ({hourly_events[peak_hour]:,} events, {hourly_events[peak_hour]/len(_df)*100:.1f}%)")

# ── 4. SESSION-LEVEL AGGREGATIONS ─────────────────────────────────────────
print("\n\n🔄 SESSION-LEVEL AGGREGATIONS")

# Use prop_$session_id for web sessions, prop_session_id for backend sessions
_df['session_key'] = _df['prop_$session_id'].fillna(_df['prop_session_id'])
sessions_valid = _df[_df['session_key'].notna() & (_df['session_key'] != 'None')]

print(f"\n   Total events with session_id     : {len(sessions_valid):,} ({len(sessions_valid)/len(_df)*100:.1f}%)")
print(f"   Total unique session IDs          : {sessions_valid['session_key'].nunique():,}")
print(f"   Total unique users with sessions  : {sessions_valid['user_id'].nunique():,}")

# Events per session
session_size = sessions_valid.groupby('session_key').size()
session_users = sessions_valid.groupby('session_key')['user_id'].nunique()
sessions_per_user = sessions_valid.groupby('user_id')['session_key'].nunique()

print(f"\n   EVENTS PER SESSION:")
for stat, val in session_size.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]).items():
    print(f"     {stat:<8}: {val:.1f}")

print(f"\n   SESSIONS PER USER:")
for stat, val in sessions_per_user.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]).items():
    print(f"     {stat:<8}: {val:.1f}")

# Session duration via $sdk_debug_current_session_duration
sess_dur = sessions_valid[sessions_valid['prop_$sdk_debug_current_session_duration'].notna()]['prop_$sdk_debug_current_session_duration']
if len(sess_dur) > 0:
    print(f"\n   SESSION DURATION (prop_$sdk_debug_current_session_duration):")
    print(f"     Non-null records : {len(sess_dur):,}")
    print(f"     Mean   : {sess_dur.mean():.1f}s ({sess_dur.mean()/60:.1f} min)")
    print(f"     Median : {sess_dur.median():.1f}s ({sess_dur.median()/60:.1f} min)")
    print(f"     P90    : {sess_dur.quantile(0.9):.1f}s ({sess_dur.quantile(0.9)/60:.1f} min)")
    print(f"     Max    : {sess_dur.max():.1f}s ({sess_dur.max()/3600:.1f} hr)")

# ── 5. EVENT SEQUENCES: MOST COMMON 2-GRAMS PER USER ──────────────────────
print("\n\n🔗 EVENT SEQUENCE ANALYSIS (top bigrams — consecutive event pairs)")
_df_sorted = _df.sort_values(['user_id', 'ts'])
_df_sorted['next_event'] = _df_sorted.groupby('user_id')['event'].shift(-1)
bigrams = _df_sorted.dropna(subset=['next_event'])
bigram_counts = bigrams.groupby(['event', 'next_event']).size().sort_values(ascending=False)

print(f"\n   TOP 25 EVENT TRANSITIONS:")
print(f"   {'From Event':<50}  →  {'To Event':<50}  {'Count':>8}")
print("   " + "-" * 115)
for (e1, e2), cnt in bigram_counts.head(25).items():
    pct = cnt / len(bigrams) * 100
    print(f"   {str(e1):<50}  →  {str(e2):<50}  {cnt:>8,}  ({pct:.2f}%)")

# ── 6. DATA COMPLETENESS DEEP DIVE ────────────────────────────────────────
print("\n\n📋 DATA COMPLETENESS PER COLUMN (DEEP DIVE)")
completeness = pd.DataFrame({
    'column': _df.columns,
    'non_null': _df.notnull().sum().values,
    'null_count': _df.isnull().sum().values,
    'null_pct': (_df.isnull().mean() * 100).round(2).values
}).sort_values('null_pct')

# Group by completeness tier
complete_cols = completeness[completeness['null_pct'] == 0]
partial_cols = completeness[(completeness['null_pct'] > 0) & (completeness['null_pct'] <= 50)]
sparse_cols = completeness[(completeness['null_pct'] > 50) & (completeness['null_pct'] < 100)]
empty_cols = completeness[completeness['null_pct'] == 100]

print(f"\n   Completeness tiers:")
print(f"     ✅ Complete (0% missing)         : {len(complete_cols):>3} columns")
print(f"     🟡 Partial  (0-50% missing)      : {len(partial_cols):>3} columns")
print(f"     🟠 Sparse   (50-100% missing)    : {len(sparse_cols):>3} columns")
print(f"     ❌ Empty    (100% missing)        : {len(empty_cols):>3} columns")

print(f"\n   ✅ COMPLETE COLUMNS (always populated):")
for _, row in complete_cols.iterrows():
    print(f"     {row['column']}")

print(f"\n   🟡 PARTIAL COLUMNS (0-50% missing) — potential useful signals:")
for _, row in partial_cols.iterrows():
    print(f"     {row['column']:<60}  {row['null_pct']:>6.1f}% missing  ({row['non_null']:,} non-null)")

print(f"\n   🟠 SPARSE COLUMNS (>50% missing) — event-specific fields:")
for _, row in sparse_cols.iterrows():
    print(f"     {row['column']:<60}  {row['null_pct']:>6.1f}% missing")

# ── 7. SIGNALS AVAILABLE FOR SUCCESS PREDICTION ───────────────────────────
print("\n\n🎯 SIGNALS AVAILABLE FOR PREDICTING SUCCESS")
print("   (columns & events with strongest predictive potential)\n")

print("   BEHAVIORAL SIGNALS:")
print("     • event counts per user (total volume of engagement)")
print("     • agent tool call events (ai usage depth)")
print("     • block_create, run_block, block_delete (product usage depth)")
print("     • canvas_create, canvas_open (workspace engagement)")
print("     • sign_up → agent_start_from_prompt (immediate AI adoption)")
print("     • credits_used, addon_credits_used (monetization proxy)")
print("     • lifespan_days (retention period)")
print("     • sessions per user, events per session")

print("\n   UPGRADE / MONETIZATION SIGNALS:")
print("     • addon_credits_used (paid add-on usage)")
print("     • credits_exceeded, credits_below_* (credit exhaustion velocity)")
print("     • prop_credit_amount (plan tier proxy)")
print("     • promo_code_redeemed (acquisition channel)")
print("     • upgrade/billing event prefix match")

print("\n   IDENTITY / SEGMENT SIGNALS:")
print("     • prop_$geoip_country_code (geography)")
print("     • prop_$device_type (device)")
print("     • prop_$browser (browser)")
print("     • prop_$os (OS)")
print("     • prop_surface (surface: web vs api vs sdk)")
print("     • prop_$python_version, prop_$python_runtime (developer signals)")

print("\n   TEMPORAL SIGNALS:")
print("     • days_to_first_agent_call (time to first AI usage)")
print("     • days_to_first_block_run (time to first execution)")
print("     • days_to_first_canvas_create (time to first canvas)")
print("     • daily/weekly activity cadence")

print("\n" + "=" * 70)
print("  ✅ TEMPORAL & SESSION ANALYSIS COMPLETE")
print("=" * 70)

# Store key aggregations for downstream
temporal_daily_df = pd.DataFrame({'date': daily_events.index, 'events': daily_events.values, 'dau': daily_users.values})
bigram_df = bigram_counts.reset_index()
bigram_df.columns = ['from_event', 'to_event', 'count']
session_stats_df = session_size.describe(percentiles=[0.25, 0.5, 0.75, 0.9]).reset_index()
session_stats_df.columns = ['stat', 'value']

print(f"\n✅ Stored: temporal_daily_df ({len(temporal_daily_df)} days)")
print(f"✅ Stored: bigram_df ({len(bigram_df)} event transitions)")
print(f"✅ Stored: session_stats_df")
