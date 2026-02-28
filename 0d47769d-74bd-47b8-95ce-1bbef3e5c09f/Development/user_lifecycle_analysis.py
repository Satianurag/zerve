
import pandas as pd
import numpy as np

# ─── USER LIFECYCLE ANALYSIS ────────────────────────────────────────────────
print("=" * 70)
print("  USER LIFECYCLE ANALYSIS")
print("=" * 70)

# Parse timestamps
df = hackathon_df.copy()
df['ts'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)

# Resolve user IDs - use person_id as canonical user identifier
df['user_id'] = df['person_id'].fillna(df['distinct_id'])

print(f"\n👤 USER OVERVIEW")
print(f"   Total records       : {len(df):,}")
print(f"   Unique person_ids   : {df['person_id'].nunique():,}")
print(f"   Unique distinct_ids : {df['distinct_id'].nunique():,}")
print(f"   Timestamp range     : {df['ts'].min()} → {df['ts'].max()}")
print(f"   Span (days)         : {(df['ts'].max() - df['ts'].min()).days}")

# ── First & Last event per user ─────────────────────────────────────────────
print("\n\n📍 USER LIFECYCLE: FIRST & LAST EVENT")

user_first = df.sort_values('ts').groupby('user_id').first()[['ts', 'event']].rename(
    columns={'ts': 'first_ts', 'event': 'first_event'})
user_last = df.sort_values('ts').groupby('user_id').last()[['ts', 'event']].rename(
    columns={'ts': 'last_ts', 'event': 'last_event'})

lifecycle_df = user_first.join(user_last)
lifecycle_df['lifespan_days'] = (lifecycle_df['last_ts'] - lifecycle_df['first_ts']).dt.total_seconds() / 86400
lifecycle_df['event_count'] = df.groupby('user_id').size()

print(f"\n   Total unique users (person_id): {len(lifecycle_df):,}")

# First events distribution
print("\n   TOP 20 FIRST EVENTS (what users do first):")
first_event_dist = lifecycle_df['first_event'].value_counts().head(20)
for evt, cnt in first_event_dist.items():
    pct = cnt / len(lifecycle_df) * 100
    print(f"     {str(evt):<55} {cnt:>6,}  ({pct:>5.1f}%)")

# Last events distribution
print("\n   TOP 20 LAST EVENTS (most recent user action):")
last_event_dist = lifecycle_df['last_event'].value_counts().head(20)
for evt, cnt in last_event_dist.items():
    pct = cnt / len(lifecycle_df) * 100
    print(f"     {str(evt):<55} {cnt:>6,}  ({pct:>5.1f}%)")

# Lifespan stats
print("\n   LIFESPAN DISTRIBUTION (days between first & last event):")
lifespan_stats = lifecycle_df['lifespan_days'].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
print(f"     Count  : {lifespan_stats['count']:.0f}")
print(f"     Mean   : {lifespan_stats['mean']:.1f} days")
print(f"     Median : {lifespan_stats['50%']:.1f} days")
print(f"     10th % : {lifespan_stats['10%']:.1f} days")
print(f"     90th % : {lifespan_stats['90%']:.1f} days")
print(f"     95th % : {lifespan_stats['95%']:.1f} days")
print(f"     Max    : {lifespan_stats['max']:.1f} days")

# Users with only 1 event (single-touch)
single_touch = (lifecycle_df['event_count'] == 1).sum()
print(f"\n   Single-event users (never returned): {single_touch:,} ({single_touch/len(lifecycle_df)*100:.1f}%)")

# Event count distribution per user
print("\n   EVENT COUNT PER USER DISTRIBUTION:")
evt_cnt_desc = lifecycle_df['event_count'].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99])
for k, v in evt_cnt_desc.items():
    print(f"     {k:<8}: {v:.1f}")

# ── Free vs Upgraded Users ──────────────────────────────────────────────────
print("\n\n💰 FREE vs UPGRADED USER DISTRIBUTION")

# Upgraded = users who ever hit a billing/upgrade event
upgrade_events = ['upgrade', 'subscribe', 'billing', 'checkout', 'paid', 'plan_upgrade']
billing_mask = df['event'].str.lower().str.contains('|'.join(upgrade_events), na=False)
upgraded_users = df[billing_mask]['user_id'].unique()

# Also check via credits_used vs addon_credits_used as signal
credit_users = df[df['event'] == 'addon_credits_used']['user_id'].unique()  # addon = paid feature

print(f"\n   Users with upgrade/billing events: {len(upgraded_users):,}")
print(f"   Users with addon_credits_used     : {len(credit_users):,}")

# sign_up users as baseline
signup_users = df[df['event'].isin(['sign_up', 'new_user_created'])]['user_id'].unique()
print(f"\n   Users who signed up / new_user_created: {len(signup_users):,}")

# Identify if there's an explicit plan/tier field
plan_cols = [c for c in df.columns if 'plan' in c.lower() or 'tier' in c.lower() or 'subscription' in c.lower() or 'upgrade' in c.lower()]
print(f"\n   Plan/tier related columns: {plan_cols}")

# Check credits columns as proxy for engagement tier
print(f"\n   CREDIT USAGE SIGNALS:")
print(f"   credits_used events   : {(df['event'] == 'credits_used').sum():,}")
print(f"   addon_credits_used    : {(df['event'] == 'addon_credits_used').sum():,}")
print(f"   credits_exceeded      : {(df['event'] == 'credits_exceeded').sum():,}")
print(f"   credits_below_1       : {(df['event'] == 'credits_below_1').sum():,}")
print(f"   credits_below_2       : {(df['event'] == 'credits_below_2').sum():,}")
print(f"   credits_below_3       : {(df['event'] == 'credits_below_3').sum():,}")
print(f"   credits_below_4       : {(df['event'] == 'credits_below_4').sum():,}")

# prop_credit_amount distribution
credit_amt = df['prop_credit_amount'].dropna()
if len(credit_amt) > 0:
    print(f"\n   prop_credit_amount (non-null: {len(credit_amt):,}):")
    print(f"     Unique values : {credit_amt.nunique()}")
    print(f"     Value counts  : {credit_amt.value_counts().head(10).to_dict()}")
    print(f"     Mean          : {credit_amt.mean():.2f}")
    print(f"     Median        : {credit_amt.median():.2f}")

# prop_credits_used distribution
credits_used_col = df['prop_credits_used'].dropna()
if len(credits_used_col) > 0:
    print(f"\n   prop_credits_used (non-null: {len(credits_used_col):,}):")
    print(f"     Unique values : {credits_used_col.nunique()}")
    print(f"     Mean          : {credits_used_col.mean():.4f}")
    print(f"     Median        : {credits_used_col.median():.4f}")
    print(f"     Max           : {credits_used_col.max():.4f}")

# Store lifecycle summary
lifecycle_summary_df = lifecycle_df.reset_index()
print(f"\n✅ Stored: lifecycle_summary_df ({len(lifecycle_summary_df)} rows x {lifecycle_summary_df.shape[1]} cols)")
print(f"✅ Stored: upgraded_users ({len(upgraded_users)} users), credit_users ({len(credit_users)} users)")
