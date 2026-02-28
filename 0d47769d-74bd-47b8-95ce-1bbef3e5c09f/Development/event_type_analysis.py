
import pandas as pd
import numpy as np

# ─── BLOCK 2: EVENT TYPE ANALYSIS ───────────────────────────────────────────
print("=" * 70)
print("  EVENT TYPE ANALYSIS — FREQUENCIES & CATEGORIES")
print("=" * 70)

# Event frequencies
event_counts = hackathon_df['event'].value_counts()
total_events = len(hackathon_df)

print(f"\n📊 TOTAL UNIQUE EVENT TYPES: {event_counts.shape[0]}")
print(f"   Total event records: {total_events:,}")

print("\n📋 ALL EVENT TYPES (sorted by frequency):")
print(f"  {'Event Name':<65} {'Count':>8}  {'%':>7}")
print("  " + "-" * 82)
for evt, cnt in event_counts.items():
    pct = cnt / total_events * 100
    print(f"  {str(evt):<65} {cnt:>8,}  ({pct:>5.2f}%)")

# ── Category buckets ──────────────────────────────────────────────────────
print("\n🗂️  EVENT CATEGORY ANALYSIS (derived from naming patterns):")

def classify_event(evt):
    evt = str(evt).lower()
    if evt.startswith('$'):              return 'PostHog Internal'
    if 'onboarding' in evt:             return 'Onboarding'
    if 'block' in evt:                  return 'Block Interactions'
    if 'canvas' in evt and 'onboarding' not in evt: return 'Canvas Actions'
    if 'agent' in evt:                  return 'Agent/AI Usage'
    if 'run' in evt:                    return 'Execution'
    if 'script' in evt or 'deploy' in evt: return 'Deployment/Scripts'
    if 'signup' in evt or 'login' in evt or 'auth' in evt: return 'Auth/Identity'
    if 'billing' in evt or 'upgrade' in evt or 'subscribe' in evt or 'credit' in evt or 'plan' in evt: return 'Billing/Upgrade'
    if 'pageview' in evt or 'pageleave' in evt: return 'Navigation'
    if 'connection' in evt:             return 'Connections'
    if 'asset' in evt:                  return 'Assets'
    if 'tour' in evt:                   return 'Onboarding'
    return 'Other'

event_categories = hackathon_df['event'].apply(classify_event).value_counts()
print(f"\n  {'Category':<30} {'Events':>8}  {'Unique Types':>13}")
print("  " + "-" * 55)
for cat, cnt_cat in event_categories.items():
    # Count unique event types in this category
    u_types = hackathon_df[hackathon_df['event'].apply(classify_event) == cat]['event'].nunique()
    pct_cat = cnt_cat / total_events * 100
    print(f"  {cat:<30} {cnt_cat:>8,}  ({pct_cat:>5.1f}%)  unique_types={u_types}")

# Store for downstream
event_freq_df = event_counts.reset_index()
event_freq_df.columns = ['event', 'count']
event_freq_df['pct'] = (event_freq_df['count'] / total_events * 100).round(4)
event_freq_df['category'] = event_freq_df['event'].apply(classify_event)

print(f"\n✅ Stored: event_freq_df ({len(event_freq_df)} rows)")
