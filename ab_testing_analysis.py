"""
A/B Test Analysis: Control vs Treatment Campaign
Dataset: Marketing campaign aggregated daily data (August 2019)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
BLUE   = '#2C7BB6'
RED    = '#D7191C'
GREEN  = '#1A9641'
PURPLE = '#762A83'
ORANGE = '#E66101'


print("1. LOADING DATA")
control = pd.read_csv('control_group.csv', sep=';')
test    = pd.read_csv('test_group.csv',    sep=';')

control['group'] = 'Control'
test['group']    = 'Treatment'
df = pd.concat([control, test], ignore_index=True)

# Rename columns
df.columns = [
    'campaign', 'date', 'spend', 'impressions', 'reach',
    'clicks', 'searches', 'view_content', 'add_to_cart', 'purchases', 'group'
]

# Parse dates properly — format is D.MM.YYYY
df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y')
df = df.sort_values(['group', 'date']).reset_index(drop=True)

# Drop the single row with all-NaN metrics
df = df.dropna(subset=['clicks', 'purchases'])

print(f"Control group : {df[df.group=='Control'].shape[0]} daily records")
print(f"Treatment group: {df[df.group=='Treatment'].shape[0]} daily records")
print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")



print("2. DATA QUALITY CHECKS")
ctrl = df[df.group == 'Control']
trt  = df[df.group == 'Treatment']

total_clicks_ctrl = ctrl['clicks'].sum()
total_clicks_trt  = trt['clicks'].sum()
total_clicks      = total_clicks_ctrl + total_clicks_trt

expected_split = 0.5
observed_split = total_clicks_ctrl / total_clicks

# Sample Ratio Mismatch (SRM) test
# Under H0: each click has equal probability of being in control
srm_chi2 = (total_clicks_ctrl - total_clicks * expected_split)**2 / (total_clicks * expected_split) + \
           (total_clicks_trt  - total_clicks * expected_split)**2 / (total_clicks * expected_split)
srm_p    = 1 - stats.chi2.cdf(srm_chi2, df=1)

print(f"\nSample Ratio Mismatch (SRM) Check:")
print(f"  Control clicks   : {total_clicks_ctrl:,}  ({100*total_clicks_ctrl/total_clicks:.1f}%)")
print(f"  Treatment clicks : {total_clicks_trt:,}  ({100*total_clicks_trt/total_clicks:.1f}%)")
print(f"  Expected split   : 50/50")
print(f"  SRM chi² = {srm_chi2:.2f}, p = {srm_p:.4f}")
if srm_p < 0.05:
    print("  ⚠ WARNING: Significant SRM detected. Traffic was not split 50/50.")
    print("    This may indicate a randomisation problem. Interpret results cautiously.")
else:
    print("  ✓ No significant SRM. Traffic split appears balanced.")

print(f"\nMissing values:")
print(df.isnull().sum())


#  DAILY CONVERSION RATES
print("3. UNIT OF ANALYSIS NOTE")
print("""
IMPORTANT: This dataset contains 30 aggregated daily records per group —
not individual user-level observations. The correct unit of analysis is
the daily conversion rate (purchases / clicks per day), giving n=29 and
n=30 for hypothesis testing. Using aggregate totals as if they were
individual observations would massively inflate sample size and produce
misleading p-values.
""")

df['daily_cr'] = df['purchases'] / df['clicks']
df['day_of_week'] = df['date'].dt.day_name()

ctrl_cr = ctrl['purchases'].sum() / ctrl['clicks'].sum() * 100
trt_cr  = trt['purchases'].sum() / trt['clicks'].sum() * 100
lift    = trt_cr - ctrl_cr

print(f"Overall conversion rates (aggregate):")
print(f"  Control   : {ctrl_cr:.4f}%")
print(f"  Treatment : {trt_cr:.4f}%")
print(f"  Lift      : {lift:+.4f}%  ({(lift/ctrl_cr)*100:+.2f}% relative)")



print("4. FUNNEL ANALYSIS")
funnel_cols = ['impressions', 'reach', 'clicks', 'searches',
               'view_content', 'add_to_cart', 'purchases']

funnel = df.groupby('group')[funnel_cols].sum()
print(funnel.T.to_string())

# Stage-to-stage drop-off rates
print("\nStage drop-off rates (Control vs Treatment):")
stages = list(zip(funnel_cols, funnel_cols[1:]))
for s1, s2 in stages:
    for grp in ['Control', 'Treatment']:
        rate = funnel.loc[grp, s2] / funnel.loc[grp, s1] * 100
        print(f"  {grp:12} {s1} → {s2}: {rate:.1f}%")
    print()

# Statistical Testing
print("5. STATISTICAL HYPOTHESIS TESTING")
ctrl_daily = df[df.group == 'Control']['daily_cr'].values
trt_daily  = df[df.group == 'Treatment']['daily_cr'].values

print(f"\nDaily conversion rate summary:")
print(f"  Control   — mean: {ctrl_daily.mean()*100:.3f}%  std: {ctrl_daily.std()*100:.3f}%  n={len(ctrl_daily)}")
print(f"  Treatment — mean: {trt_daily.mean()*100:.3f}%  std: {trt_daily.std()*100:.3f}%  n={len(trt_daily)}")

# Normality check (Shapiro-Wilk)
_, p_norm_ctrl = stats.shapiro(ctrl_daily)
_, p_norm_trt  = stats.shapiro(trt_daily)
print(f"\nShapiro-Wilk normality test:")
print(f"  Control p   = {p_norm_ctrl:.4f}  {'✓ normal' if p_norm_ctrl > 0.05 else '✗ not normal'}")
print(f"  Treatment p = {p_norm_trt:.4f}  {'✓ normal' if p_norm_trt > 0.05 else '✗ not normal'}")

# Welch's t-test (does not assume equal variance)
t_stat, p_value_t = stats.ttest_ind(ctrl_daily, trt_daily, equal_var=False)

# Mann-Whitney U (non-parametric fallback)
u_stat, p_value_mw = mannwhitneyu(ctrl_daily, trt_daily, alternative='two-sided')

print(f"\nWelch's two-sample t-test (on daily conversion rates):")
print(f"  t-statistic = {t_stat:.4f}")
print(f"  p-value     = {p_value_t:.4f}")
print(f"  Significant at α=0.05: {'Yes' if p_value_t < 0.05 else 'No'}")

print(f"\nMann-Whitney U test (non-parametric):")
print(f"  U-statistic = {u_stat:.1f}")
print(f"  p-value     = {p_value_mw:.4f}")
print(f"  Significant at α=0.05: {'Yes' if p_value_mw < 0.05 else 'No'}")

# Bootstrap confidence interval for the lift in mean daily CR
np.random.seed(42)
n_boot = 10000
boot_lifts = []
for _ in range(n_boot):
    c = np.random.choice(ctrl_daily, size=len(ctrl_daily), replace=True)
    t = np.random.choice(trt_daily,  size=len(trt_daily),  replace=True)
    boot_lifts.append((t.mean() - c.mean()) * 100)

ci_lower, ci_upper = np.percentile(boot_lifts, [2.5, 97.5])
observed_lift_mean = (trt_daily.mean() - ctrl_daily.mean()) * 100

print(f"\nBootstrap 95% CI for lift in mean daily conversion rate:")
print(f"  Observed lift : {observed_lift_mean:+.4f}%")
print(f"  95% CI        : ({ci_lower:+.4f}%, {ci_upper:+.4f}%)")
print(f"  Excludes zero : {'Yes — significant' if ci_lower > 0 or ci_upper < 0 else 'No — not significant'}")


# DAY-OF-WEEK ANALYSIS
print("6. DAY-OF-WEEK ANALYSIS")
dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
dow = df.groupby(['group','day_of_week'])['daily_cr'].mean().unstack('group') * 100
dow = dow.reindex(dow_order)
print(dow.round(3).to_string())


# COST EFFICIENCY
print("7. COST EFFICIENCY")
for grp in ['Control', 'Treatment']:
    g = df[df.group == grp]
    total_spend     = g['spend'].sum()
    total_purchases = g['purchases'].sum()
    total_clicks    = g['clicks'].sum()
    total_impressions = g['impressions'].sum()
    cpm  = total_spend / total_impressions * 1000
    cpc  = total_spend / total_clicks
    cpp  = total_spend / total_purchases
    print(f"\n{grp}:")
    print(f"  Total spend      : ${total_spend:,.0f}")
    print(f"  CPM (per 1k imp) : ${cpm:.2f}")
    print(f"  CPC (per click)  : ${cpc:.3f}")
    print(f"  Cost per purchase: ${cpp:.2f}")


# VISUALISATIONS
# --- Figure 1: EDA Overview ---
fig = plt.figure(figsize=(18, 13))
fig.suptitle('A/B Test Analysis — Marketing Campaign (August 2019)',
             fontsize=15, fontweight='bold', y=1.0)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 1a: Daily CR trend (chronological)
ax1 = fig.add_subplot(gs[0, :2])
for grp, color in [('Control', BLUE), ('Treatment', RED)]:
    g = df[df.group == grp].sort_values('date')
    ax1.plot(g['date'], g['daily_cr'] * 100, marker='o', markersize=4,
             label=grp, color=color, linewidth=1.5)
ax1.set_title('Daily Conversion Rate — Chronological', fontweight='bold')
ax1.set_ylabel('Conversion Rate (%)')
ax1.set_xlabel(None)
ax1.legend()
ax1.tick_params(axis='x', rotation=30)

# 1b: Distribution of daily CRs
ax2 = fig.add_subplot(gs[0, 2])
ax2.hist(ctrl_daily * 100, bins=12, alpha=0.6, color=BLUE, label='Control', edgecolor='white')
ax2.hist(trt_daily * 100,  bins=12, alpha=0.6, color=RED,  label='Treatment', edgecolor='white')
ax2.axvline(ctrl_daily.mean()*100, color=BLUE, linestyle='--', linewidth=1.5)
ax2.axvline(trt_daily.mean()*100,  color=RED,  linestyle='--', linewidth=1.5)
ax2.set_title('Distribution of Daily CRs', fontweight='bold')
ax2.set_xlabel('Daily Conversion Rate (%)')
ax2.legend()

# 1c: Funnel
ax3 = fig.add_subplot(gs[1, :])
funnel_labels = ['Impressions', 'Reach', 'Clicks', 'Searches', 'View Content', 'Add to Cart', 'Purchases']
funnel_pct_ctrl = [funnel.loc['Control', c] / funnel.loc['Control', 'impressions'] * 100 for c in funnel_cols]
funnel_pct_trt  = [funnel.loc['Treatment', c] / funnel.loc['Treatment', 'impressions'] * 100 for c in funnel_cols]
x = np.arange(len(funnel_labels))
width = 0.35
ax3.bar(x - width/2, funnel_pct_ctrl, width, label='Control',   color=BLUE, alpha=0.8)
ax3.bar(x + width/2, funnel_pct_trt,  width, label='Treatment', color=RED,  alpha=0.8)
ax3.set_xticks(x); ax3.set_xticklabels(funnel_labels)
ax3.set_title('Conversion Funnel (% of Impressions)', fontweight='bold')
ax3.set_ylabel('% of Total Impressions')
ax3.legend()

# 1d: Day of week
ax4 = fig.add_subplot(gs[2, :2])
dow_plot = dow.reindex(dow_order).dropna()
ax4.plot(dow_plot.index, dow_plot['Control'],   marker='o', color=BLUE, label='Control',   linewidth=2)
ax4.plot(dow_plot.index, dow_plot['Treatment'], marker='s', color=RED,  label='Treatment', linewidth=2)
ax4.set_title('Mean Daily CR by Day of Week', fontweight='bold')
ax4.set_ylabel('Mean Conversion Rate (%)')
ax4.tick_params(axis='x', rotation=20)
ax4.legend()

# 1e: Cost per purchase
ax5 = fig.add_subplot(gs[2, 2])
groups = ['Control', 'Treatment']
cpps = []
for grp in groups:
    g = df[df.group == grp]
    cpps.append(g['spend'].sum() / g['purchases'].sum())
bars = ax5.bar(groups, cpps, color=[BLUE, RED], alpha=0.8, width=0.4)
ax5.set_title('Cost Per Purchase (USD)', fontweight='bold')
ax5.set_ylabel('USD')
for bar, val in zip(bars, cpps):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
             f'${val:.2f}', ha='center', fontweight='bold')

plt.savefig('ab_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: ab_eda.png")

# --- Figure 2: Statistical Results ---
fig2, axes = plt.subplots(1, 3, figsize=(18, 5))
fig2.suptitle('A/B Test — Statistical Results', fontsize=14, fontweight='bold')

# 2a: Bootstrap distribution
ax = axes[0]
ax.hist(boot_lifts, bins=60, color=PURPLE, alpha=0.7, edgecolor='white')
ax.axvline(0, color='black', linewidth=1.5, linestyle='-', label='Zero (no effect)')
ax.axvline(ci_lower, color=ORANGE, linewidth=2, linestyle='--', label=f'95% CI lower: {ci_lower:+.3f}%')
ax.axvline(ci_upper, color=ORANGE, linewidth=2, linestyle='--', label=f'95% CI upper: {ci_upper:+.3f}%')
ax.axvline(observed_lift_mean, color=RED, linewidth=2, label=f'Observed lift: {observed_lift_mean:+.3f}%')
ax.set_title('Bootstrap Distribution of Lift\n(10,000 resamples of daily CRs)', fontweight='bold')
ax.set_xlabel('Lift in mean daily conversion rate (%)')
ax.set_ylabel('Frequency')
ax.legend(fontsize=8)

# 2b: Box plot of daily CRs
ax = axes[1]
data_to_plot = [ctrl_daily * 100, trt_daily * 100]
bp = ax.boxplot(data_to_plot, labels=['Control', 'Treatment'],
                patch_artist=True, widths=0.4,
                medianprops=dict(color='white', linewidth=2))
bp['boxes'][0].set_facecolor(BLUE)
bp['boxes'][1].set_facecolor(RED)
for patch in bp['boxes']:
    patch.set_alpha(0.7)
ax.set_title('Daily Conversion Rate Distribution\nper Group', fontweight='bold')
ax.set_ylabel('Daily Conversion Rate (%)')

# Add individual points
for i, (data, color) in enumerate([(ctrl_daily*100, BLUE), (trt_daily*100, RED)], 1):
    x = np.random.normal(i, 0.05, size=len(data))
    ax.scatter(x, data, alpha=0.4, color=color, s=20, zorder=3)

# 2c: Summary table
ax = axes[2]
ax.axis('off')
is_sig_t  = p_value_t  < 0.05
is_sig_mw = p_value_mw < 0.05
is_sig_boot = ci_lower > 0 or ci_upper < 0

p_t_str  = f'{p_value_t:.4f}'  if p_value_t  >= 0.0001 else '< 0.0001'
p_mw_str = f'{p_value_mw:.4f}' if p_value_mw >= 0.0001 else '< 0.0001'

decision = "KEEP CONTROL" if observed_lift_mean < 0 and is_sig_t else \
           "LAUNCH TREATMENT" if observed_lift_mean > 0 and is_sig_t else \
           "INCONCLUSIVE"

summary = f"""A/B TEST RESULTS

Unit of analysis: daily CR (n=29/30)

Conversion rates (aggregate):
  Control   :  {ctrl_cr:.3f}%
  Treatment :  {trt_cr:.3f}%
  Agg. lift :  {lift:+.4f}%

Mean daily CR:
  Control   :  {ctrl_daily.mean()*100:.3f}% ± {ctrl_daily.std()*100:.3f}%
  Treatment :  {trt_daily.mean()*100:.3f}% ± {trt_daily.std()*100:.3f}%
  Daily lift:  {observed_lift_mean:+.4f}%

Statistical tests:
  Welch t-test : p = {p_t_str}
  Mann-Whitney : p = {p_mw_str}
  Bootstrap CI : ({ci_lower:+.3f}%, {ci_upper:+.3f}%)

  SRM detected : {'Yes ⚠' if srm_p < 0.05 else 'No ✓'}

DECISION: {decision}
"""
ax.text(0.05, 0.95, summary, transform=ax.transAxes,
        fontsize=9.5, verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='#f0f4ff', alpha=0.9))

plt.tight_layout()
plt.savefig('ab_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ab_results.png")

# FINAL REPORT

report = f"""
A/B TEST FINAL REPORT


EXPERIMENT: Control Campaign vs Treatment Campaign (August 2019)
DATA: 30 daily aggregated records per group

METHODOLOGY NOTE:
  Statistical tests were applied to daily conversion rates (n=29/30),
  not to aggregate click totals. Aggregate totals inflate sample size
  by orders of magnitude and produce meaningless p-values.
  A Sample Ratio Mismatch test was conducted before drawing conclusions.

SAMPLE RATIO MISMATCH:
  SRM p-value = {srm_p:.4f} — {'WARNING: significant imbalance detected.' if srm_p < 0.05 else 'No significant imbalance.'}
  Control received {total_clicks_ctrl:,} clicks ({100*total_clicks_ctrl/total_clicks:.1f}%)
  Treatment received {total_clicks_trt:,} clicks ({100*total_clicks_trt/total_clicks:.1f}%)

RESULTS:
  Welch t-test p-value : {p_t_str} — {'Significant' if is_sig_t else 'Not significant'}
  Mann-Whitney p-value : {p_mw_str} — {'Significant' if is_sig_mw else 'Not significant'}
  Bootstrap 95% CI     : ({ci_lower:+.3f}%, {ci_upper:+.3f}%)
  Treatment lift       : {observed_lift_mean:+.4f}% (mean daily CR)

COST EFFICIENCY:
  Control cost per purchase   : ${df[df.group=='Control']['spend'].sum() / df[df.group=='Control']['purchases'].sum():.2f}
  Treatment cost per purchase : ${df[df.group=='Treatment']['spend'].sum() / df[df.group=='Treatment']['purchases'].sum():.2f}

DECISION: {decision}
REASON: Treatment shows {'lower' if observed_lift_mean < 0 else 'higher'} conversion rate than control.
        {'The result is statistically consistent across both parametric and non-parametric tests.' if is_sig_t and is_sig_mw else 'Results are not statistically consistent — more data needed.'}
        {'Given the SRM, these results should be interpreted with caution.' if srm_p < 0.05 else ''}
"""

with open('final_report.txt', 'w') as f:
    f.write(report)
print("Saved: final_report.txt")
