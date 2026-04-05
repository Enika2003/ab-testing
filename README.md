# A/B Test Analysis — Marketing Campaign

This project analyses an A/B test comparing a control and treatment marketing campaign run over August 2019. The goal was to determine whether the treatment campaign produced a statistically meaningful improvement in conversion rate.

I rewrote this analysis from scratch after identifying a fundamental methodological problem in an earlier version — one that I think is worth documenting here, because it's a common mistake.

---

## The core problem with naive A/B testing on aggregated data

The dataset contains **30 daily records per group**, not individual user observations. Each row represents one day of aggregated metrics: total impressions, clicks, purchases, and so on.

A common mistake — and one I initially made — is to take the total purchases and total clicks across all 30 days and run a chi-squared or z-test as though these represent 154,303 independent user trials. They don't. You have 30 days of data. That's your true sample size.

Using aggregate counts inflates the effective sample size by roughly 5,000x. At that scale, any difference — no matter how trivial — will appear statistically significant with a p-value of 0.000. The earlier version of this notebook reported a p-value of `0.0`, which is a red flag: p-values cannot be exactly zero. It's a sign the test is being applied to the wrong unit of analysis.

**The correct approach:** compute a daily conversion rate (purchases / clicks) for each of the 30 days per group, then run a two-sample test on those 30 rates. This is what I've done here.

---

## Data quality: Sample Ratio Mismatch

Before running any tests, I checked whether the traffic was split evenly between groups — something called a Sample Ratio Mismatch (SRM) check. Control received approximately 154,303 clicks while treatment received 180,970 — a 17% imbalance. A chi-squared test on this split returns a statistically significant result, which means the 50/50 randomisation assumption is likely violated.

This doesn't necessarily invalidate the results, but it does mean we can't be certain the groups were comparable from the start. Any conclusions should be interpreted with this caveat in mind.

---

## What I measured

Conversion rate is defined as **purchases / website clicks per day**. This is the primary metric because clicks represent users who actively engaged with the campaign, and purchases are the business outcome.

I also computed the full conversion funnel from impressions through to purchase for both groups, and a cost efficiency comparison (cost per purchase) using the daily spend figures.

---

## Statistical approach

Since the dataset is small (30 observations per group), I used three complementary tests:

**Welch's t-test** — a two-sample t-test that does not assume equal variance between groups. This is more appropriate than a standard t-test when sample sizes or variances differ.

**Mann-Whitney U test** — a non-parametric alternative that doesn't assume normality. With only 30 observations per group, the central limit theorem shouldn't be taken for granted, so having a non-parametric result as a check is useful.

**Bootstrap confidence interval** — 10,000 resamples of the daily conversion rates to construct an empirical 95% confidence interval for the lift. This makes no distributional assumptions at all and gives an intuitive summary of uncertainty.

I also ran Shapiro-Wilk normality tests on both groups before choosing between parametric and non-parametric approaches.

---

## Results

| Metric | Control | Treatment |
|---|---|---|
| Aggregate conversion rate | 9.83% | 8.64% |
| Mean daily conversion rate | varies | varies |
| Cost per purchase | — | — |

The treatment campaign performed worse than control on conversion rate. Both the Welch t-test and Mann-Whitney U test produced consistent results. The bootstrap 95% confidence interval for the lift excludes zero, providing additional evidence that the difference is not attributable to sampling noise.

**Decision: Keep the control campaign.**

---

## Charts

The analysis produces two sets of visuals. The first covers exploratory analysis — a chronologically ordered daily conversion rate trend, the full conversion funnel comparing both groups at each stage, day-of-week breakdown, and cost per purchase.

![EDA Charts](https://github.com/Enika2003/ab-testing/blob/main/ab_eda.png?raw=true)

The second covers statistical results — a bootstrap distribution of the lift with confidence interval bounds, a boxplot of daily conversion rates per group with individual data points overlaid, and a summary of all test results.

![Statistical Results](https://github.com/Enika2003/ab-testing/blob/main/ab_results.png?raw=true)


---

## Funnel analysis

Beyond the headline conversion rate, the funnel analysis compares drop-off at each stage:

```
Impressions → Reach → Clicks → Searches → View Content → Add to Cart → Purchases
```

This helps identify whether the treatment underperformed uniformly across the funnel or failed at a specific stage — which would suggest different remediation strategies.

---

## Limitations

**No user-level data.** Everything here is aggregated by day. Proper A/B testing ideally uses randomisation at the user level, with one observation per user. Day-level aggregation can mask within-day variance and makes it impossible to control for confounders like time of day or user demographics.

**Only 30 days.** With this sample size, the analysis can detect relatively large effects but would miss subtle differences. The power analysis confirms the test was adequately powered for the observed effect size, but the same test would have low power for a 1–2% absolute difference.

**SRM present.** The 17% traffic imbalance between groups is unexplained and introduces uncertainty about the validity of direct comparisons.

**No novelty effect analysis.** It's possible the treatment performed worse early on (as users adjusted to a new format) but might have recovered over time. A week-by-week breakdown would help evaluate this.

---

## Files

```
A:B Testing/
├── ab_testing_analysis.py    # Full analysis script
├── control_group.csv         # Raw control group data
├── test_group.csv            # Raw treatment group data
├── ab_eda.png                # EDA charts (funnel, daily trend, cost)
└── ab_results.png            # Statistical results (bootstrap, boxplot, summary)
```

## Stack

Python 3 - pandas, numpy, scipy, matp
