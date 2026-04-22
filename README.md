# Trader Performance vs Market Sentiment
### Primetrade.ai — Data Science Intern Assignment

**Dataset period:** May 2023 – May 2025  
**Datasets:** Bitcoin Fear/Greed Index (2,644 days) × Hyperliquid trader data (32 accounts, 211K+ raw rows)

## Objective

The goal of this analysis is to understand how trader performance and behavior change across market sentiment regimes (Fear vs Greed), and whether those patterns can inform practical strategy adjustments.

## What To Look For

- The notebook is the narrated version of the analysis.
- `trader_sentiment_analysis.py` reproduces the full workflow and exports the charts.
- The main story is simple: traders do more in Fear, but not necessarily better.

---

## Setup & Run

```bash
pip install -r requirements.txt

# Run the full analysis (generates all charts):
python trader_sentiment_analysis.py

# Or open the notebook:
jupyter notebook trader_sentiment_analysis.ipynb
```

Place `fear_greed_index.csv` and `historical_data.csv` in the same directory.

If you want the full written walk-through, open the notebook first. If you just want the charts and summary tables, run `analysis.py`.

---

## Methodology

### Data Cleaning
- **Duplicates:** Removed 6,504 duplicate trade rows (identified by Transaction Hash + Account + Trade ID).  
- **Date alignment:** Parsed `Timestamp IST` (DD-MM-YYYY HH:MM) to UTC date; matched to Fear/Greed date column on daily granularity.  
- **Overlap:** 475 of 480 trade-days had matching sentiment data (99.0% coverage).  
- **Direction flags:** Derived `is_open_long`, `is_open_short`, and `is_closing` from the `Direction` column to compute Long/Short ratios and meaningful close-trade win rates.  
- **Win rate:** Computed only on closing trades (Close Long / Close Short / Sell) so open positions with `Closed PnL = 0` do not blur the signal.

### Key Metrics Built
| Metric | Definition |
|---|---|
| `total_pnl` | Sum of Closed PnL per account per day |
| `win_rate` | Winning closing trades / total closing trades |
| `drawdown_proxy` | Absolute value of worst single-trade loss per day |
| `ls_ratio` | Open Long count / (Open Short count + 0.01) |
| `pnl_per_trade` | Total PnL / total trades per day |
| `avg_size_usd` | Mean trade size in USD per day |
| `n_trades` | Total trades per account per day |

### In Plain English
- Fear days are busier.
- Greed days are quieter, but the per-trade edge is not worse.
- Segment behavior matters more than a one-size-fits-all rule.

### Trader Segments
1. **Size segment** — Low / Mid / High based on account-level avg trade size (25th/75th percentile split)  
2. **Frequency segment** — Frequent vs Infrequent (median split on trades per active day)  
3. **Consistency segment** — Inconsistent (win rate < 40%) / Moderate / Consistent Winner (> 60%)

---

## Key Findings & Insights

### Insight 1: Fear Days Generate 2.6× More PnL (Statistically Significant)
| Metric | Fear-zone | Greed-zone | Δ |
|---|---|---|---|
| Avg daily PnL | **$39,176** | $15,245 | +157% |
| Median daily PnL | **$2,169** | $1,009 | +115% |
| Avg win rate | 73.1% | **74.6%** | −1.5pp |
| Avg trade count | **802** | 284 | +183% |
| Avg L/S ratio | **558** | 336 | +66% |
| Avg drawdown proxy | **$2,792** | $1,120 | +149% |

**Statistical test:** t=2.877, p=0.004 for PnL (significant at α=0.05).  
**Interpretation:** At first glance, this looks like traders are simply better in Fear. After breaking it down, that story weakens: win rates are nearly unchanged, and per-trade PnL is actually higher in Greed. So the big PnL gap is mostly a **participation effect** (more trades), not clear evidence of better execution. 
*This is a correlation, not a causal claim.*
**Chart observation:** In Chart 1, Extreme Fear spikes both PnL and drawdown at the same time, which is exactly the risk-reward tradeoff you would expect in volatile phases.
**Why it matters:** The useful takeaway is not “Fear is good,” but “Fear changes how aggressively traders show up.”

### Insight 2: Traders Chase Long Bias in Both Regimes, More So in Fear
The Long/Short ratio is **558:1 in Fear-zone vs 336:1 in Greed-zone** — meaning traders aggressively add long exposure during fearful markets. This is contrarian behavior (buying the dip), which pays off when fear is a temporary overreaction but amplifies losses during sustained downtrends. The Extreme Fear sub-category shows the highest trade volumes (1,497 avg trades/day) confirming panic-and-buy behavior.
Note: the L/S ratio is based on raw counts of open trades, so the absolute values are large; the relative shift across regimes is the important signal.
**Chart observation:** In Chart 2, trade count drops sharply moving from Fear to Greed, while long bias stays elevated in both regimes.
**Why it matters:** This is where the style signal starts to show up. The same market regime does not fit every trader.

### Insight 3: High-Size Traders Are Sentiment-Asymmetric
| Segment | Fear-zone PnL | Greed-zone PnL | Asymmetry |
|---|---|---|---|
| Low Size | $117 | $3,127 | Greed-favoring |
| Mid Size | $5,474 | $5,618 | Neutral |
| **High Size** | **$11,127** | **$2,348** | **Fear-favoring** |
| Frequent | $7,715 | $5,596 | Fear-favoring |
| Infrequent | $2,549 | $2,938 | Greed-favoring |

**Interpretation:** Large-position traders perform 4.7× better in Fear-zones than Greed-zones. They are likely mean-reversion players who thrive on volatility and fear-driven dislocations. Small traders do better in Greed conditions — they likely ride momentum. This points to a simple rule: position sizing should adapt to the regime.

### Bonus Insight: Extreme Greed Has a High Win Rate but Low PnL
Extreme Greed days show the highest win rate (84%) but middling total PnL ($22,596) compared to Extreme Fear ($51,318 PnL, 65% win rate). Interestingly, this suggests traders are winning more often in Extreme Greed but likely with smaller or lower-conviction positions near local tops.

## Limitations

- L/S ratio is based on trade counts, not position notional, so it measures directional activity more than true exposure.
- Sentiment is likely a proxy for volatility and market regime; this analysis does not establish causality.
- The sample is 32 accounts on one platform, so behavior may not generalize to all trader populations.
- Aggregation is daily; intraday timing effects are intentionally not modeled.

---

## Strategy Recommendations (Part C)

### Strategy 1 — Fear Scaling Protocol (for Frequent + High-Size Traders)
> **"During Fear-zone days, Frequent and High-Size traders should increase average position size by 1.25–1.5× their neutral baseline."**

- **Why:** Frequent traders earn $7,715 avg daily PnL in Fear vs $5,596 in Greed (+38%). High-Size traders earn $11,127 vs $2,348 (+374%). Both segments outperform in Fear on aggregate, but per-trade PnL is actually higher in Greed, which suggests the Fear edge is mainly tied to higher participation rather than better execution.  
- **Rule:** If Fear/Greed index < 40 for ≥2 consecutive days → expand position size limit to 1.4× baseline. Revert when FG crosses above 50.  
- **Guard:** Cap drawdown at 2× the 30-day average daily loss. The elevated drawdown proxy ($2,792 in Fear vs $1,120 in Greed) means stops must be wider, not abandoned.

### Strategy 2 — Greed-Day Pullback for Large-Position Traders
> **"During Greed-zone (FG > 60), High-Size traders should reduce average trade size by 30–40% and prefer short-duration, smaller positions."**

- **Why:** High-Size traders see a 79% PnL collapse in Greed-zones ($2,348 vs $11,127). Their strategy — likely mean-reversion / dip-buying — is structurally disadvantaged when markets are trending up and fear-driven dislocations are absent.  
- **Rule:** If FG > 60 for ≥5 days → reduce position limits to 65% of baseline for High-Size accounts. Redirect capacity toward Mid-Size strategies (which show stable PnL in both regimes).  
- **Guard:** Re-enter full-size mode only after FG drops below 55 (avoids whipsawing at the boundary).

---

## Charts Generated

| File | Description |
|---|---|
| `chart1_performance_by_sentiment.png` | PnL, win rate, drawdown by all 5 sentiment categories |
| `chart2_behavior_by_sentiment.png` | Trade frequency, L/S ratio, avg size by sentiment |
| `chart3_pnl_timeseries.png` | Rolling PnL time series with sentiment background |
| `chart4_segmentation.png` | Avg PnL by size, frequency, and consistency segment |
| `chart5_segment_fear_greed.png` | 6-panel: segment behavior in Fear vs Greed |
| `chart6_heatmap.png` | Win rate & PnL heatmap: sentiment × size segment |
| `chart7_ls_ratio.png` | Long/Short bias: Fear vs Greed by trader type |
| `chart8_pnl_violin.png` | PnL distribution violin plots: Fear vs Greed |


## Final Takeaway

Trader performance is less about sentiment itself and more about how traders adapt participation and sizing across regimes. The edge here looks like regime adjustment, not prediction.

