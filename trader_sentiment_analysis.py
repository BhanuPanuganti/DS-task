"""
Trader Performance vs Market Sentiment Analysis
Primetrade.ai — Data Science Intern Assignment
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#f6f4ef',
    'axes.facecolor':   '#ffffff',
    'axes.edgecolor':   '#c9c3b8',
    'axes.labelcolor':  '#2d3a3f',
    'axes.titlecolor':  '#1f2a30',
    'xtick.color':      '#4b5b63',
    'ytick.color':      '#4b5b63',
    'text.color':       '#2d3a3f',
    'grid.color':       '#d9d3c7',
    'grid.alpha':       0.6,
    'font.family':      'DejaVu Sans',
    'font.size':        10,
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'legend.facecolor': '#ffffff',
    'legend.edgecolor': '#c9c3b8',
})

SENTIMENT_COLORS = {
    'Extreme Fear': '#c44e52',
    'Fear':         '#dd8452',
    'Neutral':      '#8c8c8c',
    'Greed':        '#55a868',
    'Extreme Greed':'#4c9f70',
}
SENT_ORDER = ['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
BINARY_COLORS = {'Fear-zone': '#c44e52', 'Greed-zone': '#55a868'}

OUT = './charts'

# ═══════════════════════════════════════════════════════════════════════════
# PART A — DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("PART A — DATA PREPARATION")
print("=" * 60)

# ── Load ───────────────────────────────────────────────────────────────────
fg_raw = pd.read_csv('fear_greed_index.csv')
tr_raw = pd.read_csv('historical_data.csv')

print(f"\n[Fear/Greed] rows={fg_raw.shape[0]:,}  cols={fg_raw.shape[1]}")
print(f"[Trades]     rows={tr_raw.shape[0]:,}  cols={tr_raw.shape[1]}")

# ── Missing / duplicates ───────────────────────────────────────────────────
print("\n--- Missing values ---")
print("Fear/Greed:", fg_raw.isnull().sum().to_dict())
print("Trades:", tr_raw.isnull().sum().to_dict())

tr_dups = tr_raw.duplicated(subset=['Transaction Hash','Account','Trade ID']).sum()
print(f"\nDuplicate trade rows: {tr_dups:,}")

# ── Date parsing ───────────────────────────────────────────────────────────
fg = fg_raw.copy()
fg['date'] = pd.to_datetime(fg['date'])
fg = fg.drop_duplicates('date').sort_values('date')

tr = tr_raw.copy()
tr['date'] = pd.to_datetime(
    tr['Timestamp IST'], format='%d-%m-%Y %H:%M', dayfirst=True
).dt.normalize()

# Remove exact duplicates
tr = tr.drop_duplicates(subset=['Transaction Hash','Account','Trade ID'])
print(f"\nAfter dedup: {len(tr):,} trades")

# ── Binary sentiment label ─────────────────────────────────────────────────
fg['binary'] = fg['classification'].map(lambda x:
    'Fear-zone'  if 'Fear'  in x else
    'Greed-zone' if 'Greed' in x else 'Neutral'
)

# ── Key direction flags ────────────────────────────────────────────────────
tr['is_open_long']  = tr['Direction'].isin(['Open Long','Buy'])
tr['is_open_short'] = tr['Direction'].isin(['Open Short'])
tr['is_closing']    = tr['Direction'].isin(['Close Long','Close Short','Sell'])

# ── Merge ─────────────────────────────────────────────────────────────────
tr = tr.merge(
    fg[['date','value','classification','binary']],
    on='date', how='inner'
)
print(f"After merge: {len(tr):,} trades on {tr['date'].nunique()} days "
      f"({tr['binary'].value_counts().to_dict()})")

# ═══════════════════════════════════════════════════════════════════════════
# BUILD DAILY METRICS
# ═══════════════════════════════════════════════════════════════════════════
print("\n--- Building daily metrics ---")

daily = (tr.groupby(['date','Account','classification','binary','value'])
         .agg(
             n_trades      = ('Trade ID',     'count'),
             total_pnl     = ('Closed PnL',   'sum'),
             avg_size_usd  = ('Size USD',     'mean'),
             total_size_usd= ('Size USD',     'sum'),
             n_open_long   = ('is_open_long', 'sum'),
             n_open_short  = ('is_open_short','sum'),
             n_closing     = ('is_closing',   'sum'),
             winning_trades= ('Closed PnL',   lambda x: (x > 0).sum()),
             losing_trades = ('Closed PnL',   lambda x: (x < 0).sum()),
             max_win       = ('Closed PnL',   'max'),
             max_loss      = ('Closed PnL',   'min'),
         ).reset_index())

daily['win_rate']    = daily['winning_trades'] / daily['n_closing'].clip(lower=1)
daily['ls_ratio']   = daily['n_open_long'] / (daily['n_open_short'] + 0.01)
daily['drawdown_proxy'] = daily['max_loss'].abs()

print(f"Daily rows: {len(daily):,}  |  accounts: {daily['Account'].nunique()}")

# ── Account-level summary ─────────────────────────────────────────────────
acct = (tr.groupby('Account')
        .agg(
            total_trades  = ('Trade ID',     'count'),
            total_pnl     = ('Closed PnL',   'sum'),
            avg_size_usd  = ('Size USD',     'mean'),
            active_days   = ('date',         'nunique'),
            winning_trades= ('Closed PnL',   lambda x: (x > 0).sum()),
            closing_trades= ('is_closing',   'sum'),
            n_open_long   = ('is_open_long', 'sum'),
            n_open_short  = ('is_open_short','sum'),
        ).reset_index())

acct['win_rate']        = acct['winning_trades'] / acct['closing_trades'].clip(lower=1)
acct['trades_per_day']  = acct['total_trades']   / acct['active_days']
acct['ls_ratio']        = acct['n_open_long']    / (acct['n_open_short'] + 0.01)

# ── Sentiment-level daily aggregates ──────────────────────────────────────
sent_daily = (tr.groupby(['date','classification','binary','value'])
              .agg(
                  n_trades     = ('Trade ID',     'count'),
                  total_pnl    = ('Closed PnL',   'sum'),
                  avg_size_usd = ('Size USD',     'mean'),
                  n_open_long  = ('is_open_long', 'sum'),
                  n_open_short = ('is_open_short','sum'),
                  n_closing    = ('is_closing',   'sum'),
                  winning      = ('Closed PnL',   lambda x: (x > 0).sum()),
                  max_loss     = ('Closed PnL',   'min'),
              ).reset_index())

sent_daily['win_rate']       = sent_daily['winning'] / sent_daily['n_closing'].clip(lower=1)
sent_daily['ls_ratio']       = sent_daily['n_open_long'] / (sent_daily['n_open_short'] + 0.01)
sent_daily['drawdown_proxy'] = sent_daily['max_loss'].abs()

print("Daily market-level rows:", len(sent_daily))

# ═══════════════════════════════════════════════════════════════════════════
# PART B — ANALYSIS & CHARTS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PART B — ANALYSIS")
print("=" * 60)

# ────────────────────────────────────────────────────────────────────────────
# CHART 1: PnL & win-rate across all 5 sentiment categories
# ────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Chart 1 — Performance by Sentiment Category', fontsize=15, y=1.01)

for ax, metric, label, fmt in zip(
    axes,
    ['total_pnl', 'win_rate', 'drawdown_proxy'],
    ['Daily Total PnL (USD)', 'Win Rate', 'Drawdown Proxy (|max loss|, USD)'],
    ['${:,.0f}', '{:.1%}', '${:,.0f}']
):
    order = [s for s in SENT_ORDER if s in sent_daily['classification'].unique()]
    means = sent_daily.groupby('classification')[metric].mean().reindex(order)
    errs  = sent_daily.groupby('classification')[metric].sem().reindex(order)
    colors = [SENTIMENT_COLORS[s] for s in order]
    bars = ax.bar(order, means, yerr=errs, color=colors, alpha=0.85,
                  capsize=5, error_kw={'ecolor':'#6f7b82','linewidth':1.2})
    ax.set_title(label)
    ax.set_xlabel('Sentiment')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(axis='y', alpha=0.4)
    for bar, val in zip(bars, means):
        txt = fmt.format(val) if 'pnl' in metric or 'draw' in metric else '{:.1%}'.format(val)
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + errs[means.index[list(means).index(val)]]*0.2,
            txt, ha='center', va='bottom', fontsize=8, color='#2d3a3f')

plt.tight_layout()
plt.savefig(f'{OUT}/chart1_performance_by_sentiment.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 1 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 2: Behavior changes — trade frequency, L/S ratio, avg size
# ────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Chart 2 — Trader Behavior by Sentiment Category', fontsize=15, y=1.01)

for ax, metric, label in zip(
    axes,
    ['n_trades', 'ls_ratio', 'avg_size_usd'],
    ['Avg Daily Trades', 'Long/Short Ratio', 'Avg Trade Size (USD)']
):
    order = [s for s in SENT_ORDER if s in sent_daily['classification'].unique()]
    means = sent_daily.groupby('classification')[metric].mean().reindex(order)
    colors = [SENTIMENT_COLORS[s] for s in order]
    bars = ax.bar(order, means, color=colors, alpha=0.85)
    ax.set_title(label)
    ax.set_xlabel('Sentiment')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(axis='y', alpha=0.4)
    ax.axhline(1.0 if metric == 'ls_ratio' else means.mean(),
               color='#6f7b82', linestyle='--', linewidth=1, alpha=0.6)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
            f'{val:.2f}', ha='center', va='bottom', fontsize=9, color='#2d3a3f')

plt.tight_layout()
plt.savefig(f'{OUT}/chart2_behavior_by_sentiment.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 2 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 3: PnL time-series overlaid with sentiment
# ────────────────────────────────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(18, 6))
fig.suptitle('Chart 3 — Daily PnL vs Market Sentiment Over Time', fontsize=15)

# Background bands for sentiment
for _, row in sent_daily.sort_values('date').iterrows():
    color = SENTIMENT_COLORS.get(row['classification'], '#666')
    ax1.axvspan(row['date'] - pd.Timedelta('0.5D'),
                row['date'] + pd.Timedelta('0.5D'),
                alpha=0.12, color=color, linewidth=0)

# PnL line
pnl_ts = sent_daily.sort_values('date')
ax1.plot(pnl_ts['date'], pnl_ts['total_pnl'].rolling(7, center=True).mean(),
         color='#3b7dd8', linewidth=1.8, label='7-day rolling PnL')
ax1.fill_between(pnl_ts['date'],
                 pnl_ts['total_pnl'].rolling(7, center=True).mean(),
                 0, alpha=0.15, color='#3b7dd8')
ax1.set_xlabel('Date')
ax1.set_ylabel('Total Daily PnL (USD)', color='#2d3a3f')
ax1.axhline(0, color='#6f7b82', linewidth=0.8, linestyle='--', alpha=0.6)
ax1.grid(alpha=0.3)

patches = [mpatches.Patch(color=c, label=s, alpha=0.7)
           for s, c in SENTIMENT_COLORS.items()]
ax1.legend(handles=patches, loc='upper left', fontsize=8, ncol=5)

plt.tight_layout()
plt.savefig(f'{OUT}/chart3_pnl_timeseries.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 3 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 4: Trader segmentation — 3 segments
# ────────────────────────────────────────────────────────────────────────────

# Segment 1: High vs Low leverage proxy (avg_size_usd quartiles)
q75 = acct['avg_size_usd'].quantile(0.75)
q25 = acct['avg_size_usd'].quantile(0.25)
acct['size_segment'] = pd.cut(acct['avg_size_usd'],
    bins=[-np.inf, q25, q75, np.inf],
    labels=['Low Size', 'Mid Size', 'High Size'])

# Segment 2: Frequent vs infrequent (trades_per_day median split)
med_freq = acct['trades_per_day'].median()
acct['freq_segment'] = np.where(acct['trades_per_day'] >= med_freq, 'Frequent', 'Infrequent')

# Segment 3: Consistent winners vs inconsistent
acct['winner_segment'] = pd.cut(acct['win_rate'],
    bins=[-np.inf, 0.4, 0.6, np.inf],
    labels=['Inconsistent', 'Moderate', 'Consistent Winner'])

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Chart 4 — Trader Segmentation Analysis', fontsize=15)

seg_configs = [
    ('size_segment',   'Avg Trade Size Segment',   ['Low Size','Mid Size','High Size'],
     ['#e74c3c','#f39c12','#2ecc71']),
    ('freq_segment',   'Trade Frequency Segment',  ['Infrequent','Frequent'],
     ['#e74c3c','#2ecc71']),
    ('winner_segment', 'Consistency Segment',      ['Inconsistent','Moderate','Consistent Winner'],
     ['#e74c3c','#f39c12','#2ecc71']),
]

for ax, (seg, title, order, colors) in zip(axes, seg_configs):
    seg_pnl = acct.groupby(seg)['total_pnl'].mean().reindex(order)
    bars = ax.bar(order, seg_pnl, color=colors, alpha=0.85)
    ax.set_title(f'{title}\n(Avg Total PnL per Trader)')
    ax.set_xlabel(title.split(' Segment')[0])
    ax.set_ylabel('Avg Total PnL (USD)')
    ax.grid(axis='y', alpha=0.4)
    ax.axhline(0, color='#6f7b82', linewidth=0.8, linestyle='--', alpha=0.6)
    for bar, val in zip(bars, seg_pnl):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (abs(seg_pnl.max())*0.02 if val >= 0 else -abs(seg_pnl.max())*0.06),
                f'${val:,.0f}', ha='center', va='bottom', fontsize=9, color='#2d3a3f')

plt.tight_layout()
plt.savefig(f'{OUT}/chart4_segmentation.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 4 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 5: Segment behavior under Fear vs Greed
# ────────────────────────────────────────────────────────────────────────────

# Merge daily with account segments
daily_seg = daily.merge(
    acct[['Account','size_segment','freq_segment','winner_segment']],
    on='Account', how='left'
)

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Chart 5 — Segment Behavior: Fear vs Greed Days', fontsize=15, y=1.01)

metrics_cfg = [
    ('total_pnl',    'Avg Daily PnL (USD)'),
    ('win_rate',     'Avg Win Rate'),
    ('avg_size_usd', 'Avg Trade Size (USD)'),
    ('n_trades',     'Avg Trades per Day'),
    ('ls_ratio',     'Avg L/S Ratio'),
    ('drawdown_proxy','Avg Drawdown Proxy (USD)'),
]

for idx, (metric, label) in enumerate(metrics_cfg):
    ax = axes[idx // 3][idx % 3]
    subset = daily_seg[daily_seg['binary'].isin(['Fear-zone','Greed-zone'])]
    grp = subset.groupby(['freq_segment','binary'])[metric].mean().unstack('binary')
    grp = grp[[c for c in ['Fear-zone','Greed-zone'] if c in grp.columns]]
    grp.plot(kind='bar', ax=ax,
             color=[BINARY_COLORS.get(c,'#95a5a6') for c in grp.columns],
             alpha=0.85, legend=(idx==0))
    ax.set_title(label)
    ax.set_xlabel('Frequency Segment')
    ax.tick_params(axis='x', rotation=0)
    ax.grid(axis='y', alpha=0.4)
    ax.axhline(0, color='#6f7b82', linewidth=0.8, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(f'{OUT}/chart5_segment_fear_greed.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 5 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 6: Heatmap — win rate by sentiment × size segment
# ────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Chart 6 — Win Rate & PnL Heatmap: Sentiment × Trader Segment', fontsize=14)

for ax, metric, label in zip(axes,
    ['win_rate','total_pnl'],
    ['Win Rate','Total PnL (USD)']):
    pivot = daily_seg.groupby(['classification','size_segment'])[metric].mean()
    pivot = pivot.unstack('size_segment').reindex(
        [s for s in SENT_ORDER if s in daily_seg['classification'].unique()])
    pivot = pivot.reindex(columns=['Low Size','Mid Size','High Size'])
    sns.heatmap(pivot, ax=ax, annot=True,
                fmt='.2f' if metric=='win_rate' else ',.0f',
                cmap='RdYlGn', linewidths=0.5,
                annot_kws={'size': 9})
    ax.set_title(label)
    ax.set_xlabel('Trade Size Segment')
    ax.set_ylabel('Sentiment')

plt.tight_layout()
plt.savefig(f'{OUT}/chart6_heatmap.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 6 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 7: Long/Short ratio during Fear vs Greed by segment
# ────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Chart 7 — Long/Short Bias: Fear vs Greed by Trader Type', fontsize=14)

for ax, seg_col, seg_order in zip(axes,
    ['freq_segment', 'winner_segment'],
    [['Infrequent','Frequent'], ['Inconsistent','Moderate','Consistent Winner']]):
    
    fg_data = daily_seg[daily_seg['binary'].isin(['Fear-zone','Greed-zone'])]
    grp = fg_data.groupby([seg_col,'binary'])['ls_ratio'].mean().unstack('binary')
    grp = grp.reindex(seg_order)
    grp = grp[[c for c in ['Fear-zone','Greed-zone'] if c in grp.columns]]
    grp.plot(kind='bar', ax=ax,
             color=[BINARY_COLORS[c] for c in grp.columns],
             alpha=0.85)
    ax.axhline(1.0, color='#6f7b82', linestyle='--', linewidth=1.2, alpha=0.7,
               label='Neutral (L=S)')
    ax.set_title(f'L/S Ratio by {seg_col.split("_segment")[0].title()}')
    ax.set_xlabel('')
    ax.set_ylabel('Long/Short Ratio')
    ax.tick_params(axis='x', rotation=15)
    ax.grid(axis='y', alpha=0.4)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT}/chart7_ls_ratio.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 7 saved")

# ────────────────────────────────────────────────────────────────────────────
# CHART 8: PnL distribution violin — Fear vs Greed
# ────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Chart 8 — PnL Distribution: Fear-zone vs Greed-zone Days', fontsize=14)

for ax, cap, title in zip(axes, [5000, 50000], ['Zoomed (±$5k)', 'Full range (±$50k)']):
    subset = daily[daily['binary'].isin(['Fear-zone','Greed-zone'])].copy()
    subset['total_pnl_capped'] = subset['total_pnl'].clip(-cap, cap)
    
    parts = ax.violinplot(
        [subset[subset['binary']=='Fear-zone']['total_pnl_capped'],
         subset[subset['binary']=='Greed-zone']['total_pnl_capped']],
        positions=[1, 2], widths=0.7, showmedians=True, showextrema=True
    )
    for pc, color in zip(parts['bodies'], ['#e74c3c','#2ecc71']):
        pc.set_facecolor(color); pc.set_alpha(0.6)
    parts['cmedians'].set_color('#2d3a3f')
    parts['cmins'].set_color('#6f7b82')
    parts['cmaxes'].set_color('#6f7b82')
    parts['cbars'].set_color('#6f7b82')
    
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Fear-zone','Greed-zone'])
    ax.set_ylabel('Daily PnL (USD)')
    ax.set_title(title)
    ax.axhline(0, color='#6f7b82', linewidth=0.8, linestyle='--', alpha=0.6)
    ax.grid(axis='y', alpha=0.4)

plt.tight_layout()
plt.savefig(f'{OUT}/chart8_pnl_violin.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("✓ Chart 8 saved")

# ═══════════════════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STATISTICAL SIGNIFICANCE TESTS")
print("=" * 60)

fear_pnl  = sent_daily[sent_daily['binary']=='Fear-zone']['total_pnl']
greed_pnl = sent_daily[sent_daily['binary']=='Greed-zone']['total_pnl']
t_stat, p_val = stats.ttest_ind(fear_pnl, greed_pnl)
print(f"\nPnL Fear vs Greed: t={t_stat:.3f}, p={p_val:.4f} "
      f"({'significant' if p_val < 0.05 else 'not significant'} at α=0.05)")

fear_wr  = sent_daily[sent_daily['binary']=='Fear-zone']['win_rate'].dropna()
greed_wr = sent_daily[sent_daily['binary']=='Greed-zone']['win_rate'].dropna()
t2, p2 = stats.ttest_ind(fear_wr, greed_wr)
print(f"Win Rate Fear vs Greed: t={t2:.3f}, p={p2:.4f} "
      f"({'significant' if p2 < 0.05 else 'not significant'} at α=0.05)")

fear_trades  = sent_daily[sent_daily['binary']=='Fear-zone']['n_trades']
greed_trades = sent_daily[sent_daily['binary']=='Greed-zone']['n_trades']
t3, p3 = stats.ttest_ind(fear_trades, greed_trades)
print(f"Trade Count Fear vs Greed: t={t3:.3f}, p={p3:.4f} "
      f"({'significant' if p3 < 0.05 else 'not significant'} at α=0.05)")

# ── Summary tables ─────────────────────────────────────────────────────────
print("\n--- Summary: Mean metrics by sentiment (5-way) ---")
summary_5 = sent_daily.groupby('classification').agg(
    days=('date','nunique'),
    avg_pnl=('total_pnl','mean'),
    avg_win_rate=('win_rate','mean'),
    avg_trades=('n_trades','mean'),
    avg_size=('avg_size_usd','mean'),
    avg_ls=('ls_ratio','mean'),
    avg_drawdown=('drawdown_proxy','mean'),
).reindex(SENT_ORDER).round(2)
print(summary_5.to_string())

print("\n--- Summary: Mean metrics by binary sentiment ---")
summary_2 = sent_daily[sent_daily['binary']!='Neutral'].groupby('binary').agg(
    days=('date','nunique'),
    avg_pnl=('total_pnl','mean'),
    med_pnl=('total_pnl','median'),
    avg_win_rate=('win_rate','mean'),
    avg_trades=('n_trades','mean'),
    avg_ls=('ls_ratio','mean'),
    avg_drawdown=('drawdown_proxy','mean'),
).round(2)
print(summary_2.to_string())

print("\n--- Segment summary ---")
print("\nBy freq_segment:")
print(daily_seg.groupby(['freq_segment','binary'])['total_pnl'].mean().unstack().round(2))
print("\nBy size_segment:")
print(daily_seg.groupby(['size_segment','binary'])['total_pnl'].mean().unstack().round(2))
print("\nBy winner_segment:")
print(daily_seg.groupby(['winner_segment','binary'])['total_pnl'].mean().unstack().round(2))

# ── Key numbers for write-up ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("KEY NUMBERS")
print("=" * 60)
fear_mask  = sent_daily['binary'] == 'Fear-zone'
greed_mask = sent_daily['binary'] == 'Greed-zone'

print(f"Fear days avg PnL : ${sent_daily[fear_mask]['total_pnl'].mean():,.0f}")
print(f"Greed days avg PnL: ${sent_daily[greed_mask]['total_pnl'].mean():,.0f}")
print(f"Fear  win rate: {sent_daily[fear_mask]['win_rate'].mean():.2%}")
print(f"Greed win rate: {sent_daily[greed_mask]['win_rate'].mean():.2%}")
print(f"Fear  avg trades: {sent_daily[fear_mask]['n_trades'].mean():.1f}")
print(f"Greed avg trades: {sent_daily[greed_mask]['n_trades'].mean():.1f}")
print(f"Fear  L/S ratio: {sent_daily[fear_mask]['ls_ratio'].mean():.3f}")
print(f"Greed L/S ratio: {sent_daily[greed_mask]['ls_ratio'].mean():.3f}")
print(f"Fear  drawdown proxy: ${sent_daily[fear_mask]['drawdown_proxy'].mean():,.0f}")
print(f"Greed drawdown proxy: ${sent_daily[greed_mask]['drawdown_proxy'].mean():,.0f}")
print(f"Fear  avg size: ${sent_daily[fear_mask]['avg_size_usd'].mean():,.0f}")
print(f"Greed avg size: ${sent_daily[greed_mask]['avg_size_usd'].mean():,.0f}")

print("\nAll charts saved to", OUT)
