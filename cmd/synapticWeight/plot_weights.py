#!/usr/bin/env python3
"""
plot_weights.py - Generate synaptic weight figures for soliton SNN article.

Input files (in ./data/):
    outputWeight.csv        - converged weight profile of neuron (150,50)
    synapticWeightEvolution.csv - weight evolution over time for neuron (150,50)

Output files (in ./images/):
    fig_weight_profile.png / .pdf
    fig_weight_evolution.png / .pdf
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Directories ──────────────────────────────────────────────────────────────
DATA_DIR   = "data"
IMAGE_DIR  = "images"
os.makedirs(IMAGE_DIR, exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':        'serif',
    'font.size':          11,
    'axes.titlesize':     12,
    'axes.labelsize':     11,
    'legend.fontsize':    10,
    'xtick.labelsize':    10,
    'ytick.labelsize':    10,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'figure.dpi':         150,
})

def save(fig, name):
    """Save figure as both PNG and PDF in IMAGE_DIR."""
    for ext in ('png', 'pdf'):
        path = os.path.join(IMAGE_DIR, f"{name}.{ext}")
        fig.savefig(path, bbox_inches='tight')
        print(f"Saved: {path}")

# ── Figure 1: Converged weight profile ───────────────────────────────────────
df1 = pd.read_csv(os.path.join(DATA_DIR, 'outputWeight.csv'))
df1.columns = [c.strip() for c in df1.columns]

CENTER_X = 150
df1['dx'] = df1['x'] - CENTER_X

# Replace 0.0 with NaN: no connection -> not plotted
df1_plot = df1.copy()
for col in ['ee', 'ei', 'ie']:
    df1_plot[col] = df1_plot[col].replace(0.0, np.nan)

fig1, ax1 = plt.subplots(figsize=(7, 4.5))

ax1.plot(df1_plot['dx'], df1_plot['ee'], 'o-',  color='#2166ac',
         linewidth=1.5, markersize=5, label=r'E$\rightarrow$E')
ax1.plot(df1_plot['dx'], df1_plot['ei'], 's--', color='#d73027',
         linewidth=1.5, markersize=5, label=r'E$\rightarrow$I')
ax1.plot(df1_plot['dx'], df1_plot['ie'], '^:',  color='#4dac26',
         linewidth=1.5, markersize=5, label=r'I$\rightarrow$E')

# Annotate last non-NaN value of each series above the point
for col, color in [('ee', '#2166ac'), ('ei', '#d73027'), ('ie', '#4dac26')]:
    series = df1_plot[['dx', col]].dropna()
    if series.empty:
        continue
    last = series.iloc[-1]
    ax1.annotate(f'{last[col]:.3f}',
                 xy=(last['dx'], last[col]),
                 xytext=(last['dx'], last[col] / 1.6),
                 fontsize=8, color=color, ha='center',
                 arrowprops=dict(arrowstyle='-', color=color,
                                 linewidth=0.7, alpha=0.6))

# Initial weight reference lines
ax1.axhline(0.5,  color='#2166ac', linewidth=0.8, linestyle=':', alpha=0.4)
ax1.axhline(10.0, color='#4dac26', linewidth=0.8, linestyle=':', alpha=0.4)

# Autapse marker
ax1.axvline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
ax1.annotate('autapse', xy=(0.2, 0.25), fontsize=8, color='gray', alpha=0.8)

ax1.set_yscale('log')
ax1.set_xlabel(r'Relative position $\Delta x$ (grid units)')
ax1.set_ylabel('Synaptic weight (log scale)')
ax1.set_title('Converged synaptic weight profile\n'
              'Neuron (150, 50) — single-source stimulation, $t = 10{,}000$')
ax1.legend(loc='upper left')
ax1.set_xticks(range(-9, 10, 1))
ax1.xaxis.set_minor_locator(ticker.NullLocator())
ax1.grid(axis='y', alpha=0.2)

plt.tight_layout()
save(fig1, 'fig_weight_profile')
plt.close(fig1)

# ── Figure 2: Weight evolution over time ─────────────────────────────────────
df2 = pd.read_csv(os.path.join(DATA_DIR, 'synapticWeightEvolution.csv'))
df2.columns = [c.strip().rstrip(':') for c in df2.columns]

fig2, ax2 = plt.subplots(figsize=(8, 4.5))

ax2.plot(df2['t'], df2['ee'], color='#2166ac', linewidth=1.5,
         label=r'E$\rightarrow$E')
ax2.plot(df2['t'], df2['ei'], color='#d73027', linewidth=1.5,
         linestyle='--', label=r'E$\rightarrow$I')
ax2.plot(df2['t'], df2['ie'], color='#4dac26', linewidth=1.5,
         linestyle=':', label=r'I$\rightarrow$E')

# Initial weight reference lines
ax2.axhline(0.5,  color='#2166ac', linewidth=0.6, linestyle=':', alpha=0.4)
ax2.axhline(10.0, color='#4dac26', linewidth=0.6, linestyle=':', alpha=0.4)

# Convergence vertical line
CONV_T = 5000
ax2.axvline(CONV_T, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
ax2.annotate(f'convergence\n$t \\approx {CONV_T:,}$',
             xy=(CONV_T + 100, 0.08), fontsize=9, color='gray')

# Convergence value annotations at right edge
t_max = df2['t'].max()
for col, color in [
    ('ee', '#2166ac'),
    ('ei', '#d73027'),
    ('ie', '#4dac26'),
]:
    val = df2[col].iloc[-1]
    ax2.annotate(f'{val:.3f}',
                 xy=(t_max, val),
                 xytext=(t_max + 150, val),
                 fontsize=9, color=color,
                 va='center',
                 arrowprops=dict(arrowstyle='-', color=color,
                                 linewidth=0.8, alpha=0.6))

ax2.set_yscale('log')
ax2.set_xlabel('Time step $t$')
ax2.set_ylabel('Synaptic weight (log scale)')
ax2.set_title('Synaptic weight convergence under WSTDP\n'
              'Neuron (150, 50) — single-source stimulation')
ax2.legend(loc='center right')
ax2.grid(axis='both', alpha=0.2)

plt.tight_layout()
save(fig2, 'fig_weight_evolution')
plt.close(fig2)

# ── Figure 3: Threshold profile along y=50 ───────────────────────────────────
df3 = pd.read_csv(os.path.join(DATA_DIR, 'thresholds.csv'))
df3.columns = [c.strip() for c in df3.columns]

THETA_MIN  = 0.05
THETA_MAX  = 0.50
THETA_MEAN = (THETA_MIN + THETA_MAX) / 2  # 0.275

fig3, ax3 = plt.subplots(figsize=(9, 4.5))

ax3.plot(df3['x'], df3['excThresh'], '-',  color='#2166ac', linewidth=1.2,
         label='Excitatory threshold')
ax3.plot(df3['x'], df3['inhThresh'], '--', color='#d73027', linewidth=1.2,
         label='Inhibitory threshold')

# Reference lines
ax3.axhline(THETA_MEAN, color='gray', linewidth=0.9, linestyle=':',
            label=f'Expected convergence $\\theta_{{mean}}={THETA_MEAN}$')
ax3.axhline(THETA_MIN,  color='black', linewidth=0.7, linestyle='--', alpha=0.3,
            label=f'$\\theta_{{min}}={THETA_MIN}$')
ax3.axhline(THETA_MAX,  color='black', linewidth=0.7, linestyle='--', alpha=0.3,
            label=f'$\\theta_{{max}}={THETA_MAX}$')

# Annotate stimulation center
ax3.axvline(100, color='orange', linewidth=0.9, linestyle='--', alpha=0.7)
ax3.annotate('stimulation\ncenter $x=100$',
             xy=(100, 0.44), xytext=(108, 0.44),
             fontsize=8, color='darkorange',
             arrowprops=dict(arrowstyle='->', color='darkorange',
                             linewidth=0.8))

ax3.set_xlabel('Neuron position $x$ (grid units, $y=50$)')
ax3.set_ylabel('Firing threshold $\\theta$')
ax3.set_title('Adaptive threshold profile along $y=50$\n'
              'after $t=10{,}000$ steps, single-source stimulation')
ax3.legend(loc='lower right', fontsize=9)
ax3.set_ylim(0.0, 0.58)
ax3.grid(axis='y', alpha=0.2)

plt.tight_layout()
save(fig3, 'fig_threshold_profile')
plt.close(fig3)
print("Done.")