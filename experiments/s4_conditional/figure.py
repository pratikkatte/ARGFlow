"""Optional plot of the paired CPU runs. Requires Matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
MODELS = [('subtb', 'SubTB', '#304b6c', 'o'),
          ('beta1', 'Conditional  β = 1', '#ad570d', '^'),
          ('conditional', 'Conditional  β = 10', '#00847f', 's')]
PANELS = [
    ('ess_frac', 'Effective sample size', '% of fresh draws   ·   higher is better', 100),
    ('forward_kl_nats', 'Full-history forward KL', 'nats   ·   lower is better', 1),
    ('swap_kl_nats', 'Event-order forward KL', 'nats per pair   ·   lower is better', 1),
    ('first_action_tv', 'First-event error', 'total variation   ·   lower is better', 1),
    ('direct_reference_rmse', 'Direct TMRCA error', 'RMSE in 2Ne units   ·   lower is better', 1),
    ('snis_reference_rmse', 'Weighted TMRCA error', 'RMSE in 2Ne units   ·   lower is better', 1),
]


def plot():
    with (HERE/'per_seed.csv').open() as f:
        data = {(int(r['seed']), r['variant']): r for r in csv.DictReader(f)}
    seeds = sorted(set(k[0] for k in data))
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.7))
    fig.subplots_adjust(left=.065, right=.976, top=.763, bottom=.135, wspace=.275, hspace=.68)
    ink, grey = '#142f44', '#526577'
    fig.text(.036, .935, 'How conditional path matching changed S4 sampling',
             size=21, weight='bold', color=ink)
    fig.text(.037, .891, '2,000 CPU updates per fit    /    batch size 8    /    16,384 fresh histories per fit',
             size=12, color=grey)
    handles = [Line2D([], [], color=c, marker=m, ms=8, lw=0, label=label)
               for _, label, c, m in MODELS]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.985,.924),
               frameon=False, ncol=3, columnspacing=1.2, handletextpad=.3, fontsize=11)
    for ax, (metric, title, units, scale) in zip(axes.flat, PANELS):
        ax.text(0, 1.18, title, transform=ax.transAxes, color=ink, fontsize=14, weight='bold')
        ax.text(0, 1.06, units, transform=ax.transAxes, color=grey, fontsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dde6e9', linewidth=.8)
        ax.axhspan(4.52, 5.5, color='#eef3f6', zorder=-3)
        for index, (model, _, color, marker) in enumerate(MODELS):
            values = [float(data[s, model][metric])*scale for s in seeds]
            x = values + [np.mean(values)]
            ax.scatter(x, np.arange(6)+.19*(index-1), color=color, marker=marker,
                       s=[34]*5+[62], linewidths=.45, edgecolors='white', zorder=3)
        ax.set_ylim(5.56,-.54)
        ax.set_yticks(range(6), [str(s) for s in seeds]+['Mean'])
        ax.get_yticklabels()[-1].set_weight('bold')
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if metric == 'ess_frac':
            ax.set_xlim(left=0)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both', colors=grey, labelsize=10, length=0, pad=6)
    fig.text(.036, .045, 'Rows show matched training seeds. Posterior comparisons use a separate importance-weighted reference on one S4 panel.',
             size=10.5, color=grey)
    fig.savefig(HERE/'s4_comparison.png', dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
