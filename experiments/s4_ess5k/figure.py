"""Plot fit dispersion and learning curves for the 5k S4 comparison."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = [
    ('subtb', 'SubTB', '#263e62', 'o'),
    ('conditional', 'Conditional', '#ce721c', 's'),
    ('ess', '+ full paths', '#00746e', 'D'),
    ('prefix', '+ prefixes', '#8854a3', '^'),
    ('rolling', '+ rolling scale', '#af3447', 'v'),
]


def rows(filename):
    with (HERE/filename).open() as f:
        return list(csv.DictReader(f))


def plot():
    fits = {(int(r['seed']), r['variant']): r for r in rows('per_seed.csv')}
    seeds = sorted({s for s, _ in fits})
    curve = rows('learning.csv')
    ink, grey = '#152e43', '#516578'
    fig, axes = plt.subplots(2, 2, figsize=(13.7, 9.3))
    fig.subplots_adjust(left=.083, right=.965, top=.748, bottom=.136, wspace=.206, hspace=.69)
    fig.text(.043, .937, 'S4   /   Sampling efficiency and posterior accuracy',
             size=21, weight='bold', color=ink)
    fig.text(.044, .891, '5,000 updates per fit    •    batch size 8    •    5 training seeds    •    32,768 fresh histories per fit',
             size=12, color=grey)
    handles = [Line2D([], [], marker=m, ms=8, lw=0, color=c, label=label)
               for _, label, c, m in MODELS]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.98,.882), frameon=False,
               ncol=5, columnspacing=1.3, handletextpad=.1, fontsize=11)
    panels = [('ess_frac','Effective sample size', 'Share of all fresh draws   ·   higher is better',100),
              ('forward_kl_nats','Full-history forward KL','Nats on the common reference   ·   lower is better', 1),
              ('direct_reference_rmse','Direct TMRCA error','Posterior mean RMSE in 2Ne units   ·   lower is better',1),
              ('curve','Learning over 5,000 updates','Mean forward KL on 512 fixed histories   ·   lower is better', 1)]
    for ax,(metric, title, units, factor) in zip(axes.flat, panels):
        ax.text(0, 1.18, title, transform=ax.transAxes, color=ink, fontsize=14, weight='bold')
        ax.text(0, 1.06, units, transform=ax.transAxes, color=grey, fontsize=10.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both', length=0, labelsize=10, pad=6, colors=grey)
        ax.set_axisbelow(True)
        if metric == 'curve':
            steps = sorted({int(r['step']) for r in curve})
            for arm,_,color,marker in MODELS:
                y = [np.mean([float(r['forward_kl_nats']) for r in curve
                              if r['variant']==arm and int(r['step'])==t]) for t in steps]
                ax.plot(steps, y, color=color, marker=marker, lw=1.7, ms=5)
            ax.set_xticks(steps, [f'{s:,}' for s in steps])
            ax.grid(axis='y', color='#dde6eb')
            continue
        ax.axhspan(len(seeds)-.47, len(seeds)+.5, color='#edf3f6', zorder=-1)
        for i, (arm,_,color,marker) in enumerate(MODELS):
            values = [factor*float(fits[s,arm][metric]) for s in seeds]
            x = [*values, np.mean(values)]
            ax.scatter(x, np.arange(len(seeds)+1)+.167*(i-2), color=color, marker=marker,
                       s=[32]*len(seeds)+[62], linewidths=.45, edgecolors='white', zorder=3)
        ax.set_ylim(len(seeds)+.53,-.53)
        ax.set_yticks(range(len(seeds)+1), [f'Seed {s}' for s in seeds]+['Mean'])
        ax.get_yticklabels()[-1].set_weight('bold')
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis='x', color='#dde6eb')
        if metric=='ess_frac':
            ax.set_xlim(left=0)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    fig.text(.044,.047,'The three new losses extend ConditionalSubTB. The posterior reference is an importance-weighted estimate for one S4 panel.',
             color=grey,fontsize=10.5)
    fig.savefig(HERE/'s4_ess.png', dpi=155, facecolor='white')
    plt.close(fig)


def plot_tail():
    """Show the diagnostic loss components separately from actual training metrics."""
    data = {r['tail']:r for r in rows('fresh_gradients_mean.csv') if r['variant']=='all'}
    total = int(data['highest']['fits'])
    fig, axes = plt.subplots(1, 2, figsize=(13.7, 5.65), gridspec_kw={'width_ratios':[.96,1.18]})
    fig.subplots_adjust(left=.144, right=.962, top=.654, bottom=.225, wspace=.66)
    ink, grey = '#152e43', '#516578'
    fig.text(.038, .909, 'How much influence do the highest-weight histories have?',
             size=19.5, weight='bold', color=ink)
    fig.text(.039, .834, f'{total} frozen policies    /    3,840 fresh histories each    /    top and bottom 39 histories per fit',
             size=11.75, color=grey)
    fig.legend(handles=[Line2D([], [], marker='s', ms=9, lw=0, color=col, label=lbl)
                      for lbl, col in [('Highest 1%', '#00746e'), ('Lowest 1%', '#ce721c')]],
               loc='upper right', bbox_to_anchor=(.965,.889), ncol=2, frameon=False,
               handletextpad=.35, fontsize=11)
    tables = [('Share of total', [('Squared weights','squared_weight_share'),
                                  ('SubTB loss','subtb_loss_share')]),
              ('Share of group gradient norms', [('SubTB','subtb_norm_share'),
                            ('Six-draw ESS','ess6_norm_share'), ('With prefixes','prefix6_norm_share'),
                            ('Rolling scale','rolling_norm_share'), ('Pooled¹','pooled_norm_share')])]
    for ax,(title,keys) in zip(axes,tables):
        ax.set_title(title, loc='left', pad=14, size=13, color=ink, weight='bold')
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(colors=grey, labelsize=10.5, length=0, pad=6)
        ax.grid(axis='x', color='#dde6eb',lw=.7)
        ax.set_xlim(0,116)
        ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
        ax.set_ylim(len(keys)-.5,-.5)
        ax.set_yticks(range(len(keys)),[label for label,_ in keys])
        for j,(tail,color) in enumerate([('highest','#00746e'),('lowest','#ce721c')]):
            values = [100*float(data[tail][key]) for _,key in keys]
            y = np.arange(len(keys)) + (.315 if len(keys)==5 else .25)*(j-.5)
            ax.barh(y,values,height=(.26 if len(keys)==5 else .21),color=color)
            for yi,v in zip(y,values):
                ax.text(v+1.5,yi,'<0.1%' if v<.05 else f'{v:.1f}%',va='center',color=ink,fontsize=9.7)
    fig.text(.039,.077,'Each gradient is measured on the policy heads before clipping. The three group norms include the middle 98%.',
             color=grey,fontsize=10.5)
    fig.text(.039,.034,'¹ Pooled uses all 3,840 draws for normalization as a diagnostic. Training used batches of eight with six fresh draws after warmup.',
             color=grey,fontsize=10.5)
    fig.savefig(HERE/'s4_tail.png', dpi=155, facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot()
    plot_tail()
