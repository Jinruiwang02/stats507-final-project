"""Plot observed versus predicted event rates for ten later-cohort score groups."""
from matplotlib.patches import Rectangle
import pandas as pd
from .analysis import ROOT, plt


def draw():
    results = ROOT / 'results'
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.75))
    specs = [
        ('boosting', 'Boosting', 'o', '#2b5c8f'),
        ('both', 'Augmented logistic', '^', '#a44a2a'),
    ]

    for idx, (ax, lim, title) in enumerate(zip(
        axes, [24, 5], ['(a) All score deciles', '(b) Low-risk detail (0–5%)']
    )):
        ax.plot([0, lim], [0, lim], linestyle='--', color='0.45', linewidth=0.9,
                label='Perfect calibration', zorder=1)
        for name, label, marker, color in specs:
            data = (pd.read_csv(results / f'later_reliability_{name}.csv') * 100).sort_values('predicted')
            ax.plot(data.predicted, data.observed, label=label, marker=marker, color=color,
                    linewidth=0.95, markersize=4.8, markeredgecolor='white', markeredgewidth=0.4,
                    alpha=0.9, zorder=3)
        if idx == 0:
            ax.add_patch(Rectangle((0, 0), 5, 5, fill=False, linestyle=':',
                                   edgecolor='0.45', linewidth=0.8, zorder=2))
        ax.set_xlim(-0.04 * lim, lim)
        ax.set_ylim(-0.04 * lim, lim)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, linestyle=':', linewidth=0.5, color='0.82', zorder=0)
        ax.set_xlabel('Predicted (%)', fontsize=8.5)
        ax.set_title(title, fontsize=9, pad=6)
        ax.tick_params(labelsize=7.5)

    axes[0].set_ylabel('Observed (%)', fontsize=8.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.52, -0.01), handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.2)

    for ext in ['pdf', 'png']:
        fig.savefig(results / f'figures/later_reliability.{ext}', dpi=300)
    latex_dir = ROOT / 'reports/latex'
    if latex_dir.exists():
        fig.savefig(latex_dir / 'later_reliability.pdf', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    draw()