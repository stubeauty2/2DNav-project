"""Draw the implemented language and spatial memory with dataset-specific retrieval."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    output = Path('docs/figures')
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(16, 8.2))
    ax.set(xlim=(0, 120), ylim=(0, 62))
    ax.axis('off')

    def box(x, y, width, height, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                                   boxstyle='round,pad=0.35,rounding_size=0.6',
                                   facecolor=color, edgecolor='#526474', linewidth=1))
        ax.text(x + 1.3, y + height - 1.6, title, fontsize=11, weight='bold', va='top', color='#183449')
        ax.text(x + 1.3, y + height - 5, body, fontsize=9.5, va='top', linespacing=1.5, color='#263947')

    def arrow(points, color='#526474'):
        if len(points) > 2:
            ax.plot(*zip(*points[:-1]), color=color, linewidth=1.25)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>',
                                    mutation_scale=13, linewidth=1.25, color=color))

    ax.text(2, 59.5, 'Task-conditioned language and spatial memory',
            fontsize=20, weight='bold', color='#183449')
    box(2, 38, 22, 16, 'Public language',
        'Instruction / dialogue turns\nSource turn IDs', '#f1f4f7')
    box(30, 38, 38, 16, 'Source-grounded constraint memory',
        'Exact quote + type + reference frame\nTemporal correction edges\nSource-span and edge-order validation\nRetained / superseded constraint retrieval', '#edf3fc')
    box(2, 15, 22, 17, 'Observed spatial inputs',
        'Delivered RGB views\nCamera-to-world transforms\nValid observation masks\nExecuted trajectory', '#f1f4f7')
    box(30, 15, 38, 17, 'Observed map and candidate memory',
        'North-up RGB mosaic + trajectory\nWorld-space candidate polygons\nView-conditioned review evidence\nHistory-gated spatial retrieval', '#edf6f0')
    box(77, 38, 41, 16, 'AVDN retrieval',
        'Explore / give-up proposal → extract constraints\nRe-decide before executing the proposed action\nLater unresolved rounds → constraint retrieval\nConfirmed target → final bounding box', '#edf3fc')
    box(77, 15, 41, 17, 'SatNav retrieval',
        'History gate → decision map + evidence\nReview ← RGB mosaic + current camera proposal\nLater reviews → temporary alternative proposals\nRoute-conditioned physical STOP controller', '#edf6f0')
    arrow([(24.4, 46), (29.6, 46)])
    arrow([(24.4, 23.5), (29.6, 23.5)])
    arrow([(68.4, 46), (76.6, 46)], '#597aa5')
    arrow([(68.4, 25), (76.6, 25)], '#4d826a')
    arrow([(68.4, 29), (72, 29), (72, 40), (76.6, 40)], '#4d826a')
    arrow([(97.5, 37.5), (97.5, 35), (49, 35), (49, 32.5)], '#4d826a')
    ax.text(87, 35.8, 'Review evidence', fontsize=9.2, color='#4d826a', ha='center')
    arrow([(97.5, 14.5), (97.5, 10), (49, 10), (49, 14.5)], '#4d826a')
    ax.text(73, 7.6, 'Observed views, executed trajectory and review evidence',
            ha='center', fontsize=9.2, color='#4d826a')
    ax.text(2, 3, 'AVDN adaptive_instruction / SatNav history_independent. New calls use Qwen3.7-Flash; shared initialization is frozen.',
            fontsize=9.4, color='#596b79')
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'constraint_spatial_memory.{extension}', dpi=220,
                    facecolor='white', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
