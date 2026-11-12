"""Draw review-conditioned spatial memory and the evaluated dataset adaptations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    output = Path('docs/figures')
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.set(xlim=(0, 140), ylim=(0, 62))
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

    ax.text(2, 59.5, 'Review-conditioned spatial evidence memory',
            fontsize=20, weight='bold', color='#183449')
    box(2, 38, 22, 16, 'Delivered observations',
        'RGB + valid masks\nCamera-to-world transforms\nExecuted trajectory', '#f1f4f7')
    box(30, 38, 35, 16, 'Observed map',
        'North-up RGB mosaic\nTrajectory + current camera footprint\nUnknown regions remain masked\nRead-only memory image', '#edf6f0')
    box(2, 15, 22, 17, 'Candidate reviews',
        'World-space candidate box\nTarget and task phase\nReview verdict + reason\nSource observation footprint', '#f1f4f7')
    box(30, 15, 35, 17, 'Spatial evidence memory',
        'Same-target geometric association\nObservation-overlap evidence groups\nView-conditioned rejection validity\nSupported / conflicting / reobserve states', '#edf6f0')
    box(72, 25, 25, 22, 'Conditional retrieval',
        'Final-target review\nreject / uncertain\n→ enable memory reading\n\nTask + phase + current pose\n→ retrieve up to six entities', '#fff4df')
    box(104, 38, 34, 16, 'AVDN adaptation',
        'Decision and review\n← map + candidate evidence\nCurrent-camera proposal and refinement\nConfirmed target → final bounding box', '#edf3fc')
    box(104, 15, 34, 17, 'SatNav adaptation',
        'Decision ← map + candidate evidence\nReview ← RGB map + camera proposal\nTemporary alternative proposals\nExisting route-conditioned STOP', '#edf3fc')
    arrow([(24.4, 46), (29.6, 46)])
    arrow([(24.4, 23.5), (29.6, 23.5)])
    arrow([(65.4, 46), (68.5, 46), (68.5, 42), (71.6, 42)], '#4d826a')
    arrow([(65.4, 23.5), (68.5, 23.5), (68.5, 29), (71.6, 29)], '#4d826a')
    arrow([(97.4, 42), (100.5, 42), (100.5, 46), (103.6, 46)], '#597aa5')
    arrow([(97.4, 29), (100.5, 29), (100.5, 23.5), (103.6, 23.5)], '#597aa5')
    arrow([(138.4, 46), (139.5, 46), (139.5, 9), (120, 9)], '#4d826a')
    arrow([(120, 14.5), (120, 9), (13, 9), (13, 14.5)], '#4d826a')
    ax.text(70, 6.6, 'Subsequent candidate reviews update spatial evidence for both datasets',
            ha='center', fontsize=9.2, color='#4d826a')
    ax.text(2, 2, 'New model calls use Qwen3.7-Flash. Shared initialization is frozen across each paired comparison.',
            fontsize=9.4, color='#596b79')
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'constraint_spatial_memory.{extension}', dpi=220,
                    facecolor='white', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
