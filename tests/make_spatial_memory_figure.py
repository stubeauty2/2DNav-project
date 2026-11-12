"""Render the implemented experimental memory architecture for inspection."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    output = Path('out/evidence_memory_development/figures')
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set(xlim=(0, 100), ylim=(0, 58))
    ax.axis('off')

    def box(x, y, width, height, title, lines, color='#edf3fa'):
        patch = FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0.35,rounding_size=0.7',
                               facecolor=color, edgecolor='#566777', linewidth=1.1)
        ax.add_patch(patch)
        ax.text(x+1.2, y+height-2, title, fontsize=11, weight='bold', va='top', color='#16324a')
        ax.text(x+1.2, y+height-5, lines, fontsize=9.3, va='top', linespacing=1.5, color='#25384a')

    def arrow(start, end, color='#566777'):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=13,
                                    linewidth=1.4, color=color))

    ax.text(2, 56, 'Spatial memory with grounded alternatives', fontsize=19, weight='bold', color='#16324a')
    ax.text(2, 53, 'Implemented experimental architecture · effectiveness under evaluation',
            fontsize=10, color='#637281')
    box(2, 33, 17, 17, 'Observed inputs',
        'Delivered RGB views\nCamera transforms\nValid-pixel masks\nExecuted trajectory')
    box(24, 38, 39, 12, 'Observed visual map',
        'North-up RGB mosaic with unknown areas masked\nTrajectory and conditional candidate-state overlays')
    box(24, 19, 39, 15, 'Candidate entities and alternative relations',
        'World polygons · target / phase · source observations\nReview evidence with conditional rejection validity\nDirected source-candidate → alternative links\nUnverified alternatives have zero confirmation support', '#edf6f1')
    box(70, 37, 28, 13, 'Navigation decision',
        'Instruction + current camera views\nMap + candidate projections + recent relations\nSelect candidate, tool or exploration action')
    box(70, 19, 28, 13, 'Visual review',
        'Inspect current proposal in camera views\nConfirm / reject / uncertain\nUp to two localized alternatives', '#fff3e7')
    box(24, 2, 39, 12, 'Validate and write alternative hypotheses',
        'Camera-view coordinates → world polygons\nFilter invalid regions and duplicate source candidates\nRetain distinguishing reason and observation provenance', '#edf6f1')
    box(70, 2, 28, 12, 'Existing dataset controllers',
        'AVDN   confirmed target localization\nSatNav   route-conditioned physical STOP\nExploration continues through the same controllers', '#f2f0f7')
    arrow((19.4, 44), (23.6, 44))
    arrow((43.5, 34.4), (43.5, 37.6))
    arrow((63.4, 44), (69.6, 44))
    arrow((63.4, 29), (67, 29))
    ax.plot([67, 67], [29, 40], color='#566777', linewidth=1.4)
    arrow((67, 40), (69.6, 40))
    arrow((84, 36.6), (84, 32.4))
    ax.text(85, 34.5, 'proposal', fontsize=8.5, color='#566777')
    arrow((84, 18.6), (84, 14.4))
    ax.text(85, 16.5, 'confirm', fontsize=8.5, color='#566777')
    ax.plot([69.6, 66, 66], [22, 22, 8], color='#b2783b', linewidth=1.4)
    arrow((66, 8), (63.4, 8), '#b2783b')
    ax.text(65, 16.5, 'reject / uncertain', fontsize=8.3, color='#95602c', ha='right')
    arrow((43.5, 14.4), (43.5, 18.6), '#41846a')
    ax.text(2, 26, 'Ablations', fontsize=11, weight='bold', color='#16324a')
    ax.text(2, 23, 'visual\nRGB map only\n\nvisual_evidence\nConditional review evidence\n\nalternatives_no_write\nSame review protocol\nSpatial write disabled',
            fontsize=9.2, va='top', linespacing=1.4, color='#445566')
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.98)
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / ('grounded_alternatives_prototype.' + extension), dpi=220,
                    facecolor='white', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
