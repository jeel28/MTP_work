"""Figures for the IEEE paper (writes paper/figs/*.pdf and *.png)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / 'figs'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8})

BLUE, TEAL, GREY, ORANGE, GREEN = '#dbe7f3', '#d8eeee', '#eeeeee', '#fbe7c6', '#dcefdc'


def box(ax, x, y, w, h, text, fc, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.015',
                                fc=fc, ec='#444444', lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', linespacing=1.15)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333'))


def pipeline():
    fig, ax = plt.subplots(figsize=(7.1, 2.35))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.005, 0.965, '(a) Distillation with a cached teacher', fontsize=8, fontweight='bold', va='top')
    box(ax, 0.00, 0.60, 0.09, 0.22, 'Training\nimage', BLUE)
    box(ax, 0.12, 0.60, 0.20, 0.22, 'Student CNN\n(MobileNetV3-S or\nEfficientNet-B0) + MLP', TEAL, fs=6.8)
    box(ax, 0.35, 0.60, 0.11, 0.22, 'student\nembedding $s$', GREY, fs=6.8)
    arrow(ax, 0.09, 0.71, 0.12, 0.71)
    arrow(ax, 0.32, 0.71, 0.35, 0.71)
    box(ax, 0.495, 0.80, 0.305, 0.12, r'$\mathcal{L}_{cos}$: match CLIP image embedding', GREEN, fs=6.3)
    box(ax, 0.495, 0.655, 0.305, 0.12, r'$\mathcal{L}_{con}$: InfoNCE against CLIP captions', GREEN, fs=6.3)
    box(ax, 0.495, 0.51, 0.305, 0.12, r'$\mathcal{L}_{sim}$: match similarity distribution', GREEN, fs=6.3)
    for yy in (0.86, 0.715, 0.57):
        arrow(ax, 0.46, 0.71, 0.495, yy)
    box(ax, 0.83, 0.54, 0.17, 0.34, 'Frozen CLIP\nViT-B/32, run once;\nimage + caption\nembeddings cached', ORANGE, fs=6.5)
    arrow(ax, 0.83, 0.71, 0.80, 0.71)

    ax.text(0.005, 0.43, '(b) Cascade retrieval (text-to-image)', fontsize=8, fontweight='bold', va='top')
    box(ax, 0.01, 0.06, 0.12, 0.24, 'Text query\n(CLIP text\ntower)', ORANGE)
    box(ax, 0.17, 0.06, 0.22, 0.24, 'Student scores all\n$N$ gallery images\n(0.11 GFLOPs / image)', TEAL)
    box(ax, 0.43, 0.06, 0.13, 0.24, 'keep\ntop-$K$', GREY)
    box(ax, 0.60, 0.06, 0.20, 0.24, 'CLIP image tower\nre-scores only $K$\n(8.73 GFLOPs / image)', BLUE)
    box(ax, 0.84, 0.06, 0.15, 0.24, 'Final ranking\n(CLIP scores)', GREEN)
    for x0, x1 in ((0.13, 0.17), (0.39, 0.43), (0.56, 0.60), (0.80, 0.84)):
        arrow(ax, x0, 0.18, x1, 0.18)
    fig.savefig(OUT / 'fig_pipeline.pdf', bbox_inches='tight')
    fig.savefig(OUT / 'fig_pipeline.png', dpi=200, bbox_inches='tight')


def transfer():
    sizes = [5, 10, 20]
    coco = {'i2t': [42, 50, 59], 't2i': [48, 58, 66]}
    flk = {'i2t': [22, 27, 34], 't2i': [26, 32, 36]}
    mix = {'i2t': {10: (52, 32), 20: (59, 38)}, 't2i': {10: (58, 34), 20: (64, 39)}}
    tiny = {'i2t': (86, 79), 't2i': (85, 72)}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
    for ax, k in zip(axes, ('i2t', 't2i')):
        ax.plot(sizes, coco[k], 'o-', color='#2a6db0', ms=3, lw=1, label='COCO (in-domain)')
        ax.plot(sizes, flk[k], 's-', color='#d9772b', ms=3, lw=1, label='Flickr30k (transfer)')
        for n, (c, f) in mix[k].items():
            ax.plot(n, c, 'o', mfc='none', mec='#2a6db0', ms=5, mew=0.9)
            ax.plot(n, f, 's', mfc='none', mec='#d9772b', ms=5, mew=0.9)
        ax.axhline(tiny[k][1], color='#d9772b', ls=':', lw=0.8)
        ax.text(20, tiny[k][1] + 1.5, 'TinyCLIP (Flickr30k)', fontsize=5.6, color='#d9772b', ha='right')
        ax.set_xscale('log', base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels(['5K', '10K', '20K'])
        ax.set_xlabel('COCO training images', fontsize=7)
        ax.set_title(f'{k} R@1', fontsize=7.5)
        ax.grid(alpha=0.3, lw=0.5)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel('% of CLIP R@1 retained', fontsize=7)
    axes[0].set_ylim(15, 90)
    axes[0].legend(fontsize=5.4, loc='upper left', bbox_to_anchor=(0.0, 0.86), frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / 'fig_transfer.pdf', bbox_inches='tight')
    fig.savefig(OUT / 'fig_transfer.png', dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    pipeline()
    transfer()
    print('wrote', sorted(p.name for p in OUT.iterdir()))
