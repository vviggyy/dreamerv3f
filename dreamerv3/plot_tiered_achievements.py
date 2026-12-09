"""Standalone clean figure: per-achievement unlock rate colored by Crafter
tech-tree tier. Reuses plot_training.plot_achievement_rates_tiered so it stays
in sync with the pipeline panel. Built for dropping into a presentation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import plot_training as pt
import plot_presentable as pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logdir', required=True, help='training run dir (has metrics.jsonl)')
    ap.add_argument('--save', default=None, help='output path (default <logdir>/plots/tiered_achievements.<fmt>)')
    ap.add_argument('--smooth', type=int, default=50)
    ap.add_argument('--fmt', default='png', choices=['png', 'svg', 'pdf'])
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--figsize', default=None, help='W,H inches (default 8,6; poster 12,9)')
    ap.add_argument('--poster', action='store_true',
                    help='Tier-2 poster styling: big bold type, endpoint ticks, '
                         'no grid, heavier strokes; saves vector svg+pdf.')
    args = ap.parse_args()

    if args.poster:
        pp.apply_presentable_style(poster=True, small_figsize=False, prop_cycle=False)

    logdir = Path(args.logdir)
    records = pt.load_jsonl(logdir / 'metrics.jsonl')
    print(f'Loaded {len(records)} metric records from {logdir/"metrics.jsonl"}')

    if args.figsize:
        w, h = (float(x) for x in args.figsize.split(','))
    else:
        w, h = (12.0, 9.0) if args.poster else (8.0, 6.0)
    fig, ax = plt.subplots(figsize=(w, h))
    pt.plot_achievement_rates_tiered(ax, records, args.smooth, poster=args.poster)
    fig.tight_layout()

    if args.save:
        stem = Path(args.save)
    else:
        suffix = '_poster' if args.poster else ''
        stem = logdir / 'plots' / f'tiered_achievements{suffix}'
    stem.parent.mkdir(parents=True, exist_ok=True)
    if args.poster:
        written = pp.save(fig, stem, exts=('svg', 'pdf', 'png'), dpi=args.dpi)
        for o in written:
            print(f'Saved {o}')
    else:
        out = Path(str(stem) if str(stem).endswith(('.png', '.svg', '.pdf'))
                   else f'{stem}.{args.fmt}')
        fig.savefig(out, dpi=args.dpi, bbox_inches='tight')
        print(f'Saved {out}')


if __name__ == '__main__':
    main()
