"""HD-conditioned place fields: does a unit's place field depend on which way the
agent is FACING? Separates place coding from view coding.

For every unit we build its place field four times, once per facing direction
(E, N, W, S; Crafter's y axis points DOWN so N = (0, -1)), and compare each
direction's field to the field built from the OTHER three directions
(leave-one-out reference, so the comparison never shares samples).

Three outcomes, three statistics (per unit):
  * PLACE (HD-invariant) -- same field whatever the facing.
        r0     = mean over directions of the gain-invariant correlation between
                 the direction map and its reference at zero shift, over tiles
                 both visited. High r0 = the field ignores facing.
  * VIEW (field shifts with facing) -- the unit responds to something it SEES.
        With an egocentric view (the window extends ahead of the agent) a unit
        tuned to a landmark fires when the agent stands BEHIND it, looking at
        it, so its field moves opposite to the facing direction. We search the
        best 2-D translation s_d (|dx|,|dy| <= --max_shift) aligning direction
        d's map to its reference and project it on the facing unit vector:
        shift_fwd = mean_d s_d . u_d   (tiles). Sign convention: positive = the
        direction-d field lies BEHIND the agent relative to the reference (the
        expected view-cell signature in ego nets, since the
        reference averages the other facings: s ~ +4/3 k u_d for a view
        offset k). r_best = correlation after the best shift; r_best >> r0 with
        a consistent shift_fwd = a translated (view) field, not a new one.
        With an allocentric (centered) view the prediction is shift ~ 0 even
        for view-driven units, so the ego/allo contrast is the control.
  * REMAP -- the field changes shape with facing beyond any translation (low
        r0 AND low r_best). HD-gated gain (same field, scaled per direction) is
        reported separately as dir_mod, from tile-matched direction means, and
        does NOT lower r0 (the correlation is gain-invariant).

Significance: splitting by facing always lowers map correlations through
sampling noise, so each statistic is compared with a WITHIN-TILE label shuffle
(facing labels permuted among visits to the same tile -- keeps occupancy and the
HD x position coupling, breaks the facing <-> activity link; same null as
hd_tuning.py). For each place unit:
    p_remap = P(null r0 <= real r0)               (one-sided: field less similar)
    p_shift = P(|null shift_fwd| >= |real|)       (two-sided, sign reported)
Classes (alpha --alpha): shifted (p_shift < alpha), remapped (p_remap < alpha
and not shifted), invariant (neither).

Place units = split-half spatial EV >= --ev_thresh (maps from even episodes
predict odd-episode activity and vice versa; computed here for every layer, so
encoder layers work without a tuning_results.pkl). Maps are smoothed with a
NaN-aware Gaussian (--sigma tiles) before correlating; only tiles with >=
--min_visits visits in the given direction (and in its reference) count.

Usage:
  MPLBACKEND=Agg python dreamerv3/hd_place_fields.py \\
      --data ./logdir/my_run/trajectories --save ./logdir/my_run/hd_place_fields
  # replot:
  python dreamerv3/hd_place_fields.py --from_pkl .../hd_place_fields_results.pkl
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_presentable as pp  # noqa: E402
from hd_tuning import (DIR_NAMES, DIR_VECS, DIR_COLORS, facing_to_dir, load,  # noqa: E402
                       position_shuffle_labels, _area, _safe)

U = np.asarray(DIR_VECS, float)                 # (4, 2) facing unit vectors (x, y)
CLASSES = ['invariant', 'shifted', 'remapped']
CLASS_COLORS = {'invariant': '#0072B2', 'shifted': '#D55E00',
                'remapped': '#CC79A7', 'non-place': '0.85'}


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------
def _dir_sums(X, d, tile, nbins):
    """Per-direction sum (4, nbins, D) and count (4, nbins), one sparse matmul."""
    ok = d >= 0
    rows = d[ok] * nbins + tile[ok]
    A = sparse.csr_matrix((np.ones(ok.sum(), np.float32), (rows, np.flatnonzero(ok))),
                          shape=(4 * nbins, len(d)))
    S = np.asarray(A @ X, np.float32).reshape(4, nbins, X.shape[1])
    C = np.bincount(rows, minlength=4 * nbins).reshape(4, nbins).astype(np.float32)
    return S, C


def _smooth_maps(S, C, area, sigma, min_visits):
    """S (nbins, D), C (nbins,) -> smoothed mean map (A0, A1, D) and validity
    mask (A0, A1). NaN-aware: smooth(sum) / smooth(count); valid = raw count >=
    min_visits so smoothing never invents coverage."""
    A0, A1 = area
    S = S.reshape(A0, A1, -1); C = C.reshape(A0, A1)
    if sigma > 0:
        gS = gaussian_filter(S, sigma=(sigma, sigma, 0), mode='constant')
        gC = gaussian_filter(C, sigma=sigma, mode='constant')
    else:
        gS, gC = S, C
    V = C >= min_visits
    M = np.where(V[..., None], gS / np.maximum(gC, 1e-6)[..., None], np.nan)
    return M.astype(np.float32), V


def _slices(s, n):
    """index slices (a for map at x, b for map at x+s) along one axis."""
    return (slice(0, n - s), slice(s, n)) if s >= 0 else (slice(-s, n), slice(0, n + s))


def _corr(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.where(den > 0, (a * b).sum(0) / np.maximum(den, 1e-12), np.nan)


SHIFTS_CACHE = {}


def _shifts(R):
    if R not in SHIFTS_CACHE:
        g = np.arange(-R, R + 1)
        SHIFTS_CACHE[R] = np.array([(x, y) for x in g for y in g])
    return SHIFTS_CACHE[R]


def direction_stats(X, d, tile, area, sigma, min_visits, R, min_bins):
    """Core: per unit, per direction -> r0 (4, D), r_best (4, D), shift (4, D, 2),
    plus tile-matched direction means (4, D). NaN where a direction lacks
    min_bins co-visited tiles."""
    A0, A1 = area
    nbins = A0 * A1
    S, C = _dir_sums(X, d, tile, nbins)
    Sall, Call = S.sum(0), C.sum(0)
    D = X.shape[1]
    shifts = _shifts(R)
    r0 = np.full((4, D), np.nan, np.float32)
    rb = np.full((4, D), np.nan, np.float32)
    sh = np.full((4, D, 2), np.nan, np.float32)
    for k in range(4):
        Md, Vd = _smooth_maps(S[k], C[k], area, sigma, min_visits)
        Mr, Vr = _smooth_maps(Sall - S[k], Call - C[k], area, sigma, min_visits)
        best = np.full(D, -np.inf, np.float32)
        bs = np.zeros((D, 2), np.float32)
        for sx, sy in shifts:
            ax, bx = _slices(sx, A0); ay, by = _slices(sy, A1)
            m = Vd[ax, ay] & Vr[bx, by]
            if m.sum() < min_bins:
                continue
            c = _corr(Md[ax, ay][m], Mr[bx, by][m])
            if sx == 0 and sy == 0:
                r0[k] = c
            c = np.nan_to_num(c, nan=-np.inf)
            upd = c > best
            best[upd] = c[upd]; bs[upd] = (sx, sy)
        fin = np.isfinite(best)
        rb[k, fin] = best[fin]; sh[k, fin] = bs[fin]
    # tile-matched direction means: tiles visited >= min_visits in ALL 4 facings
    common = (C >= min_visits).all(0)
    if common.sum() >= min_bins:
        dm = (S[:, common] / C[:, common, None]).mean(1)          # (4, D)
    else:
        dm = np.full((4, D), np.nan, np.float32)
    return r0, rb, sh, dm, int(common.sum())


def summarize(r0, rb, sh):
    """Per-unit summaries over directions."""
    fwd = (sh * U[:, None, :]).sum(-1)                           # (4, D) s_d . u_d
    lat = (sh * U[:, None, ::-1] * np.array([1, -1])).sum(-1)     # perpendicular
    with np.errstate(all='ignore'):
        return dict(r0=np.nanmean(r0, 0), r_best=np.nanmean(rb, 0),
                    shift_fwd=np.nanmean(fwd, 0), shift_lat=np.nanmean(lat, 0),
                    shift_mag=np.nanmean(np.linalg.norm(sh, axis=-1), 0))


def split_half_ev(X, tile, groups, nbins):
    """EV of the spatial map: maps from even episodes predict odd-episode
    activity and vice versa (averaged). Cross-validated, so no in-sample
    inflation at fine binning."""
    even = (groups % 2) == 0
    evs = []
    for tr, te in ((even, ~even), (~even, even)):
        A = sparse.csr_matrix((np.ones(tr.sum(), np.float32),
                               (tile[tr], np.arange(tr.sum()))), shape=(nbins, tr.sum()))
        cnt = np.asarray(A.sum(1)).ravel()
        tc = np.asarray(A @ X[tr]) / np.maximum(cnt, 1)[:, None]
        tc[cnt == 0] = X[tr].mean(0)                     # unseen tile -> train mean
        Xt = X[te]
        res = Xt - tc[tile[te]]
        v = Xt.var(0)
        evs.append(np.where(v > 0, 1 - res.var(0) / np.where(v > 0, v, 1), 0.0))
    return np.clip(np.mean(evs, 0), -1, 1)


# ---------------------------------------------------------------------------
# Per-layer analysis
# ---------------------------------------------------------------------------
def analyze_layer(ln, X, d, pos, groups, area, args, rng, sub=None):
    """sub: optional step mask (--steps held/moved). Place units (EV, alive) are
    always chosen on ALL steps so different step filters test the same units;
    the facing maps, stats and null use only the masked steps."""
    t0 = time.time()
    A0, A1 = area
    nbins = A0 * A1
    tile = (np.clip(pos[:, 0].astype(int), 0, A0 - 1) * A1
            + np.clip(pos[:, 1].astype(int), 0, A1 - 1))
    D = X.shape[1]
    alive = X.max(0) > X.min(0)
    ev = split_half_ev(X, tile, groups, nbins)
    if sub is not None:
        X, d, pos, groups, tile = X[sub], d[sub], pos[sub], groups[sub], tile[sub]
    kw = dict(area=area, sigma=args.sigma, min_visits=args.min_visits,
              R=args.max_shift, min_bins=args.min_bins)
    r0, rb, sh, dm, n_common = direction_stats(X, d, tile, **kw)
    summ = summarize(r0, rb, sh)
    with np.errstate(all='ignore'):
        dmax, dmin = np.nanmax(dm, 0), np.nanmin(dm, 0)
        dir_mod = (dmax - dmin) / (np.abs(dmax) + np.abs(dmin) + 1e-9)
    place = alive & (ev >= args.ev_thresh) & np.isfinite(summ['r0'])
    pidx = np.flatnonzero(place)
    if len(pidx) > args.max_null_units:                 # null on the top-EV place units
        pidx = pidx[np.argsort(-ev[pidx])[:args.max_null_units]]
    print(f'  [{ln}] D={D} alive={alive.sum()} place(EV>={args.ev_thresh})='
          f'{place.sum()} -> null on {len(pidx)} units, {args.n_shuffle} shuffles; '
          f'{n_common} tiles seen in all 4 facings')

    null_r0 = np.full((args.n_shuffle, len(pidx)), np.nan, np.float32)
    null_fwd = np.full((args.n_shuffle, len(pidx)), np.nan, np.float32)
    null_sh = []                                     # pooled shift vectors (facing frame)
    if len(pidx):
        Xp = np.ascontiguousarray(X[:, pidx])
        for i in range(args.n_shuffle):
            ds = position_shuffle_labels(d, tile, rng)
            a, b, s, _, _ = direction_stats(Xp, ds, tile, **kw)
            sm = summarize(a, b, s)
            null_r0[i], null_fwd[i] = sm['r0'], sm['shift_fwd']
            if i < 10:
                null_sh.append(_facing_frame(s))
    n = args.n_shuffle
    p_remap = np.full(D, np.nan); p_shift = np.full(D, np.nan)
    if len(pidx) and n:
        rr = summ['r0'][pidx]; ff = summ['shift_fwd'][pidx]
        med = np.nanmedian(null_fwd, 0)
        p_remap[pidx] = (1 + (null_r0 <= rr).sum(0)) / (1 + n)
        p_shift[pidx] = (1 + (np.abs(null_fwd - med) >= np.abs(ff - med)).sum(0)) / (1 + n)
    cls = np.full(D, 'non-place', dtype=object)
    tested = np.isfinite(p_remap)
    shifted = tested & (p_shift < args.alpha)
    remapped = tested & ~shifted & (p_remap < args.alpha)
    cls[tested] = 'invariant'; cls[shifted] = 'shifted'; cls[remapped] = 'remapped'
    print(f'  [{ln}] tested {tested.sum()}: '
          + ', '.join(f'{c}={(cls == c).sum()}' for c in CLASSES)
          + f'; median r0={np.nanmedian(summ["r0"][tested]) if tested.any() else np.nan:.2f}'
          f' shift_fwd={np.nanmedian(summ["shift_fwd"][tested]) if tested.any() else np.nan:+.2f}'
          f'  ({time.time() - t0:.0f}s)')
    return dict(layer=ln, ev=ev, alive=alive, place=place, tested=tested,
                r0_dir=r0, rbest_dir=rb, shift_dir=sh, dir_means=dm, dir_mod=dir_mod,
                **summ, p_remap=p_remap, p_shift=p_shift, cls=cls, null_units=pidx,
                null_r0=null_r0, null_fwd=null_fwd,
                null_shift_ff=np.concatenate(null_sh, 1) if null_sh else np.zeros((2, 0)),
                n_common_tiles=n_common)


def _facing_frame(sh):
    """(4, D, 2) world-frame shifts -> (2, 4D) [forward; lateral] coordinates."""
    fwd = (sh * U[:, None, :]).sum(-1)
    lat = (sh * U[:, None, ::-1] * np.array([1, -1])).sum(-1)
    m = np.isfinite(fwd)
    return np.stack([fwd[m], lat[m]])


# ---------------------------------------------------------------------------
# Example maps (kept for a few units so plots regenerate from the pkl)
# ---------------------------------------------------------------------------
def example_maps(X, d, pos, area, idx, sigma, min_visits):
    A0, A1 = area
    tile = (np.clip(pos[:, 0].astype(int), 0, A0 - 1) * A1
            + np.clip(pos[:, 1].astype(int), 0, A1 - 1))
    S, C = _dir_sums(np.ascontiguousarray(X[:, idx]), d, tile, A0 * A1)
    full, _ = _smooth_maps(S.sum(0), C.sum(0), area, sigma, min_visits)
    per = np.stack([_smooth_maps(S[k], C[k], area, sigma, min_visits)[0] for k in range(4)])
    return full, per, C.reshape(4, A0, A1)


def pick_examples(res, n):
    """Top-EV units of each class (shifted first), up to n in total."""
    out = []
    per = max(1, n // 3)
    for c in ['shifted', 'remapped', 'invariant']:
        idx = np.flatnonzero(res['cls'] == c)
        out += list(idx[np.argsort(-res['ev'][idx])][:per])
    rest = np.flatnonzero(res['tested'])
    rest = [i for i in rest[np.argsort(-res['ev'][rest])] if i not in out]
    return np.array((out + rest)[:n], dtype=int)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _despine(a):
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)


def plot_examples(res, save_dir, fmt):
    ex = res.get('examples')
    if not ex or not len(ex['idx']):
        return
    idx, full, per = ex['idx'], ex['full'], ex['per']
    n = len(idx)
    fig, ax = plt.subplots(n, 5, figsize=(9.5, 1.95 * n + 0.6), squeeze=False)
    cm = plt.get_cmap('viridis').copy(); cm.set_bad('#4d4d4d')
    for r, u in enumerate(idx):
        fm = full[..., r]
        fin = fm[np.isfinite(fm)]
        vmin, vmax = (np.percentile(fin, 2), np.percentile(fin, 98)) if fin.size else (0, 1)
        # field peak of the all-facings map, marked on every panel
        pk = np.unravel_index(np.nanargmax(np.where(np.isfinite(fm), fm, -np.inf)), fm.shape) \
            if fin.size else None
        for c in range(5):
            a = ax[r, c]
            m = fm if c == 0 else per[c - 1][..., r]
            a.imshow(np.ma.masked_invalid(m.T), origin='upper', cmap=cm, vmin=vmin,
                     vmax=vmax, interpolation='nearest')
            if pk is not None:
                a.plot(pk[0], pk[1], '+', color='w', ms=7, mew=1.2)
            a.set_xticks([]); a.set_yticks([])
            if c >= 1:
                k = c - 1
                s = res['shift_dir'][k, u]
                if np.all(np.isfinite(s)) and pk is not None and (s != 0).any():
                    # where the field sits in this facing relative to the reference
                    a.annotate('', xy=(pk[0] - s[0], pk[1] - s[1]), xytext=pk,
                               arrowprops=dict(arrowstyle='->', color='r', lw=1.3))
                # facing arrow in the corner
                ux, uy = DIR_VECS[k]
                a.annotate('', xy=(3 + 2 * ux, 3 + 2 * uy), xytext=(3, 3),
                           arrowprops=dict(arrowstyle='-|>', color=DIR_COLORS[k], lw=1.5))
                a.set_title(f'{DIR_NAMES[k]}  r0={res["r0_dir"][k, u]:.2f}\n'
                            f's=({s[0]:+.0f},{s[1]:+.0f}) rb={res["rbest_dir"][k, u]:.2f}',
                            fontsize=6.5)
        ax[r, 0].set_ylabel(f'u{u} [{res["cls"][u]}]\nEV={res["ev"][u]:.2f}', fontsize=7)
        ax[r, 0].set_title(f'all facings  fwd={res["shift_fwd"][u]:+.2f}\n'
                           f'p_shift={res["p_shift"][u]:.3f} p_remap={res["p_remap"][u]:.3f}',
                           fontsize=6.5)
    fig.suptitle(f'{res["layer"]}: place fields by facing (shared color scale per row; '
                 'white + = all-facing peak, red arrow = where the field moves in this '
                 'facing, corner arrow = facing)', fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    p = Path(save_dir) / _safe(res['layer']) / f'hdpf_examples.{fmt}'
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches='tight', dpi=130); plt.close(fig)


def plot_population(res, save_dir, fmt):
    t = res['tested']
    if not t.any():
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    # A: EV vs r0, colored by class
    a = ax[0]
    a.scatter(res['ev'][~t & res['alive']], res['r0'][~t & res['alive']], s=4,
              c='0.85', label='non-place / untested')
    for c in CLASSES:
        m = res['cls'] == c
        a.scatter(res['ev'][m], res['r0'][m], s=8, c=CLASS_COLORS[c], label=f'{c} ({m.sum()})')
    nm = np.nanmedian(res['null_r0'])
    a.axhline(nm, color='k', ls='--', lw=1, label=f'null median {nm:.2f}')
    a.set_xlabel('split-half spatial EV'); a.set_ylabel('r0 (field vs other facings)')
    a.set_title('Is the field the same in every facing?', fontsize=9)
    a.legend(fontsize=6, frameon=False)
    # B: forward shift, real vs null
    a = ax[1]
    real = res['shift_fwd'][t]; null = res['null_fwd'].ravel()
    # range from the REAL values (the null is ~2800 near-zero draws, so a pooled
    # percentile clipped real shifts > 1 tile off the axis)
    lim = max(1.0, float(np.nanmax(np.abs(real))) if np.isfinite(real).any() else 1.0) + 0.25
    bins = np.linspace(-lim, lim, 41)
    a.hist(null[np.isfinite(null)], bins, density=True, color='0.75', label='within-tile null')
    a.hist(real[np.isfinite(real)], bins, density=True, histtype='step', lw=2,
           color=CLASS_COLORS['shifted'], label='place units')
    a.axvline(0, color='k', lw=0.8)
    a.set_xlabel('shift along facing (tiles)\n+ = field lies behind the agent (view-like)')
    a.set_ylabel('density'); a.legend(fontsize=6, frameon=False)
    a.set_title(f'median {np.nanmedian(real):+.2f} vs null {np.nanmedian(null):+.2f}', fontsize=9)
    # C: shift vectors in the facing frame (place units, all 4 facings)
    a = ax[2]
    ff = _facing_frame(res['shift_dir'][:, t])
    R = int(np.nanmax(np.abs(ff))) if ff.size else 1
    e = np.arange(-R - 0.5, R + 1.5)
    if ff.size:
        H, _, _ = np.histogram2d(ff[1], ff[0], [e, e])
        im = a.imshow(H.T / H.sum(), origin='lower', extent=[e[0], e[-1], e[0], e[-1]],
                      cmap='magma')
        fig.colorbar(im, ax=a, fraction=0.046, label='fraction')
    a.set_xlabel('lateral shift (tiles)'); a.set_ylabel('forward shift (tiles)')
    a.set_title('best shift per facing, facing = up', fontsize=9)
    # D: class fractions + dir_mod
    a = ax[3]
    fr = [100 * (res['cls'] == c).sum() / max(t.sum(), 1) for c in CLASSES]
    a.bar(CLASSES, fr, color=[CLASS_COLORS[c] for c in CLASSES])
    a.set_ylabel('% of tested place units')
    a.set_title(f'n={t.sum()} place units; median dir_mod '
                f'{np.nanmedian(res["dir_mod"][t]):.2f}', fontsize=9)
    for x in ax:
        _despine(x)
    fig.suptitle(f'{res["layer"]}: HD-conditioned place fields'
                 + (f' [steps={res["steps"]}]' if res.get('steps', 'all') != 'all' else ''),
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(save_dir) / _safe(res['layer']) / f'hdpf_population.{fmt}'
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches='tight', dpi=130); plt.close(fig)


def plot_layer_summary(results, save_dir, fmt):
    lns = [ln for ln, r in results.items() if r['tested'].any()]
    if not lns:
        return
    fig, ax = plt.subplots(1, 3, figsize=(max(9, 1.2 * len(lns) * 3), 3.4))
    x = np.arange(len(lns))
    bottom = np.zeros(len(lns))
    for c in CLASSES:
        v = np.array([100 * (results[l]['cls'] == c).sum() / results[l]['tested'].sum()
                      for l in lns])
        ax[0].bar(x, v, bottom=bottom, color=CLASS_COLORS[c], label=c); bottom += v
    ax[0].set_ylabel('% of place units'); ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title('class composition', fontsize=9)
    for a, key, lab in ((ax[1], 'r0', 'r0 (same field across facings)'),
                        (ax[2], 'shift_fwd', 'shift along facing (tiles)')):
        for i, l in enumerate(lns):
            r = results[l]; t = r['tested']
            v = r[key][t]; v = v[np.isfinite(v)]
            if v.size:
                a.boxplot(v, positions=[i], widths=0.5, showfliers=False)
            nk = 'null_r0' if key == 'r0' else 'null_fwd'
            a.plot(i, np.nanmedian(r[nk]), 'k_', ms=18, mew=2)
        a.set_ylabel(lab)
        a.set_title('boxes = place units, black bar = null median', fontsize=9)
    ax[2].axhline(0, color='0.5', lw=0.8)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(lns, rotation=45, ha='right', fontsize=7)
        _despine(a)
    fig.tight_layout()
    fig.savefig(Path(save_dir) / f'hdpf_layer_summary.{fmt}', bbox_inches='tight')
    plt.close(fig)


def plot_all(payload, save_dir, fmt):
    for res in payload['results'].values():
        plot_examples(res, save_dir, fmt)
        plot_population(res, save_dir, fmt)
    plot_layer_summary(payload['results'], save_dir, fmt)


def print_summary(payload):
    print('\n=== HD-conditioned place fields ===')
    print(f'{"layer":<16}{"place":>7}{"inv%":>7}{"shift%":>8}{"remap%":>8}'
          f'{"r0":>7}{"null":>7}{"fwd":>7}{"null":>7}{"dirmod":>8}')
    for ln, r in payload['results'].items():
        t = r['tested']
        if not t.any():
            print(f'{ln:<16}{0:>7}'); continue
        f = [100 * (r['cls'] == c).sum() / t.sum() for c in CLASSES]
        print(f'{ln:<16}{t.sum():>7}{f[0]:>7.0f}{f[1]:>8.0f}{f[2]:>8.0f}'
              f'{np.nanmedian(r["r0"][t]):>7.2f}{np.nanmedian(r["null_r0"]):>7.2f}'
              f'{np.nanmedian(r["shift_fwd"][t]):>+7.2f}{np.nanmedian(r["null_fwd"]):>+7.2f}'
              f'{np.nanmedian(r["dir_mod"][t]):>8.2f}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='trajectory dir with episode_*.pkl')
    ap.add_argument('--save', help='output dir')
    ap.add_argument('--from_pkl', help='replot from hd_place_fields_results.pkl')
    ap.add_argument('--layers', nargs='*', default=['dyn/deter', 'dyn/stoch', 'enc/tokens'],
                    help='layers to analyze (enc/tokens = view-driven reference)')
    ap.add_argument('--max_neurons', type=int, default=4096,
                    help='random column subsample for wider layers (0 = all)')
    ap.add_argument('--ev_thresh', type=float, default=0.4,
                    help='split-half spatial EV for a unit to count as a place unit')
    ap.add_argument('--sigma', type=float, default=1.0, help='map smoothing (tiles)')
    ap.add_argument('--min_visits', type=int, default=3,
                    help='visits a tile needs in a facing (and its reference) to count')
    ap.add_argument('--min_bins', type=int, default=20,
                    help='co-visited tiles needed for a correlation')
    ap.add_argument('--max_shift', type=int, default=4, help='shift search radius (tiles)')
    ap.add_argument('--n_shuffle', type=int, default=100)
    ap.add_argument('--max_null_units', type=int, default=400,
                    help='place units (top EV) that get the shuffle null')
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--n_examples', type=int, default=9)
    ap.add_argument('--steps', default='all', choices=['all', 'held', 'moved'],
                    help="which steps build the facing maps: all; held = agent "
                         "neither moved nor turned since t-1 (tests a one-step lag: "
                         "deter_t is computed BEFORE obs_t is seen); moved = position "
                         "changed since t-1. Place units are always picked on all steps.")
    ap.add_argument('--min_bbox', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fmt', default='svg', choices=['svg', 'pdf', 'png'])
    pp.add_presentable_arg(ap)
    args = ap.parse_args()
    pp.maybe_apply(args)

    if args.from_pkl:
        with open(args.from_pkl, 'rb') as fh:
            payload = pickle.load(fh)
        save_dir = Path(args.save or Path(args.from_pkl).parent)
        save_dir.mkdir(parents=True, exist_ok=True)
        plot_all(payload, save_dir, args.fmt)
        print_summary(payload)
        print(f'Replotted -> {save_dir}')
        return
    if not (args.data and args.save):
        ap.error('--data and --save are required (or --from_pkl)')

    save_dir = Path(args.save); save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    # keep only requested layers the files actually carry (slimmed trajectories
    # drop enc/pol/val; hd_tuning.load would otherwise skip every episode)
    from hd_tuning import _discover_layers, _episode_files
    have = set(_discover_layers(_episode_files(args.data)[0]))
    missing = [ln for ln in args.layers if ln not in have]
    if missing:
        print(f'Layers not in trajectories, skipped: {missing}')
    args.layers = [ln for ln in args.layers if ln in have]
    if not args.layers:
        raise SystemExit(f'none of the requested layers present (have {sorted(have)})')
    acts, cols, pos, facing, groups, n_eps = load(
        args.data, args.layers, args.max_neurons, args.seed, args.min_bbox)
    d = facing_to_dir(facing)
    area = _area(args.data, pos)
    print(f'Area {area}; facing counts ' + ', '.join(
        f'{n}={(d == k).sum()}' for k, n in enumerate(DIR_NAMES)))
    sub = None
    if args.steps != 'all':
        from hd_tuning import held_mask
        same_ep = np.r_[False, groups[1:] == groups[:-1]]
        same_pos = np.r_[False, (pos[1:] == pos[:-1]).all(1)]
        sub = held_mask(d, pos, groups) if args.steps == 'held' \
            else (same_ep & ~same_pos & (d >= 0))
        print(f'--steps {args.steps}: {sub.sum()} / {len(sub)} steps '
              f'({100 * sub.mean():.0f}%) build the facing maps')

    results = {}
    for ln, X in acts.items():
        res = analyze_layer(ln, X, d, pos, groups, area, args, rng, sub=sub)
        idx = pick_examples(res, args.n_examples)
        if len(idx):
            m = slice(None) if sub is None else sub
            full, per, occ = example_maps(X[m], d[m], pos[m], area, idx,
                                          args.sigma, args.min_visits)
            res['examples'] = dict(idx=idx, full=full, per=per, occ=occ)
        res['cols'] = cols[ln]
        res['steps'] = args.steps
        results[ln] = res
        del X

    payload = dict(results=results, args=vars(args), area=area, n_episodes=n_eps,
                   dir_names=DIR_NAMES, data=str(args.data), steps=args.steps)
    pkl = save_dir / 'hd_place_fields_results.pkl'
    with open(pkl, 'wb') as fh:
        pickle.dump(payload, fh)
    plot_all(payload, save_dir, args.fmt)
    print_summary(payload)
    print(f'Saved {pkl}')
    try:
        from run_info import log_run_info
        log_run_info(str(save_dir), 'hd_place_fields', vars(args), [str(pkl)])
    except Exception as e:  # noqa: BLE001
        print(f'(run_info not logged: {e})')


if __name__ == '__main__':
    main()
