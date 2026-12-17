"""Head-direction (HD) tuning, cell level: which units prefer a facing direction?

Crafter's HD is categorical -- the player faces one of 4 cardinal directions
(`player_facing` = (dx, dy) with y pointing DOWN the screen). So a unit's "HD
tuning curve" is its mean activation in each of the 4 directions, and all
statistics here are categorical (no circular binning: binning the 4 angles on a
(-pi, pi) grid puts them exactly on the bin edges, which is the bug that broke
`tuning_curve.compute_hd_info` before 2026-12-16 -- up and left were merged).

Per unit, per layer:
  * hd_tc / hd_sem   -- (4,) mean activation ± SEM per direction (order E,N,W,S)
  * eta2             -- fraction of the unit's variance explained by direction
                        (one-way ANOVA R^2). Sign-agnostic, so it works on every
                        layer (enc/pol/val are not all non-negative). PRIMARY stat.
  * hd_info          -- Skaggs information (bits/spike) over the 4 directions,
                        same formula pynapple uses for spatial SI. NaN when a
                        direction mean is negative (formula undefined).
  * pref_dir         -- argmax direction; pref_angle = phase of the 1st harmonic
                        (continuous, so a unit high on E and N points NE)
  * bidir_index      -- (opposite - mean orthogonal) / (preferred - mean
                        orthogonal): 0 = a single preferred direction, ~1 = fires
                        equally for a pair of OPPOSITE directions (an "axis" cell,
                        e.g. a corridor), < 0 = the opposite direction is suppressed
  * dprime           -- (max - min direction mean) / pooled within-direction SD
  * hd_consistency   -- does the unit prefer the SAME direction everywhere? Remove
                        each tile's mean activation, then correlate the 4-direction
                        curve from one half of the world with the other half
                        (left vs right and top vs bottom; the WORSE of the two,
                        so it must hold along both axes). ~1 = a global
                        HD code; ~0 or negative = the direction preference depends
                        on where the agent is, i.e. what it is LOOKING AT.
                        Needed because in a fixed world (tile, HD) determines the
                        view, so view-driven units pass the position null too.
                        global_hd = hd_tuned AND hd_consistency >= --consistency_thresh
                        Chance: with 4 directions r has 2 degrees of freedom and
                        is ~uniform on [-1, 1] for unrelated curves, so a unit
                        whose preference is random per half passes r >= 0.5 on
                        BOTH splits ~6% of the time. Read global_hd against that.

Significance, two nulls (per unit, n_shuffle draws each):
  * time-shift null  -- circularly shift the direction labels within each episode.
                        Keeps HD's autocorrelation, breaks its alignment with
                        activity. Plain "is this unit HD-modulated?".
  * position null    -- shuffle direction labels among visits to the SAME tile.
                        Keeps occupancy and the HD x position coupling (agent
                        faces along corridors, toward water, ...), so a pure place
                        cell can NOT pass. This is the stricter test, and the
                        default definition of an HD-tuned unit:
                        hd_tuned = eta2 > null_pos 99th pct AND eta2 >= min_eta2.
  * held-steps check -- eta2 recomputed on steps where the agent neither moved nor
                        turned (facing and tile both unchanged from t-1). In allo
                        mode a move action also SETS the facing, so HD tuning can
                        just be "the last action"; if the tuning survives on held
                        steps, the unit carries HD in memory.

Optional cross-classification with spatial tuning: if the net's
`tuning_results.pkl` covers a layer at full width, units are split into
pure_HD / conjunctive (HD + place) / place_only / neither by its EVs.

Usage:
  MPLBACKEND=Agg python dreamerv3/hd_tuning.py \
      --data ./logdir/my_run/trajectories --save ./logdir/my_run/hd_tuning
  # restrict layers / cap wide layers / replot:
  ... --layers dyn/deter dyn/stoch --max_neurons 4096
  python dreamerv3/hd_tuning.py --from_pkl ./logdir/my_run/hd_tuning/hd_tuning_results.pkl
"""
import argparse
import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_presentable as pp  # noqa: E402

# Direction order is counter-clockwise ON SCREEN (crafter y points down, so
# "north"/up is facing (0, -1)). Index k sits at visual angle k*pi/2.
DIR_NAMES = ['E', 'N', 'W', 'S']
DIR_VECS = [(1, 0), (0, -1), (-1, 0), (0, 1)]
DIR_ANGLES = np.arange(4) * np.pi / 2
DIR_COLORS = ['#E69F00', '#56B4E9', '#009E73', '#CC79A7']


# ---------------------------------------------------------------------------
# Core statistics (also imported by tuning_curve.py for HD_info)
# ---------------------------------------------------------------------------
def facing_to_dir(facing):
    """(T, 2) facing vectors -> (T,) direction index in DIR_NAMES order, -1 if
    the vector is not a unit cardinal (e.g. (0, 0) before the first move)."""
    f = np.asarray(facing).astype(int)
    d = np.full(len(f), -1, dtype=np.int64)
    for k, (dx, dy) in enumerate(DIR_VECS):
        d[(f[:, 0] == dx) & (f[:, 1] == dy)] = k
    return d


def _group_sums(X, d):
    """Per-direction sums S (4, N) and counts c (4,) for valid labels d>=0."""
    onehot = (d[None, :] == np.arange(4)[:, None]).astype(X.dtype)  # (4, T)
    S = (onehot @ X).astype(np.float64)   # BLAS; ~100x faster than masked copies
    return S, onehot.sum(1).astype(np.float64)


def direction_means(X, d):
    """(4, N) mean activation per direction (NaN where a direction is unseen),
    (4, N) SEM, (4,) counts."""
    S, c = _group_sums(X, d)
    with np.errstate(invalid='ignore', divide='ignore'):
        M = S / c[:, None]
    sem = np.full_like(M, np.nan)
    for k in range(4):
        if c[k] > 1:
            sem[k] = X[d == k].std(0, ddof=1) / np.sqrt(c[k])
    M[c == 0] = np.nan
    return M, sem, c


def skaggs_info(M, c):
    """Skaggs information (bits/spike) over directions, per unit -- identical to
    pynapple's compute_mutual_info formula, but with categorical bins.
    M: (4, N) direction means, c: (4,) counts. NaN if any mean < 0 or the
    overall mean is <= 0 (the formula is undefined there)."""
    p = c / c.sum()
    seen = c > 0
    Ms, ps = M[seen], p[seen]
    lam = (ps[:, None] * Ms).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = Ms / lam
        term = np.where(ratio > 0, ratio * np.log2(ratio), 0.0)
    info = (ps[:, None] * term).sum(0)
    bad = (Ms < 0).any(0) | ~(lam > 0)
    info[bad] = np.nan
    return info


def hd_skaggs_info(X, facing):
    """Convenience for tuning_curve.py: (N,) HD Skaggs info + (N, 4) curves."""
    d = facing_to_dir(facing)
    M, _, c = direction_means(X, d)
    return skaggs_info(M, c), M.T


def _eta2_from_sums(S, c, sum_x, ss_tot):
    """eta^2 = SS_between / SS_total from per-direction sums (vectorised)."""
    n = c.sum()
    seen = c > 0
    between = (S[seen] ** 2 / c[seen, None]).sum(0) - sum_x ** 2 / n
    with np.errstate(invalid='ignore', divide='ignore'):
        return between / ss_tot


def _ss_total(X):
    sum_x = X.sum(0, dtype=np.float64)
    ss = (X.astype(np.float64) ** 2).sum(0) - sum_x ** 2 / len(X)
    return sum_x, ss


def eta2(X, d):
    v = d >= 0
    Xv, dv = X[v], d[v]
    S, c = _group_sums(Xv, dv)
    sum_x, ss = _ss_total(Xv)
    return _eta2_from_sums(S, c, sum_x, ss)


def bidir_index(M):
    """(opp - mean(orth)) / (pref - mean(orth)) per unit; M is (4, N)."""
    Mf = np.where(np.isnan(M), -np.inf, M)
    pref = np.argmax(Mf, 0)
    cols = np.arange(M.shape[1])
    orth = 0.5 * (M[(pref + 1) % 4, cols] + M[(pref + 3) % 4, cols])
    with np.errstate(invalid='ignore', divide='ignore'):
        return (M[(pref + 2) % 4, cols] - orth) / (M[pref, cols] - orth)


def harmonics(M):
    """1st/2nd harmonic of the centred 4-direction curve.
    Returns pref_angle (rad, visual CCW from E), amp1, and the 2nd-harmonic
    share of direction variance (NB a pure one-direction cell already has 1/3)."""
    r = M - np.nanmean(M, 0, keepdims=True)
    r = np.nan_to_num(r)
    e = np.exp(-1j * DIR_ANGLES)[:, None]
    F1 = (r * e).sum(0)
    F2 = (r * np.array([1, -1, 1, -1])[:, None]).sum(0)
    p1, p2 = 2 * np.abs(F1) ** 2, np.abs(F2) ** 2   # Parseval weights (F3 = conj F1)
    with np.errstate(invalid='ignore', divide='ignore'):
        axial = p2 / (p1 + p2)
    # phase of F1 = angle of the preferred direction (sign: F1 = sum r e^{-i th})
    pref_angle = np.mod(-np.angle(F1), 2 * np.pi)
    return pref_angle, np.abs(F1), axial


# ---------------------------------------------------------------------------
# Null distributions
# ---------------------------------------------------------------------------
def _episode_slices(groups):
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    ends = np.r_[starts[1:], len(groups)]
    return list(zip(starts, ends))


def time_shift_labels(d, slices, rng, min_shift=20):
    """Circularly shift d within each episode by a random offset in
    [min_shift, len - min_shift] (episodes shorter than 2*min_shift: any offset)."""
    out = np.empty_like(d)
    for s, e in slices:
        L = e - s
        lo, hi = (min_shift, L - min_shift) if L > 2 * min_shift else (1, max(L - 1, 1))
        k = rng.integers(lo, hi + 1) if L > 1 else 0
        out[s:e] = np.roll(d[s:e], k)
    return out


def position_shuffle_labels(d, tile, rng):
    """Permute d among timesteps that share a tile (occupancy-preserving)."""
    stable = np.argsort(tile, kind='stable')
    random = np.lexsort((rng.random(len(tile)), tile))
    out = np.empty_like(d)
    out[stable] = d[random]
    return out


def null_eta2(X, d, groups, tile, n_shuffle, rng, kind):
    """(n_shuffle, N) eta^2 under the time-shift or position null.
    Only rows with a valid direction are used (as in the real statistic)."""
    v = d >= 0
    Xv, dv, gv, tv = X[v], d[v], groups[v], tile[v]
    sum_x, ss = _ss_total(Xv)
    slices = _episode_slices(gv)
    out = np.empty((n_shuffle, X.shape[1]), np.float32)
    for i in range(n_shuffle):
        if kind == 'time':
            ds = time_shift_labels(dv, slices, rng)
        else:
            ds = position_shuffle_labels(dv, tv, rng)
        S, c = _group_sums(Xv, ds)
        out[i] = _eta2_from_sums(S, c, sum_x, ss)
    return out


def hd_consistency(X, d, pos, tile, n_tiles, min_per_dir=50):
    """Split-world consistency of the position-removed direction curve.

    Returns (N,) min Pearson r over the x-split and y-split (NaN if a half lacks
    min_per_dir steps in some direction), plus the per-split r's (2, N)."""
    from scipy import sparse
    v = d >= 0
    Xv, dv, pv, tv = X[v], d[v], pos[v], tile[v]
    T = len(tv)
    oh = sparse.csr_matrix((np.ones(T, np.float32), (tv, np.arange(T))),
                           shape=(n_tiles, T))
    cnt = np.asarray(oh.sum(1)).ravel()
    tmean = np.asarray(oh @ Xv) / np.maximum(cnt, 1)[:, None]
    R = Xv - tmean[tv].astype(Xv.dtype)          # activity beyond position
    rs = []
    for ax in (0, 1):
        med = np.median(pv[:, ax])
        halves = [pv[:, ax] < med, pv[:, ax] >= med]
        curves = []
        for h in halves:
            S, c = _group_sums(R[h], dv[h])
            Mh = S / np.maximum(c, 1)[:, None]
            Mh[c < min_per_dir] = np.nan
            curves.append(Mh)
        a, b = curves
        ok = ~(np.isnan(a).any(1) | np.isnan(b).any(1))
        if ok.sum() < 3:
            rs.append(np.full(X.shape[1], np.nan)); continue
        a, b = a[ok] - a[ok].mean(0), b[ok] - b[ok].mean(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            rs.append((a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)))
    rs = np.array(rs)
    return np.min(rs, 0), rs   # NaN if either split is undefined


def held_mask(d, pos, groups):
    """Steps where the agent neither turned nor moved since t-1 (same episode)."""
    same_ep = np.r_[False, groups[1:] == groups[:-1]]
    same_dir = np.r_[False, d[1:] == d[:-1]]
    same_pos = np.r_[False, (pos[1:] == pos[:-1]).all(1)]
    return same_ep & same_dir & same_pos & (d >= 0)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _episode_files(data_dir):
    files = sorted(glob.glob(str(Path(data_dir) / 'episode_*.pkl')))
    if not files:
        raise SystemExit(f'No episode_*.pkl in {data_dir}')
    return files


def _discover_layers(first_file):
    with open(first_file, 'rb') as fh:
        ep = pickle.load(fh)
    layers = sorted(k[len('act/'):] for k in ep if k.startswith('act/'))
    if not layers and 'deter' in ep:
        layers = ['dyn/deter']
    return layers


def load(data_dir, layers, max_neurons, seed=0, min_bbox=0):
    """One pass over the episode files: every requested layer + pos + facing.

    Wide layers are column-subsampled to max_neurons at load time (fixed random
    subset per layer), so RAM ~ n_layers x T x max_neurons."""
    files = _episode_files(data_dir)
    layers = layers or _discover_layers(files[0])
    rng = np.random.default_rng(seed)
    cols = {}
    acts = {ln: [] for ln in layers}
    pos, fac, grp = [], [], []
    n_used = 0
    for i, f in enumerate(files):
        with open(f, 'rb') as fh:
            ep = pickle.load(fh)
        p, fc = ep.get('player_pos'), ep.get('player_facing')
        if p is None or fc is None or len(p) == 0:
            continue
        p = np.asarray(p, np.float32)
        if min_bbox and (np.ptp(p[:, 0]) < min_bbox and np.ptp(p[:, 1]) < min_bbox):
            continue
        arrs = {}
        for ln in layers:
            a = ep.get(f'act/{ln}')
            if a is None and ln == 'dyn/deter':
                a = ep.get('deter')
            if a is None:
                break
            a = np.asarray(a, np.float32)
            arrs[ln] = a.reshape(len(a), -1)
        else:
            T = min(len(p), len(fc), *[len(a) for a in arrs.values()])
            for ln, a in arrs.items():
                if ln not in cols:
                    D = a.shape[1]
                    cols[ln] = (np.sort(rng.choice(D, max_neurons, replace=False))
                                if max_neurons and D > max_neurons else np.arange(D))
                acts[ln].append(np.ascontiguousarray(a[:T, cols[ln]]))
            pos.append(p[:T]); fac.append(np.asarray(fc)[:T]); grp.append(np.full(T, i))
            n_used += 1
        del ep
    if not pos:
        raise SystemExit('No episodes with player_pos + player_facing + activations.')
    out = {ln: np.concatenate(a) for ln, a in acts.items()}
    print(f'Loaded {n_used}/{len(files)} episodes, {sum(len(x) for x in pos)} steps, '
          f'{len(layers)} layers')
    return (out, cols, np.concatenate(pos), np.concatenate(fac),
            np.concatenate(grp), n_used)


def _area(data_dir, pos):
    import json
    meta = Path(data_dir) / 'trajectory_meta.json'
    if meta.exists():
        a = json.loads(meta.read_text()).get('area')
        if a:
            return int(a[0]), int(a[1])
    return int(pos[:, 0].max()) + 1, int(pos[:, 1].max()) + 1


def _load_spatial_evs(path):
    """{layer: EVs} from a tuning_results.pkl, or {} if unavailable."""
    if not path or not Path(path).exists():
        return {}
    with open(path, 'rb') as fh:
        d = pickle.load(fh)
    layers = d.get('layers', d)
    out = {}
    for ln, r in layers.items():
        try:
            out[ln] = np.asarray(r['metrics']['EVs'], float)
        except (KeyError, TypeError):
            pass
    return out


# ---------------------------------------------------------------------------
# Per-layer analysis
# ---------------------------------------------------------------------------
def analyze_layer(ln, X, d, pos, groups, tile, args, rng, spatial_ev=None,
                  cols=None, n_tiles=None):
    N = X.shape[1]
    alive = X.std(0) > 1e-8
    M, sem, counts = direction_means(X, d)
    e2 = eta2(X, d)
    info = skaggs_info(M, counts)
    pref_angle, amp1, axial = harmonics(M)
    bidir = bidir_index(M)
    pref_dir = np.nanargmax(np.where(np.isnan(M), -np.inf, M), 0)

    v = d >= 0
    within = (X[v].astype(np.float64) ** 2).sum(0) - (
        (np.nan_to_num(M) ** 2) * counts[:, None]).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        pooled_sd = np.sqrt(within / max(v.sum() - 4, 1))
        dprime = (np.nanmax(M, 0) - np.nanmin(M, 0)) / pooled_sd

    null_t = null_eta2(X, d, groups, tile, args.n_shuffle, rng, 'time')
    null_p = null_eta2(X, d, groups, tile, args.n_shuffle, rng, 'pos')
    q = 100 * (1 - args.alpha)
    thr_t, thr_p = np.percentile(null_t, q, 0), np.percentile(null_p, q, 0)
    p_time = (1 + (null_t >= e2).sum(0)) / (1 + args.n_shuffle)
    p_pos = (1 + (null_p >= e2).sum(0)) / (1 + args.n_shuffle)
    tuned_time = alive & (e2 > thr_t) & (e2 >= args.min_eta2)
    tuned = alive & (e2 > thr_p) & (e2 >= args.min_eta2)
    p_time[~alive] = np.nan
    p_pos[~alive] = np.nan

    cons, cons_split = hd_consistency(X, d, pos, tile, n_tiles or int(tile.max()) + 1)
    global_hd = tuned & (cons >= args.consistency_thresh)

    hm = held_mask(d, pos, groups)
    e2_held = eta2(X[hm], d[hm]) if hm.sum() > 50 else np.full(N, np.nan)

    res = dict(
        layer=ln, n_units=N, cols=cols, alive=alive,
        hd_tc=M.T, hd_sem=sem.T, counts=counts,
        eta2=e2, hd_info=info, pref_dir=pref_dir, pref_angle=pref_angle,
        amp1=amp1, axial_frac=axial, bidir_index=bidir, dprime=dprime,
        null_time_thr=thr_t, null_pos_thr=thr_p,
        null_pos_median=np.median(null_p, 0),
        p_time=p_time, p_pos=p_pos, tuned_time=tuned_time, hd_tuned=tuned,
        hd_consistency=cons, hd_consistency_split=cons_split, global_hd=global_hd,
        consistency_thresh=args.consistency_thresh,
        eta2_held=e2_held, n_held=int(hm.sum()),
    )
    if spatial_ev is not None and len(spatial_ev) == N:
        place = spatial_ev >= args.ev_thresh
        res['spatial_ev'] = spatial_ev
        res['classes'] = {
            'pure_HD': alive & tuned & ~place,
            'conjunctive': alive & tuned & place,
            'place_only': alive & ~tuned & place,
            'neither': alive & ~tuned & ~place,
        }
    na = max(alive.sum(), 1)
    print(f'  [{ln}] {N} units ({alive.sum()} alive) | HD-tuned: '
          f'{tuned.sum()} ({100 * tuned.sum() / na:.1f}%, position null) / '
          f'{tuned_time.sum()} ({100 * tuned_time.sum() / na:.1f}%, time-shift null) | '
          f'global HD (consistent across world halves): {global_hd.sum()} '
          f'({100 * global_hd.sum() / na:.1f}%) | '
          f'median eta2 tuned={np.nanmedian(e2[tuned]) if tuned.any() else np.nan:.3f}')
    return res


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _safe(ln):
    return ln.replace('/', '_')


def _polar_bars(ax, tc, sem, color='0.3'):
    width = np.pi / 2 * 0.8
    lo = np.nanmin(np.r_[tc, 0])
    vals = tc - lo   # polar radius must be >= 0; shift signed layers
    ax.bar(DIR_ANGLES, vals, width=width, color=DIR_COLORS, alpha=0.85,
           edgecolor='none', bottom=0)
    ax.errorbar(DIR_ANGLES, vals, yerr=sem, fmt='none', ecolor=color, lw=0.8)
    ax.set_xticks(DIR_ANGLES)
    ax.set_xticklabels(DIR_NAMES, fontsize=7)
    ax.set_yticklabels([])
    ax.grid(alpha=0.3)
    ax.spines['polar'].set_visible(False)


def plot_examples(res, save_dir, fmt, n=12):
    idx = np.flatnonzero(res['hd_tuned'])
    if not len(idx):
        idx = np.flatnonzero(res['alive'])
        title_note = ' (none HD-tuned: top eta2 shown)'
    else:
        title_note = ''
    idx = idx[np.argsort(-res['eta2'][idx])][:n]
    if not len(idx):
        return
    nc = min(6, len(idx)); nr = int(np.ceil(len(idx) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(1.6 * nc, 1.9 * nr),
                             subplot_kw={'projection': 'polar'}, squeeze=False)
    for ax in axes.flat[len(idx):]:
        ax.set_visible(False)
    cols = res.get('cols')
    for ax, u in zip(axes.flat, idx):
        _polar_bars(ax, res['hd_tc'][u], res['hd_sem'][u])
        uid = int(cols[u]) if cols is not None else int(u)
        t = f"#{uid}  η²={res['eta2'][u]:.3f}\nbidir={res['bidir_index'][u]:.2f}"
        if 'spatial_ev' in res:
            t += f"  EV={res['spatial_ev'][u]:.2f}"
        ax.set_title(t, fontsize=6.5, pad=14)
    fig.suptitle(f"{res['layer']}: top HD-tuned units{title_note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_dir / f'hd_examples.{fmt}', bbox_inches='tight')
    plt.close(fig)


def plot_eta2_dist(res, save_dir, fmt):
    a = res['alive']
    if not a.any():
        return
    e = np.clip(res['eta2'][a], 1e-6, 1)
    nm = np.clip(res['null_pos_median'][a], 1e-6, 1)
    bins = np.logspace(np.log10(min(e.min(), nm.min())), 0, 50)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.hist(nm, bins=bins, color='0.7', label='position null (median/unit)')
    ax.hist(e, bins=bins, histtype='step', color='k', lw=1.2, label='real')
    ax.hist(e[res['hd_tuned'][a]], bins=bins, color='#D55E00', alpha=0.7,
            label=f"HD-tuned (n={int(res['hd_tuned'].sum())})")
    ax.set_xscale('log')
    ax.set_xlabel('η² (variance explained by HD)')
    ax.set_ylabel('units')
    ax.set_title(res['layer'], fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_dir / f'hd_eta2_dist.{fmt}', bbox_inches='tight')
    plt.close(fig)


def plot_pref_axial(res, save_dir, fmt):
    t = res['hd_tuned']
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.5))
    ax = axes[3]
    ax.hist(res['hd_consistency'][t & ~np.isnan(res['hd_consistency'])],
            bins=np.linspace(-1, 1, 21), color='#D55E00')
    ax.axvline(payload_thr(res), color='k', ls=':', lw=0.8)
    ax.set_xlabel('split-world consistency r')
    ax.set_title(f"global HD: {int(res['global_hd'].sum())}/{int(t.sum())} tuned",
                 fontsize=8)
    ax = axes[0]
    cnt = np.bincount(res['pref_dir'][t], minlength=4)
    ax.bar(DIR_NAMES, cnt, color=DIR_COLORS)
    ax.set_ylabel('HD-tuned units'); ax.set_title('preferred direction', fontsize=8)
    ax = axes[1]
    ax.hist(np.clip(res['bidir_index'][t], -2, 1.25), bins=np.linspace(-2, 1.25, 27),
            color='0.4')   # outer bins collect clipped values
    ax.set_xlabel('bidirectional index (0 = one dir, 1 = opposite pair)')
    ax.set_title('uni- vs bidirectional', fontsize=8)
    ax = axes[2]
    a = res['alive']
    held = res['eta2_held']
    ax.scatter(res['eta2'][a & ~t], held[a & ~t], s=3, c='0.7', lw=0, label='not tuned')
    ax.scatter(res['eta2'][t], held[t], s=5, c='#D55E00', lw=0, label='HD-tuned')
    lim = np.nanmax(np.r_[res['eta2'][a], held[a], 1e-3])
    ax.plot([0, lim], [0, lim], 'k:', lw=0.7)
    ax.set_xlabel('η² (all steps)'); ax.set_ylabel('η² (held steps)')
    ax.set_title(f"no move/turn (n={res['n_held']})", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    for ax in axes:
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(res['layer'], fontsize=9)
    fig.tight_layout()
    fig.savefig(save_dir / f'hd_pref_axial.{fmt}', bbox_inches='tight')
    plt.close(fig)


def payload_thr(res):
    return res.get('consistency_thresh', 0.5)


def plot_layer_summary(results, save_dir, fmt, alpha):
    lns = list(results)
    pct = lambda r, k: 100 * r[k].sum() / max(r['alive'].sum(), 1)  # noqa: E731
    p_pos = [pct(results[l], 'hd_tuned') for l in lns]
    p_time = [pct(results[l], 'tuned_time') for l in lns]
    p_glob = [pct(results[l], 'global_hd') for l in lns]
    med = [np.nanmedian(results[l]['eta2'][results[l]['hd_tuned']])
           if results[l]['hd_tuned'].any() else np.nan for l in lns]
    ret = []
    for l in lns:
        r, t = results[l], results[l]['hd_tuned']
        ret.append(np.nanmedian(r['eta2_held'][t] / r['eta2'][t]) if t.any() else np.nan)
    x = np.arange(len(lns))
    fig, axes = plt.subplots(1, 3, figsize=(max(8, 0.55 * len(lns) * 3), 3.0))
    ax = axes[0]
    ax.bar(x - 0.27, p_time, 0.27, color='0.75', label='time-shift null')
    ax.bar(x, p_pos, 0.27, color='#E69F00', label='position null')
    ax.bar(x + 0.27, p_glob, 0.27, color='#D55E00', label='+ consistent (global HD)')
    ax.axhline(100 * alpha, color='k', ls=':', lw=0.8, label=f'chance ({100 * alpha:.0f}%)')
    ax.set_ylabel('% alive units HD-tuned'); ax.legend(fontsize=6, frameon=False)
    axes[1].bar(x, med, color='#D55E00'); axes[1].set_ylabel('median η² (HD-tuned)')
    axes[2].bar(x, ret, color='0.4'); axes[2].axhline(1, color='k', ls=':', lw=0.8)
    axes[2].set_ylabel('η² held / η² all (median, tuned)')
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(lns, rotation=60, ha='right', fontsize=7)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_dir / f'hd_layer_summary.{fmt}', bbox_inches='tight')
    plt.close(fig)

    have = [l for l in lns if 'classes' in results[l]]
    if not have:
        return
    names = ['pure_HD', 'conjunctive', 'place_only', 'neither']
    colors = ['#D55E00', '#CC79A7', '#0072B2', '0.85']
    fig, ax = plt.subplots(figsize=(max(3.5, 0.6 * len(have) + 1.5), 3.0))
    bottom = np.zeros(len(have))
    for nm, c in zip(names, colors):
        v = np.array([100 * results[l]['classes'][nm].sum() /
                      max(results[l]['alive'].sum(), 1) for l in have])
        ax.bar(have, v, bottom=bottom, color=c, label=nm.replace('_', ' '))
        bottom += v
    ax.set_ylabel('% alive units')
    ax.set_title('HD x place classes', fontsize=9)
    ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1, 1), loc='upper left')
    ax.tick_params(axis='x', rotation=60, labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_dir / f'hd_classes.{fmt}', bbox_inches='tight')
    plt.close(fig)


def plot_all(payload, save_dir, fmt):
    results = payload['results']
    for ln, res in results.items():
        d = save_dir / _safe(ln)
        d.mkdir(parents=True, exist_ok=True)
        plot_examples(res, d, fmt)
        plot_eta2_dist(res, d, fmt)
        plot_pref_axial(res, d, fmt)
    plot_layer_summary(results, save_dir, fmt, payload['args']['alpha'])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='trajectory dir with episode_*.pkl')
    ap.add_argument('--save', help='output dir')
    ap.add_argument('--from_pkl', help='replot from hd_tuning_results.pkl')
    ap.add_argument('--layers', nargs='*', default=None, help='default: all act/* layers')
    ap.add_argument('--max_neurons', type=int, default=4096,
                    help='random column subsample for wider layers (0 = all)')
    ap.add_argument('--n_shuffle', type=int, default=200)
    ap.add_argument('--alpha', type=float, default=0.01,
                    help='per-unit null percentile (tuned = eta2 > 100(1-alpha) pct)')
    ap.add_argument('--min_eta2', type=float, default=0.01,
                    help='effect-size floor: with ~40k steps tiny effects beat the null')
    ap.add_argument('--consistency_thresh', type=float, default=0.5,
                    help='split-world r above which an HD-tuned unit counts as '
                         'a GLOBAL HD unit (same preference everywhere)')
    ap.add_argument('--ev_thresh', type=float, default=0.4,
                    help='spatial EV threshold for the place/HD cross-classes')
    ap.add_argument('--tuning_pkl', default='auto',
                    help="tuning_results.pkl for spatial EVs ('auto' = "
                         "<data>/../tuning_results/tuning_results.pkl, '' = off)")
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
        print(f'Replotted -> {save_dir}')
        return
    if not (args.data and args.save):
        ap.error('--data and --save are required (or --from_pkl)')

    save_dir = Path(args.save); save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    acts, cols, pos, facing, groups, n_eps = load(
        args.data, args.layers, args.max_neurons, args.seed, args.min_bbox)
    d = facing_to_dir(facing)
    area = _area(args.data, pos)
    tile = (np.clip(pos[:, 0].astype(int), 0, area[0] - 1) * area[1]
            + np.clip(pos[:, 1].astype(int), 0, area[1] - 1))
    counts = np.bincount(d[d >= 0], minlength=4)
    print('Direction occupancy: ' + ', '.join(
        f'{n}={c} ({100 * c / counts.sum():.0f}%)' for n, c in zip(DIR_NAMES, counts)))

    tp = args.tuning_pkl
    if tp == 'auto':
        tp = str(Path(args.data).parent / 'tuning_results' / 'tuning_results.pkl')
    sp_evs = _load_spatial_evs(tp)
    if sp_evs:
        print(f'Spatial EVs from {tp}: {sorted(sp_evs)}')

    results = {}
    for ln, X in acts.items():
        ev = sp_evs.get(ln)
        if ev is not None and len(cols[ln]) == len(ev):
            pass                      # full width: indices line up
        elif ev is not None and len(ev) > cols[ln].max():
            ev = ev[cols[ln]]         # subsampled: pick the same columns
        else:
            ev = None
        results[ln] = analyze_layer(ln, X, d, pos, groups, tile, args, rng,
                                    spatial_ev=ev, cols=cols[ln],
                                    n_tiles=area[0] * area[1])
        del X

    payload = dict(results=results, args=vars(args), area=area, n_episodes=n_eps,
                   dir_names=DIR_NAMES, dir_counts=counts, tuning_pkl=tp if sp_evs else None)
    pkl = save_dir / 'hd_tuning_results.pkl'
    with open(pkl, 'wb') as fh:
        pickle.dump(payload, fh)
    plot_all(payload, save_dir, args.fmt)
    print(f'Saved {pkl}')
    try:
        from run_info import log_run_info
        log_run_info(str(save_dir), 'hd_tuning', vars(args), [str(pkl)])
    except Exception as e:  # noqa: BLE001
        print(f'(run_info not logged: {e})')


if __name__ == '__main__':
    main()
