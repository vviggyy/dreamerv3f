"""Across-network statistics: aggregate the per-net pipeline outputs of a seed
sweep into group-level figures with mean +/- SD across networks and paired
(by seed) comparisons between groups (e.g. egocentric vs allocentric).

The per-net 13-step pipeline is *within-network* analysis. This module is the
*across-network* layer on top: it only READS each net's existing outputs
(no GPU, no rollouts) and never writes into a net's logdir.

Design
------
1. A YAML manifest lists the nets: ``{seed, group, path}`` per run. ``seed``
   pairs nets across groups (same seed = same world, only the manipulation
   differs), so comparisons are paired.
2. ``extract`` reduces each net to a tidy long table (one row per number):
   ``seed, group, metric, layer, key, x, value``. Reduction happens WITHIN a
   net first (e.g. 18k per-sample decode errors -> one mean per layer), so the
   unit of replication downstream is the network (n = #seeds per group).
   Per-net results are cached in ``<out>/cache/`` (rebuilt when a source file
   is newer than the cache, or with ``force=True``).
3. Plot functions read only the table. Bands / error bars are +/- 1 SD across
   networks; thin lines/dots are individual seeds. Group differences are
   tested per seed pair (bootstrap 95% CI of the mean paired difference,
   Wilcoxon signed-rank, paired t, Cohen's d_z; Holm-corrected within each
   metric family) and written to ``stats.csv``.

Data sources per net (all optional; a missing source is warned and skipped)
---------------------------------------------------------------------------
- training : ``scores.jsonl`` (per-episode score/length/achievement flags),
             binned on a common env-step grid (``bin_steps``).
- eval     : ``eval_achievements.out`` (per-episode final achievement counts).
- lift     : ``vital_dynamics/vital_dynamics_results.pkl``
             (P(behavior within horizon | vital level) / base rate).
- decode   : ``layer_decoder_results/layer_decode_results.pkl``
             (per-sample held-out Manhattan errors per layer).
- tuning   : ``tuning_results/tuning_results.pkl`` (per-neuron EV/SI, tuning
             curves -> dead-unit mask = peak activation <= 0).
- manifold : ``manifold_results/manifold_results.pkl`` (sRSA rho, Hill fit, SW).
- coverage : occupancy map stored in tuning_results.pkl + walkable mask
             reconstructed from the world seed (same metric as decode_position).

Usage
-----
    python dreamerv3/across_nets.py --manifest sweeps/cowmobA_ego_vs_allo.yaml
    # or interactively: dreamerv3/across_nets.ipynb
"""

import argparse
import ast
import json
import os
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

COLUMNS = ['seed', 'group', 'metric', 'layer', 'key', 'x', 'value']
SOURCES = ['training', 'eval', 'lift', 'decode', 'tuning', 'manifold', 'coverage']

# Crafter's 22 achievements (crafter/data.yaml). Hard-coded so a net that never
# unlocks one still contributes a 0 instead of silently dropping out of the mean.
ACHIEVEMENTS = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron',
    'collect_sapling', 'collect_stone', 'collect_wood', 'defeat_skeleton',
    'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe',
    'make_iron_sword', 'make_stone_pickaxe', 'make_stone_sword',
    'make_wood_pickaxe', 'make_wood_sword', 'place_furnace', 'place_plant',
    'place_stone', 'place_table', 'wake_up']

DEFAULT_GROUP_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00',
                        '#56B4E9']


# =============================================================================
# Manifest
# =============================================================================

def load_manifest(path):
    """Read a YAML manifest. Returns dict(name, groups, colors, runs, root).

    Relative run paths resolve against ``root`` (manifest key, default: the
    repo root = parent of dreamerv3/)."""
    import yaml
    with open(path) as f:
        m = yaml.safe_load(f)
    root = Path(m.get('root', _HERE.parent))
    runs = []
    for r in m['runs']:
        p = Path(r['path'])
        if not p.is_absolute():
            p = root / p
        runs.append({'seed': int(r['seed']), 'group': str(r['group']),
                     'path': p})
    excl = {int(x) for x in (m.get('exclude_seeds') or [])}
    if excl:
        print(f'manifest: excluding seeds {sorted(excl)}')
        runs = [r for r in runs if r['seed'] not in excl]
    groups = m.get('groups') or sorted({r['group'] for r in runs})
    colors = m.get('colors') or {}
    for i, g in enumerate(groups):
        colors.setdefault(g, DEFAULT_GROUP_COLORS[i % len(DEFAULT_GROUP_COLORS)])
    return {'name': m.get('name', Path(path).stem), 'groups': list(groups),
            'exclude_seeds': sorted(excl),
            'colors': colors, 'runs': runs, 'root': root,
            'grid': _parse_grid(m.get('grid'), groups),
            'manifest_path': str(Path(path).resolve())}


def _parse_grid(g, groups):
    """Optional 2-D factorial layout of the groups (e.g. weight decay x L1).

    Manifest form::

        grid:
          x: {name: 'L1 multiplier', values: [0, 0.3, 1, 3, 10]}
          y: {name: 'weight decay',  values: [0, 0.1, 0.3, 1, 3]}
          cells: {wd0_l1x0: [0, 0], wd0p1_l1x0p3: [0.1, 0.3], ...}  # group: [y, x]

    Returns None when absent; else dict(x, y, cells={group: (yi, xi)})."""
    if not g:
        return None
    xv = [float(v) for v in g['x']['values']]
    yv = [float(v) for v in g['y']['values']]
    cells = {}
    for grp, (yy, xx) in g['cells'].items():
        if float(yy) not in yv or float(xx) not in xv:
            raise ValueError(f'grid cell {grp}: ({yy}, {xx}) not on the axes')
        cells[str(grp)] = (yv.index(float(yy)), xv.index(float(xx)))
    missing = [x for x in groups if x not in cells]
    if missing:
        print(f'manifest grid: groups without a cell (not in heatmaps): {missing}')
    return {'x': {'name': g['x'].get('name', 'x'), 'values': xv},
            'y': {'name': g['y'].get('name', 'y'), 'values': yv},
            'cells': cells}


def check_manifest(man):
    """Print a per-run availability table. Returns a DataFrame."""
    files = {
        'training': 'scores.jsonl',
        'eval': 'eval_achievements.out',
        'lift': 'vital_dynamics/vital_dynamics_results.pkl',
        'decode': 'layer_decoder_results/layer_decode_results.pkl',
        'tuning': 'tuning_results/tuning_results.pkl',
        'manifold': 'manifold_results/manifold_results.pkl',
    }
    rows = []
    for r in man['runs']:
        row = {'group': r['group'], 'seed': r['seed'],
               'exists': r['path'].is_dir()}
        for k, f in files.items():
            row[k] = (r['path'] / f).exists()
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(['group', 'seed'])
    # Seeds present in every group = the paired set.
    seeds = [set(df[df.group == g].seed) for g in man['groups']]
    paired = set.intersection(*seeds) if seeds else set()
    unpaired = sorted(set().union(*seeds) - paired) if seeds else []
    print(df.to_string(index=False))
    print(f'paired seeds ({len(paired)}): {sorted(paired)}')
    if unpaired:
        print(f'WARNING unpaired seeds (excluded from paired tests): {unpaired}')
    return df


# =============================================================================
# Per-net extractors -> list of row dicts
# =============================================================================

def _row(metric, value, layer='', key='', x=np.nan):
    return {'metric': metric, 'layer': layer, 'key': key, 'x': float(x),
            'value': float(value) if value is not None else np.nan}


def crafter_score(rates):
    """Hafner (2021) Crafter score from success rates in [0, 1], in percent."""
    pcts = np.asarray(rates, dtype=float) * 100.0
    return float(np.exp(np.mean(np.log(1.0 + pcts))) - 1.0)


def extract_training(run_dir, bin_steps=50_000, **_):
    """scores.jsonl -> per-bin means on a common env-step grid.

    Binning (instead of smoothing + interpolation) puts every net on the SAME
    x grid, so the across-net mean at each x averages like with like. x is the
    bin centre. Crafter score per bin = Hafner score over the bin's episodes."""
    path = Path(run_dir) / 'scores.jsonl'
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'step' in r and 'episode/score' in r:
                recs.append(r)
    if not recs:
        raise ValueError('no episode records')
    step = np.array([r['step'] for r in recs], float)
    score = np.array([r['episode/score'] for r in recs], float)
    length = np.array([r.get('episode/length', np.nan) for r in recs], float)
    ach = np.array([[float(r.get(f'episode/achievement_{a}', 0.0) > 0)
                     for a in ACHIEVEMENTS] for r in recs])
    n_ach = ach.sum(1)
    b = np.floor(step / bin_steps).astype(int)
    rows = []
    for bi in np.unique(b):
        m = b == bi
        x = (bi + 0.5) * bin_steps
        rows += [
            _row('train/score', score[m].mean(), x=x),
            _row('train/n_achievements', n_ach[m].mean(), x=x),
            _row('train/length', np.nanmean(length[m]), x=x),
            _row('train/crafter_score', crafter_score(ach[m].mean(0)), x=x),
            _row('train/n_episodes', m.sum(), x=x),
        ]
    rows.append(_row('train/total_steps', step.max()))
    return rows


_EP_RE = re.compile(r'Episode\s+(\d+):\s*reward=([-\d.eE+]+),\s*length=(\d+),'
                    r'\s*achievements=(\{.*\})')


def extract_eval(run_dir, **_):
    """eval_achievements.out -> per-achievement success rate (fraction of eval
    episodes that unlocked it at least once), Crafter score, mean length/reward."""
    path = Path(run_dir) / 'eval_achievements.out'
    eps = []
    with open(path) as f:
        for line in f:
            m = _EP_RE.search(line)
            if m:
                eps.append((float(m.group(2)), int(m.group(3)),
                            ast.literal_eval(m.group(4))))
    if not eps:
        raise ValueError('no episodes parsed')
    rows = []
    rates = []
    for a in ACHIEVEMENTS:
        r = float(np.mean([1.0 if e[2].get(a, 0) > 0 else 0.0 for e in eps]))
        rates.append(r)
        rows.append(_row('eval/success', r, key=a))
    rows += [
        _row('eval/crafter_score', crafter_score(rates)),
        _row('eval/n_achievements',
             np.mean([sum(1 for a in ACHIEVEMENTS if e[2].get(a, 0) > 0)
                      for e in eps])),
        _row('eval/length', np.mean([e[1] for e in eps])),
        _row('eval/reward', np.mean([e[0] for e in eps])),
        _row('eval/n_episodes', len(eps)),
    ]
    return rows


def extract_lift(run_dir, lift_min_count=20, **_):
    """vital_dynamics_results.pkl -> lift = P(behavior within horizon | vital=L)
    / P(behavior within horizon), per (vital, behavior, level). Level bins with
    fewer than ``lift_min_count`` steps are NaN (same mask as the per-net
    heatmap). Also stores the per-level step counts."""
    path = Path(run_dir) / 'vital_dynamics' / 'vital_dynamics_results.pkl'
    with open(path, 'rb') as f:
        d = pickle.load(f)
    st = d['achievement_rate_vs_vital']
    rows = []
    for vital, s in st.items():
        P, base, counts = np.asarray(s['P']), np.asarray(s['base']), \
            np.asarray(s['counts'])
        for lvl, c in zip(s['levels'], counts):
            rows.append(_row('lift/count', c, layer=vital, x=lvl))
        with np.errstate(invalid='ignore', divide='ignore'):
            L = P / base[:, None]
        L[:, counts < lift_min_count] = np.nan
        for ai, a in enumerate(s['ach']):
            for li, lvl in enumerate(s['levels']):
                rows.append(_row('lift/lift', L[ai, li], layer=vital, key=a,
                                 x=lvl))
        # Category-level lift (vital_dynamics BEHAVIOR_GROUPS: OR over members);
        # only in pkls written after 2026-12-17 — rerun step 3b for older nets.
        if 'groups' in s:
            with np.errstate(invalid='ignore', divide='ignore'):
                GL = np.asarray(s['gP']) / np.asarray(s['gbase'])[:, None]
            GL[:, counts < lift_min_count] = np.nan
            for gi, g in enumerate(s['groups']):
                for li, lvl in enumerate(s['levels']):
                    rows.append(_row('lift/group_lift', GL[gi, li],
                                     layer=vital, key=g, x=lvl))
    return rows


def extract_decode(run_dir, **_):
    """layer_decode_results.pkl -> per-layer mean / median held-out Manhattan
    error (tiles) and the layer order (as `x` = index in the pipeline order)."""
    path = Path(run_dir) / 'layer_decoder_results' / 'layer_decode_results.pkl'
    with open(path, 'rb') as f:
        d = pickle.load(f)
    order = list(d.get('ordered') or d['layer_fold_values'].keys())
    rows = []
    for i, ln in enumerate(order):
        v = np.asarray(d['layer_fold_values'][ln], float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        rows += [_row('decode/mean_err', v.mean(), layer=ln, x=i),
                 _row('decode/median_err', np.median(v), layer=ln, x=i)]
    return rows


def _dead_mask(tc, tol=0.0):
    """Dead unit = ReLU unit whose spatial tuning curve never exceeds `tol`
    (peak activation <= 0 everywhere). NOT cell_groups['dead']."""
    tc = np.asarray(tc, float).reshape(len(tc), -1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        peak = np.nanmax(tc, axis=1)
    return ~(peak > tol)


def extract_tuning(run_dir, ev_thresholds=(0.4,), **_):
    """tuning_results.pkl -> per layer: fraction of units with EV > thr (over
    ALL units and over ALIVE units), fraction dead, median EV/SI of alive units,
    and cell-type fractions (over all units)."""
    path = Path(run_dir) / 'tuning_results' / 'tuning_results.pkl'
    with open(path, 'rb') as f:
        d = pickle.load(f)
    layers = d['layers'] if 'layers' in d else d
    rows = []
    for ln, res in layers.items():
        if not isinstance(res, dict) or 'metrics' not in res:
            continue
        ev = np.asarray(res['metrics']['EVs'], float)
        si = np.asarray(res['metrics']['SI'], float)
        dead = _dead_mask(res['tuning_curves'])
        alive = ~dead
        n = len(ev)
        rows.append(_row('tuning/frac_dead', dead.mean(), layer=ln))
        rows.append(_row('tuning/n_units', n, layer=ln))
        for thr in ev_thresholds:
            hit = np.nan_to_num(ev, nan=-np.inf) > thr
            rows.append(_row(f'tuning/frac_ev_gt_{thr:g}', hit.mean(), layer=ln))
            rows.append(_row(f'tuning/frac_ev_gt_{thr:g}_alive',
                             hit[alive].mean() if alive.any() else np.nan,
                             layer=ln))
        # SI-EV coupling across units: do spatially selective units also
        # carry reliable (cross-validated) spatial tuning? Spearman (SI is
        # heavy-tailed), alive units only (dead units sit at SI=EV=0 and would
        # inflate the correlation), NaNs dropped.
        from scipy.stats import spearmanr, pearsonr
        ok = alive & np.isfinite(ev) & np.isfinite(si)
        if ok.sum() >= 10 and np.ptp(ev[ok]) > 0 and np.ptp(si[ok]) > 0:
            rows.append(_row('tuning/si_ev_spearman',
                             spearmanr(si[ok], ev[ok]).statistic, layer=ln))
            rows.append(_row('tuning/si_ev_pearson',
                             pearsonr(si[ok], ev[ok]).statistic, layer=ln))
        if alive.any():
            rows.append(_row('tuning/median_ev_alive', np.nanmedian(ev[alive]),
                             layer=ln))
            rows.append(_row('tuning/median_si_alive', np.nanmedian(si[alive]),
                             layer=ln))
        for g, mask in res.get('cell_groups', {}).items():
            rows.append(_row('tuning/celltype_frac',
                             np.asarray(mask, bool).mean(), layer=ln, key=g))
    return rows


def extract_manifold(run_dir, **_):
    """manifold_results.pkl -> per layer sRSA rho, Hill-fit params, SW median."""
    path = Path(run_dir) / 'manifold_results' / 'manifold_results.pkl'
    with open(path, 'rb') as f:
        d = pickle.load(f)
    rows = []
    for ln, res in d.items():
        if not isinstance(res, dict) or 'srsa_rho' not in res:
            continue
        rows.append(_row('manifold/srsa_rho', res['srsa_rho'], layer=ln))
        hf = res.get('hill_fit') or {}
        for k in ('x0', 'x_inf', 't_half', 'n'):
            if k in hf:
                rows.append(_row(f'manifold/hill_{k}', hf[k], layer=ln))
        if 'sw_median' in res:
            rows.append(_row('manifold/sw_median', res['sw_median'], layer=ln))
    return rows


def extract_coverage(run_dir, **_):
    """Occupancy (from tuning_results.pkl) -> pRNN-style coverage over the
    walkable tiles of the reconstructed world (same metric as the
    occupancy_vs_error figures) + number of distinct tiles visited.

    Caveat: the walkable mask is the generated terrain; the agent also walks on
    tiles it mines (stone -> path) and fixed_layout resamples trees, so some
    occupancy legitimately lands off-mask. Treat coverage as a relative index."""
    path = Path(run_dir) / 'tuning_results' / 'tuning_results.pkl'
    with open(path, 'rb') as f:
        d = pickle.load(f)
    occ = d.get('occupancy')
    if occ is None:
        raise ValueError('tuning_results.pkl has no occupancy (old pkl)')
    occ = np.asarray(occ, float)
    from decode_position import calculate_coverage
    mask = None
    try:
        from plot_trajectories import _extract_walkable_mask
        mask = _extract_walkable_mask(d.get('world_meta'))
    except Exception as e:  # crafter missing etc.
        print(f'    (walkable mask unavailable: {e})')
    cov = calculate_coverage(occ, mask)
    return [_row('coverage/coverage', cov['coverage']),
            _row('coverage/kl_uniform', cov['kl_uniform']),
            _row('coverage/n_visited', int((occ > 0).sum())),
            _row('coverage/off_mask_frac',
                 occ[~mask].sum() / occ.sum() if mask is not None else np.nan)]


EXTRACTORS = {
    'training': (extract_training, ['scores.jsonl']),
    'eval': (extract_eval, ['eval_achievements.out']),
    'lift': (extract_lift, ['vital_dynamics/vital_dynamics_results.pkl']),
    'decode': (extract_decode,
               ['layer_decoder_results/layer_decode_results.pkl']),
    'tuning': (extract_tuning, ['tuning_results/tuning_results.pkl']),
    'manifold': (extract_manifold, ['manifold_results/manifold_results.pkl']),
    'coverage': (extract_coverage, ['tuning_results/tuning_results.pkl']),
}


# =============================================================================
# Extraction driver (with per-net, per-source cache)
# =============================================================================

def _src_mtime(run_dir, rels):
    ts = [(Path(run_dir) / r).stat().st_mtime for r in rels
          if (Path(run_dir) / r).exists()]
    return max(ts) if ts else None


def extract(man, out_dir=None, sources=None, force=False, verbose=True,
            **params):
    """Build (or load from cache) the tidy table for every run in the manifest.

    ``params`` are forwarded to the extractors: bin_steps, lift_min_count,
    ev_thresholds. Changing a parameter needs force=True for that source (the
    cache key is the source mtime, not the params) -- the params used are stored
    in ``<out>/cache/params.json`` and a mismatch triggers a rebuild."""
    out_dir = Path(out_dir or default_out_dir(man))
    cache = out_dir / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    sources = list(sources or SOURCES)
    pfile = cache / 'params.json'
    pjson = json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in sorted(params.items())})
    if pfile.exists() and pfile.read_text() != pjson:
        if verbose:
            print('extract params changed -> rebuilding cache')
        force = True
    pfile.write_text(pjson)

    frames = []
    for r in man['runs']:
        tag = f"{r['group']}_seed{r['seed']}"
        for src in sources:
            fn, rels = EXTRACTORS[src]
            cfile = cache / f'{tag}__{src}.parquet'
            mt = _src_mtime(r['path'], rels)
            if mt is None:
                if verbose:
                    print(f'  [{tag}] {src}: source missing, skipped')
                continue
            if (not force and cfile.exists()
                    and cfile.stat().st_mtime >= mt):
                frames.append(pd.read_parquet(cfile))
                continue
            try:
                rows = fn(r['path'], **params)
            except Exception as e:
                print(f'  [{tag}] {src}: FAILED ({type(e).__name__}: {e})')
                continue
            df = pd.DataFrame(rows)
            df.insert(0, 'group', r['group'])
            df.insert(0, 'seed', r['seed'])
            df = df[COLUMNS]
            df.to_parquet(cfile, index=False)
            frames.append(df)
            if verbose:
                print(f'  [{tag}] {src}: {len(df)} rows')
    df = pd.concat(frames, ignore_index=True) if frames else \
        pd.DataFrame(columns=COLUMNS)
    df['group'] = pd.Categorical(df['group'], categories=man['groups'],
                                 ordered=True)
    df.to_parquet(out_dir / 'summary.parquet', index=False)
    return df


def default_out_dir(man):
    return Path(man['root']) / 'logdir' / '_across' / man['name']


# =============================================================================
# Statistics
# =============================================================================

def mean_sd(df, by):
    """Across-network mean / SD / n of `value`, grouped by `by` columns."""
    g = df.groupby(by, observed=True)['value']
    return g.agg(mean='mean', sd='std', n='count').reset_index()


def _holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pv[i])
        adj[i] = min(run, 1.0)
    out[ok] = adj
    return out


def paired_test(a, b, n_boot=10_000, seed=0):
    """Paired comparison of matched arrays a, b (same seed order). Returns dict
    with mean diff (a - b), bootstrap 95% CI, Wilcoxon p, paired-t p, Cohen d_z."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    n = len(d)
    out = {'n_pairs': n, 'diff_mean': np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan,
           'p_wilcoxon': np.nan, 'p_ttest': np.nan, 'cohen_dz': np.nan}
    if n < 2:
        return out
    out['diff_mean'] = d.mean()
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, n, size=(n_boot, n))].mean(1)
    out['ci_lo'], out['ci_hi'] = np.percentile(bs, [2.5, 97.5])
    if np.any(d != 0):
        try:
            out['p_wilcoxon'] = stats.wilcoxon(d).pvalue
        except ValueError:
            pass
        out['p_ttest'] = stats.ttest_rel(a, b).pvalue
        sd = d.std(ddof=1)
        out['cohen_dz'] = d.mean() / sd if sd > 0 else np.nan
    return out


def paired_frame(df, metric, ga, gb, index=('layer', 'key', 'x')):
    """Wide table of `metric` with one row per (index..., seed) and columns
    ga / gb, restricted to seeds present in both groups."""
    sub = df[df.metric == metric]
    idx = list(index) + ['seed']
    w = sub.pivot_table(index=idx, columns='group', values='value',
                        observed=True, dropna=False)
    if ga not in w or gb not in w:
        return pd.DataFrame()
    return w[[ga, gb]].dropna().reset_index()


def compare_groups(df, metric, groups, ref=None, family=None):
    """Paired tests of every non-reference group vs ``ref`` (default: groups[0])
    for each (layer, key, x) cell of `metric`. Holm-corrected within the metric
    (or within `family` if given). Returns a DataFrame."""
    ref = ref or groups[0]
    rows = []
    for g in groups:
        if g == ref:
            continue
        w = paired_frame(df, metric, g, ref)
        if w.empty:
            continue
        for cell, sub in w.groupby(['layer', 'key', 'x'], dropna=False):
            t = paired_test(sub[g].values, sub[ref].values)
            rows.append({'metric': metric, 'layer': cell[0], 'key': cell[1],
                         'x': cell[2], 'group': g, 'ref': ref,
                         'mean_group': sub[g].mean(), 'sd_group': sub[g].std(),
                         'mean_ref': sub[ref].mean(), 'sd_ref': sub[ref].std(),
                         **t})
    out = pd.DataFrame(rows)
    if not out.empty:
        out['family'] = family or metric
        out['p_wilcoxon_holm'] = np.nan
        for (_, g), idx in out.groupby(['family', 'group']).groups.items():
            out.loc[idx, 'p_wilcoxon_holm'] = _holm(out.loc[idx, 'p_wilcoxon'])
    return out


# Scalar/per-layer metrics that go into stats.csv by default.
STATS_METRICS = [
    'eval/crafter_score', 'eval/n_achievements', 'eval/length', 'eval/reward',
    'eval/success',
    'decode/mean_err', 'decode/median_err',
    'tuning/frac_ev_gt_0.4', 'tuning/frac_ev_gt_0.4_alive', 'tuning/frac_dead',
    'tuning/median_ev_alive', 'tuning/median_si_alive',
    'tuning/si_ev_spearman', 'tuning/si_ev_pearson',
    'manifold/srsa_rho', 'manifold/hill_x0', 'manifold/hill_x_inf',
    'manifold/hill_t_half', 'manifold/sw_median',
    'coverage/coverage', 'coverage/n_visited',
]


def final_training(df, frac=0.1):
    """Per-net mean of each train/* metric over the last `frac` of the common
    step range (bins present for every net), as metric 'train_final/<name>'."""
    tr = df[df.metric.str.startswith('train/') & df.x.notna()]
    if tr.empty:
        return pd.DataFrame(columns=COLUMNS)
    xmax = tr.groupby(['group', 'seed'], observed=True).x.max().min()
    tr = tr[(tr.x <= xmax) & (tr.x >= xmax * (1 - frac))]
    f = tr.groupby(['seed', 'group', 'metric'], observed=True).value.mean() \
        .reset_index()
    f['metric'] = f.metric.str.replace('train/', 'train_final/')
    f['layer'], f['key'], f['x'] = '', '', np.nan
    return f[COLUMNS]


def stats_table(df, groups, ref=None, metrics=None):
    """Paired-test table for all scalar/per-layer metrics + final training."""
    full = pd.concat([df, final_training(df)], ignore_index=True)
    ms = list(metrics or STATS_METRICS) + sorted(
        m for m in full.metric.unique() if m.startswith('train_final/')
        and m != 'train_final/n_episodes')
    parts = [compare_groups(full, m, groups, ref) for m in ms
             if (full.metric == m).any()]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# =============================================================================
# Plotting
# =============================================================================

def _plt():
    import matplotlib
    if not os.environ.get('DISPLAY') and 'ipykernel' not in sys.modules:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _despine(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _kfmt(x, pos=None):
    if abs(x) >= 1e6:
        return f'{x / 1e6:g}M'
    if abs(x) >= 1e3:
        return f'{x / 1e3:g}K'
    return f'{x:g}'


def _stars(p):
    if not np.isfinite(p):
        return ''
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def _save(fig, out_dir, name, fmts):
    import plot_presentable as pp
    paths = pp.save(fig, Path(out_dir) / name, exts=tuple(fmts), dpi=300)
    _plt().close(fig)
    return paths


def _group_label(g, n):
    return f'{g} (n={n})'


def common_max_step(df):
    """Largest bin centre reached by EVERY net (so the across-net mean never
    changes composition along x)."""
    tr = df[df.metric.str.startswith('train/') & df.x.notna()]
    return tr.groupby(['group', 'seed'], observed=True).x.max().min()


def plot_training_curves(df, man, metrics=None, show_seeds=True,
                         max_step='common'):
    """Mean +/- 1 SD across networks (band) per group vs env steps, with thin
    per-seed lines. max_step='common' (default) truncates at the step range
    every net reached; None = no truncation (bins still need >= 2 nets)."""
    plt = _plt()
    import matplotlib.ticker as mt
    metrics = metrics or [('train/n_achievements', 'Achievements / episode'),
                          ('train/length', 'Episode length (steps)'),
                          ('train/score', 'Episode score'),
                          ('train/crafter_score', 'Crafter score (%)')]
    fig, axes = plt.subplots(1, len(metrics),
                             figsize=(3.4 * len(metrics), 2.9))
    axes = np.atleast_1d(axes)
    if max_step == 'common':
        max_step = common_max_step(df)
    for ax, (m, lab) in zip(axes, metrics):
        sub = df[df.metric == m]
        if max_step:
            sub = sub[sub.x <= max_step]
        for g in man['groups']:
            sg = sub[sub.group == g]
            if sg.empty:
                continue
            c = man['colors'][g]
            if show_seeds:
                for _, s in sg.groupby('seed'):
                    s = s.sort_values('x')
                    ax.plot(s.x, s.value, color=c, lw=0.5, alpha=0.25)
            ms = mean_sd(sg, ['x']).sort_values('x')
            ms = ms[ms.n >= 2]
            ax.plot(ms.x, ms['mean'], color=c, lw=1.8,
                    label=_group_label(g, sg.seed.nunique()))
            ax.fill_between(ms.x, ms['mean'] - ms.sd, ms['mean'] + ms.sd,
                            color=c, alpha=0.2, lw=0)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel('Environment steps')
        ax.xaxis.set_major_formatter(mt.FuncFormatter(_kfmt))
        ax.set_ylim(bottom=0)
        _despine(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Training (mean ± 1 SD across networks; thin = seeds)',
                 fontsize=10)
    fig.tight_layout()
    return fig


def _offsets(n, width=0.7):
    if n == 1:
        return np.zeros(1)
    return np.linspace(-width / 2, width / 2, n) * (1 - 1 / n)


def plot_eval_achievements(df, man, stats=None, sort='tier'):
    """Per-achievement eval success rate: grouped bars = mean across networks,
    error bars = +/- 1 SD, dots = individual networks. Stars = paired Wilcoxon
    (Holm across achievements) vs the reference group."""
    plt = _plt()
    try:
        from plot_training import ACHIEVEMENT_TIERS
    except Exception:
        ACHIEVEMENT_TIERS = {}
    sub = df[df.metric == 'eval/success']
    ms = mean_sd(sub, ['key', 'group'])
    overall = ms.groupby('key').mean(numeric_only=True)['mean']
    names = sorted(ACHIEVEMENTS, key=lambda a: (ACHIEVEMENT_TIERS.get(a, 99),
                                                -overall.get(a, 0)))
    G = man['groups']
    off = _offsets(len(G))
    bw = 0.8 / len(G)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    xi = np.arange(len(names))
    for gi, g in enumerate(G):
        mg = ms[ms.group == g].set_index('key').reindex(names)
        c = man['colors'][g]
        n = sub[sub.group == g].seed.nunique()
        ax.bar(xi + off[gi], mg['mean'] * 100, bw, color=c, alpha=0.75,
               yerr=mg['sd'] * 100, error_kw={'lw': 0.8, 'capsize': 1.5},
               label=_group_label(g, n))
        pts = sub[sub.group == g]
        for a_i, a in enumerate(names):
            v = pts[pts.key == a].value.values * 100
            ax.scatter(np.full(len(v), xi[a_i] + off[gi]), v, s=4, color='k',
                       alpha=0.5, lw=0, zorder=3)
    if stats is not None and not stats.empty and len(G) == 2:
        st = stats[stats.metric == 'eval/success'].set_index('key')
        for a_i, a in enumerate(names):
            if a in st.index:
                s = _stars(st.loc[a, 'p_wilcoxon_holm'])
                if s and s != 'n.s.':
                    ax.text(xi[a_i], 103, s, ha='center', fontsize=8)
    ax.set_xticks(xi)
    ax.set_xticklabels([a.replace('_', ' ') for a in names], rotation=60,
                       ha='right', fontsize=7)
    ax.set_ylim(0, 108)
    ax.set_ylabel('Success rate (% eval episodes)')
    ax.set_title('Eval achievement success (mean ± 1 SD across networks; '
                 'dots = networks; * paired Wilcoxon, Holm)', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    _despine(ax)
    fig.tight_layout()
    return fig


def paired_panel(ax, df, man, metric, layer='', key='', ylabel=None,
                 stats=None, title=None):
    """One scalar metric: per-seed dots per group joined across groups by a
    grey line (same seed), mean +/- 1 SD marker, paired p-value in the title."""
    sub = df[(df.metric == metric) & (df.layer == layer) & (df.key == key)]
    G = man['groups']
    w = sub.pivot_table(index='seed', columns='group', values='value',
                        observed=True)
    for seed, row in w.iterrows():
        xs = [i for i, g in enumerate(G) if g in row and np.isfinite(row[g])]
        ax.plot(xs, [row[G[i]] for i in xs], color='0.7', lw=0.6, zorder=1)
    for i, g in enumerate(G):
        if g not in w:
            continue
        v = w[g].dropna().values
        ax.scatter(np.full(len(v), i), v, s=14, color=man['colors'][g],
                   alpha=0.8, lw=0, zorder=2)
        ax.errorbar(i + 0.18, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0,
                    fmt='o', color='k', ms=4, capsize=3, lw=1.2, zorder=3)
    ax.set_xticks(range(len(G)))
    ax.set_xticklabels(G)
    ax.set_xlim(-0.5, len(G) - 0.5)
    ax.set_ylabel(ylabel or metric.split('/')[-1])
    t = title or (f'{metric.split("/")[-1]}' + (f' [{layer}]' if layer else ''))
    if stats is not None and not stats.empty:
        s = stats[(stats.metric == metric) & (stats.layer == layer)
                  & (stats.key == key)]
        if len(s) == 1:
            r = s.iloc[0]
            t += f'\nΔ({r.group}−{r.ref})={r.diff_mean:.2g}, p={r.p_wilcoxon:.2g}' \
                 f'\n95% CI [{r.ci_lo:.2g}, {r.ci_hi:.2g}]'
    ax.set_title(t, fontsize=8)
    _despine(ax)


def plot_scalar_grid(df, man, items, stats=None, ncols=4, suptitle=None):
    """Grid of paired_panel()s. items = list of (metric, layer, key, ylabel)."""
    plt = _plt()
    items = [it for it in items
             if ((df.metric == it[0]) & (df.layer == it[1])).any()]
    if not items:
        return None
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, len(items)),
                             figsize=(2.6 * min(ncols, len(items)),
                                      2.9 * nrows), squeeze=False)
    for ax, (m, l, k, yl) in zip(axes.flat, items):
        paired_panel(ax, df, man, m, l, k, yl, stats)
    for ax in list(axes.flat)[len(items):]:
        ax.axis('off')
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    return fig


def plot_by_layer(df, man, metric, ylabel, stats=None, layers=None,
                  show_seeds=True, pct=False, title=None):
    """Metric across layers: per group mean +/- 1 SD (errorbars, joined by a
    line), thin per-seed lines, and paired-difference stars (Holm across
    layers) when there are exactly two groups."""
    plt = _plt()
    try:
        from compare_conditions import _order_layers, _pretty_layer
    except Exception:
        _order_layers, _pretty_layer = sorted, (lambda s: s)
    sub = df[df.metric == metric].copy()
    if sub.empty:
        return None
    if pct:
        sub['value'] = sub['value'] * 100
    layers = layers or _order_layers(list(sub.layer.unique()))
    sub = sub[sub.layer.isin(layers)]
    li = {l: i for i, l in enumerate(layers)}
    G = man['groups']
    off = _offsets(len(G), 0.3)
    fig, ax = plt.subplots(figsize=(max(3.0, 0.62 * len(layers) + 1.5), 3.0))
    for gi, g in enumerate(G):
        sg = sub[sub.group == g]
        if sg.empty:
            continue
        c = man['colors'][g]
        if show_seeds:
            for _, s in sg.groupby('seed'):
                s = s.assign(i=s.layer.map(li)).sort_values('i')
                ax.plot(s.i + off[gi], s.value, color=c, lw=0.5, alpha=0.25)
        ms = mean_sd(sg, ['layer'])
        ms = ms.assign(i=ms.layer.map(li)).sort_values('i')
        ax.errorbar(ms.i + off[gi], ms['mean'], yerr=ms.sd, color=c, lw=1.6,
                    marker='o', ms=4, capsize=2.5,
                    label=_group_label(g, sg.seed.nunique()))
    if stats is not None and not stats.empty and len(G) == 2:
        st = stats[stats.metric == metric].set_index('layer')
        top = ax.get_ylim()[1]
        for l in layers:
            if l in st.index:
                s = _stars(st.loc[l, 'p_wilcoxon_holm'])
                if s and s != 'n.s.':
                    ax.text(li[l], top, s, ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([_pretty_layer(l) for l in layers], rotation=45,
                       ha='right', fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title or f'{ylabel}\n(mean ± 1 SD across networks; '
                 f'* paired Wilcoxon, Holm)', fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _despine(ax)
    fig.tight_layout()
    return fig


def plot_lift_lines(df, man, behaviors=None, vitals=None, clip=(1 / 8, 8),
                    min_nets=3):
    """Achievement lift vs vital level, rows = behaviors, cols = vitals.
    Averaged in log2 space (lift is a ratio: 0.5x and 2x are symmetric), so the
    line is the geometric mean across networks and the band is +/- 1 SD of
    log2 lift. Lift values are clipped to `clip` before the log (a behavior
    never seen at a level has lift 0). Levels with < `min_nets` defined nets in
    a group are not drawn."""
    plt = _plt()
    try:
        from vital_dynamics import SUBSET_ACHIEVEMENTS, VITALS
    except Exception:
        SUBSET_ACHIEVEMENTS = ['collect_drink', 'sleep', 'make_wood_pickaxe',
                               'make_wood_sword']
        VITALS = ['health', 'food', 'drink', 'energy']
    behaviors = behaviors or SUBSET_ACHIEVEMENTS
    vitals = vitals or VITALS
    sub = df[df.metric == 'lift/lift'].copy()
    sub['value'] = np.log2(np.clip(sub.value, *clip))
    fig, axes = plt.subplots(len(behaviors), len(vitals),
                             figsize=(2.4 * len(vitals), 1.9 * len(behaviors)),
                             sharex=True, sharey=True, squeeze=False)
    for r, b in enumerate(behaviors):
        for c, v in enumerate(vitals):
            ax = axes[r, c]
            ax.axhline(0, color='0.6', lw=0.6, ls='--')
            s = sub[(sub.key == b) & (sub.layer == v)]
            for g in man['groups']:
                ms = mean_sd(s[s.group == g].dropna(subset=['value']), ['x'])
                ms = ms[ms.n >= min_nets].sort_values('x')
                col = man['colors'][g]
                ax.plot(ms.x, ms['mean'], color=col, lw=1.4,
                        label=g if (r, c) == (0, 0) else None)
                ax.fill_between(ms.x, ms['mean'] - ms.sd, ms['mean'] + ms.sd,
                                color=col, alpha=0.2, lw=0)
            if r == 0:
                ax.set_title(v, fontsize=9)
            if c == 0:
                ax.set_ylabel(f'{b.replace("_", " ")}\nlog2 lift', fontsize=8)
            if r == len(behaviors) - 1:
                ax.set_xlabel('vital level')
            _despine(ax)
    axes[0, 0].set_xticks([0, 3, 6, 9])
    yt = np.log2([0.25, 0.5, 1, 2, 4])
    axes[0, 0].set_yticks(yt)
    axes[0, 0].set_yticklabels(['¼', '½', '1', '2', '4'])
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle('p(behavior soon | vital) / p(behavior): geometric mean ± 1 SD '
                 '(log2) across networks', fontsize=9)
    fig.tight_layout()
    return fig


def plot_lift_heatmaps(df, man, vitals=None, clip=(0.5, 2.0), min_nets=3,
                       metric='lift/lift'):
    """Geometric-mean lift heatmaps (rows = behaviors, cols = vital level), one
    row of panels per group plus a log2(group / ref) difference row when there
    are two groups. Cells with < `min_nets` defined networks are grey. Rows are
    ordered by behavior category (vital_dynamics.BEHAVIOR_GROUPS: +food,
    +drink, +energy, gather, build, tools, weapons, combat) with separators and
    category-colored labels. `metric='lift/group_lift'` plots the category-level
    lift (one row per category) instead."""
    plt = _plt()
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    try:
        from vital_dynamics import VITALS, order_by_group, _decorate_groups
    except Exception:
        VITALS = ['health', 'food', 'drink', 'energy']
        order_by_group = _decorate_groups = None
    vitals = vitals or VITALS
    sub = df[df.metric == metric].copy()
    if sub.empty:
        return None
    sub['value'] = np.log2(np.clip(sub.value, 1 / 8, 8))
    behs = sorted(sub.key.unique())
    spans = None
    if order_by_group is not None:
        order, spans = order_by_group(behs)
        behs = [behs[i] for i in order]
    levels = np.arange(10)
    G = man['groups']
    rows = list(G) + (['diff'] if len(G) == 2 else [])
    fig, axes = plt.subplots(len(rows), len(vitals),
                             figsize=(2.6 * len(vitals), 0.22 * len(behs) *
                                      len(rows) + 1.0),
                             squeeze=False)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('0.85')
    means = {}
    for g in G:
        sg = sub[sub.group == g].dropna(subset=['value'])
        ms = mean_sd(sg, ['layer', 'key', 'x'])
        ms.loc[ms.n < min_nets, 'mean'] = np.nan
        means[g] = ms
    for ri, rname in enumerate(rows):
        for ci, v in enumerate(vitals):
            ax = axes[ri, ci]
            M = np.full((len(behs), len(levels)), np.nan)
            if rname == 'diff':
                a = means[G[1]].set_index(['layer', 'key', 'x'])['mean']
                b = means[G[0]].set_index(['layer', 'key', 'x'])['mean']
                dd = (a - b).dropna()
            for bi, bname in enumerate(behs):
                for lv in levels:
                    k = (v, bname, float(lv))
                    if rname == 'diff':
                        M[bi, lv] = dd.get(k, np.nan)
                    else:
                        s = means[rname].set_index(['layer', 'key', 'x'])['mean']
                        M[bi, lv] = s.get(k, np.nan)
            if rname == 'diff':
                dc = plt.get_cmap('PuOr_r').copy()
                dc.set_bad('0.85')
                im = ax.imshow(M, aspect='auto', cmap=dc, vmin=-1, vmax=1)
            else:
                im = ax.imshow(np.clip(2.0 ** M, *clip), aspect='auto',
                               cmap=cmap, norm=LogNorm(*clip))
            ax.set_xticks([0, 9])
            if ci == 0:
                ax.set_yticks(range(len(behs)))
                ax.set_yticklabels([b.replace('_', ' ') for b in behs],
                                   fontsize=6)
                ax.set_ylabel(rname if rname != 'diff'
                              else f'log2 {G[1]}/{G[0]}', fontsize=9)
            else:
                ax.set_yticks([])
            if ri == 0:
                ax.set_title(v, fontsize=9)
            if ci == len(vitals) - 1:
                fig.colorbar(im, ax=ax, fraction=0.05)
    what = 'Category' if metric == 'lift/group_lift' else 'Achievement'
    fig.suptitle(f'{what} lift: geometric mean across networks '
                 f'(grey = < {min_nets} nets with data)', fontsize=9)
    fig.tight_layout()
    if spans is not None:
        # Category rows need no category name; behavior rows get one, which
        # sits where the condition ylabel was -> push that ylabel further left.
        label = metric != 'lift/group_lift'
        for ri in range(len(rows)):
            n_txt = len(fig.texts)
            _decorate_groups(fig, axes[ri], spans, label_groups=label,
                             fontsize=6)
            if label:
                rend = fig.canvas.get_renderer()
                x0 = min(t.get_window_extent(rend).x0
                         for t in fig.texts[n_txt:])
                ax0 = axes[ri, 0]
                xa = ax0.transAxes.inverted().transform((x0 - 10, 0))[0]
                ax0.yaxis.set_label_coords(xa, 0.5)
    return fig


# =============================================================================
# 2-D factorial grid (e.g. weight decay x L1) heatmaps
# =============================================================================

# (metric, layer, key, label, lower_is_better). lower_is_better=None marks a
# representation metric with no "better" direction: plain higher/lower colors.
# Items with no data are skipped.
GRID_ITEMS = [
    ('train_final/score', '', '', 'train score (last 10%)', False),
    ('train_final/crafter_score', '', '', 'train Crafter score (%)', False),
    ('eval/crafter_score', '', '', 'eval Crafter score (%)', False),
    ('eval/reward', '', '', 'eval reward', False),
    ('eval/length', '', '', 'eval episode length', None),
    ('decode/mean_err', 'dyn/deter', '', 'decode err deter (tiles)', True),
    ('decode/mean_err', 'dyn/stoch', '', 'decode err stoch (tiles)', True),
    ('tuning/frac_ev_gt_0.4_alive', 'dyn/deter', '', '% tuned deter (alive)', None),
    ('tuning/frac_ev_gt_0.4_alive', 'dyn/stoch', '', '% tuned stoch (alive)', None),
    ('tuning/frac_dead', 'dyn/deter', '', '% dead deter', None),
    ('tuning/frac_dead', 'dyn/stoch', '', '% dead stoch', None),
    ('tuning/median_si_alive', 'dyn/deter', '', 'median SI deter', None),
    ('manifold/srsa_rho', 'dyn/deter', '', 'sRSA ρ deter', None),
    ('manifold/sw_median', 'dyn/deter', '', 'SW dist deter', None),
    ('coverage/coverage', '', '', 'coverage', None),
]


def grid_matrices(df, man, metric, layer='', key='', ref=None):
    """Per grid cell: across-net mean, SD, n, and the PAIRED difference from the
    reference group (mean over seeds present in both of value_cell - value_ref,
    so seed/world effects cancel). Arrays are (len(y), len(x)); NaN = no data."""
    grid = man['grid']
    ny, nx = len(grid['y']['values']), len(grid['x']['values'])
    mean, sd, n, delta = (np.full((ny, nx), np.nan) for _ in range(4))
    sub = df[(df.metric == metric) & (df.layer == layer) & (df.key == key)]
    w = sub.pivot_table(index='seed', columns='group', values='value',
                        observed=True)
    ref = ref or man['groups'][0]
    for g, (yi, xi) in grid['cells'].items():
        if g not in w:
            continue
        v = w[g].dropna()
        if not len(v):
            continue
        mean[yi, xi] = v.mean()
        sd[yi, xi] = v.std(ddof=1) if len(v) > 1 else np.nan
        n[yi, xi] = len(v)
        if ref in w:
            d = (w[g] - w[ref]).dropna()
            if len(d):
                delta[yi, xi] = d.mean()
    return {'mean': mean, 'sd': sd, 'n': n, 'delta': delta}


def _fmt(v):
    if not np.isfinite(v):
        return ''
    a = abs(v)
    return f'{v:.0f}' if a >= 100 else f'{v:.1f}' if a >= 10 else \
        f'{v:.2f}' if a >= 0.1 else f'{v:.2g}'


def plot_grid_heatmaps(df, man, items=None, mode='mean', ref=None, ncols=4,
                       min_nets=1):
    """One heatmap per metric over the 2-D grid (rows = y factor, cols = x
    factor, smallest value bottom-left). mode='mean': across-net mean, cell text
    'mean ±SD' (+ n when below the full seed count); sequential colormap,
    reversed for lower-is-better metrics so brighter = better (direction-free
    representation metrics: brighter = higher). mode='delta': paired difference
    vs the reference group (outlined), diverging colormap centred on 0 with
    red = better than ref (direction-free metrics: red = higher). Cells with < `min_nets`
    nets are grey. Percent metrics (frac_*) are shown x100."""
    grid = man.get('grid')
    if not grid:
        return None
    plt = _plt()
    from matplotlib.patches import Rectangle
    ref = ref or man['groups'][0]
    items = [it for it in (items or GRID_ITEMS)
             if ((df.metric == it[0]) & (df.layer == it[1])
                 & (df.key == it[2])).any()]
    if not items:
        return None
    xv, yv = grid['x']['values'], grid['y']['values']
    n_full = df.groupby('group', observed=True).seed.nunique().max()
    ncols = min(ncols, len(items))
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.0 * nrows),
                             squeeze=False)
    for ax, (m, l, k, lab, lower_better) in zip(axes.flat, items):
        G = grid_matrices(df, man, m, l, k, ref)
        scale = 100.0 if 'frac_' in m else 1.0
        M = (G['delta'] if mode == 'delta' else G['mean']) * scale
        M = np.where(G['n'] >= min_nets, M, np.nan)
        if mode == 'delta':
            vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
            vmax = vmax or 1.0
            # red = better than ref (or higher, for direction-free metrics)
            cmap = plt.get_cmap('RdBu' if lower_better else 'RdBu_r').copy()
            vmin = -vmax
        else:
            cmap = plt.get_cmap('viridis_r' if lower_better else 'viridis').copy()
            vmin = vmax = None
        cmap.set_bad('0.85')
        im = ax.imshow(M, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                       aspect='auto')
        lo, hi = im.get_clim()
        for yi in range(len(yv)):
            for xi in range(len(xv)):
                v = M[yi, xi]
                if not np.isfinite(v):
                    continue
                if mode == 'delta':
                    txt = ('ref' if (yi, xi) == grid['cells'].get(ref)
                           else ('+' if v > 0 else '') + _fmt(v))
                else:
                    s = G['sd'][yi, xi] * scale
                    txt = _fmt(v) + (f'\n±{_fmt(s)}' if np.isfinite(s) else '')
                nn = G['n'][yi, xi]
                if np.isfinite(nn) and nn < n_full:
                    txt += f'\n(n={int(nn)})'
                # dark text on light cells, light text on dark cells
                rgba = im.cmap(im.norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(xi, yi, txt, ha='center', va='center', fontsize=6,
                        color='k' if lum > 0.5 else 'w')
        if ref in grid['cells']:
            ry, rx = grid['cells'][ref]
            ax.add_patch(Rectangle((rx - 0.5, ry - 0.5), 1, 1, fill=False,
                                   ec='k', lw=1.5))
        ax.set_xticks(range(len(xv)))
        ax.set_xticklabels([f'{v:g}' for v in xv], fontsize=7)
        ax.set_yticks(range(len(yv)))
        ax.set_yticklabels([f'{v:g}' for v in yv], fontsize=7)
        ax.set_xlabel(grid['x']['name'], fontsize=8)
        ax.set_ylabel(grid['y']['name'], fontsize=8)
        unit = ' (%)' if scale == 100 and '%' not in lab else ''
        tag = {True: ' (↓ better)', False: ' (↑ better)'}.get(lower_better, '')
        ax.set_title(('Δ ' if mode == 'delta' else '') + lab + unit + tag,
                     fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[len(items):]:
        ax.axis('off')
    if mode == 'delta':
        sup = (f'Paired difference vs {ref} (outlined), mean over seeds; '
               'red = better (↑/↓ better panels) or higher (others)')
    else:
        sup = (f'Across-network mean ±SD (n={n_full} seeds per cell unless '
               'marked); outlined = ' + ref)
    fig.suptitle(sup, fontsize=9)
    fig.tight_layout()
    return fig


# =============================================================================
# Run everything
# =============================================================================

def make_all(df, man, out_dir, fmts=('svg', 'png'), ref=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    G = man['groups']
    ts = df[df.metric == 'train/total_steps']
    if len(ts) and ts.value.max() > 1.1 * ts.value.min():
        long = ts[ts.value > 1.1 * ts.value.min()]
        print("  WARNING training length differs across nets (eval/decode/"
              "tuning/manifold use each net's final ckpt): "
              + ', '.join(f'{r.group} seed{r.seed}={r.value / 1e6:.2f}M'
                          for r in long.itertuples())
              + f' vs min {ts.value.min() / 1e6:.2f}M. Consider '
              '--exclude_seeds for a matched-length sensitivity check.')
    st = stats_table(df, G, ref)
    if not st.empty:
        st.to_csv(out_dir / 'stats.csv', index=False)
        print(f'  wrote {out_dir / "stats.csv"} ({len(st)} tests)')
    full = pd.concat([df, final_training(df)], ignore_index=True)
    written = []

    def emit(fig, name):
        if fig is not None:
            written.extend(_save(fig, out_dir, name, fmts))

    if df.metric.str.startswith('train/').any():
        emit(plot_training_curves(df, man), 'training_curves')
        emit(plot_scalar_grid(full, man, [
            ('train_final/n_achievements', '', '', 'achievements / ep'),
            ('train_final/length', '', '', 'episode length'),
            ('train_final/score', '', '', 'score'),
            ('train_final/crafter_score', '', '', 'Crafter score (%)')],
            st, suptitle='End of training (last 10% of steps)'),
            'training_final_paired')
    if (df.metric == 'eval/success').any():
        emit(plot_eval_achievements(df, man, st), 'eval_achievements')
        emit(plot_scalar_grid(df, man, [
            ('eval/crafter_score', '', '', 'Crafter score (%)'),
            ('eval/n_achievements', '', '', 'achievements / ep'),
            ('eval/length', '', '', 'episode length'),
            ('eval/reward', '', '', 'reward')], st,
            suptitle='Eval summary (dots = networks, lines join seeds)'),
            'eval_summary_paired')
    if (df.metric == 'lift/lift').any():
        emit(plot_lift_lines(df, man), 'lift_lines_subset')
        emit(plot_lift_heatmaps(df, man), 'lift_heatmaps')
    if (df.metric == 'lift/group_lift').any():
        emit(plot_lift_heatmaps(df, man, metric='lift/group_lift'),
             'lift_heatmaps_grouped')
    if (df.metric == 'decode/mean_err').any():
        emit(plot_by_layer(df, man, 'decode/mean_err',
                           'Decode error (Manhattan tiles)', st),
             'decode_by_layer')
    for thr_metric, lab in [
            ('tuning/frac_ev_gt_0.4_alive', '% tuned (EV>0.4), alive units'),
            ('tuning/frac_ev_gt_0.4', '% tuned (EV>0.4), all units'),
            ('tuning/frac_dead', '% dead units')]:
        if (df.metric == thr_metric).any():
            emit(plot_by_layer(df, man, thr_metric, lab, st, pct=True),
                 thr_metric.replace('tuning/', 'tuning_by_layer_')
                 .replace('.', 'p'))  # pp.save splits on '.'
    si_items = [(m, ln, '', lab)
                for ln in sorted(df[df.metric == 'tuning/si_ev_spearman']
                                 .layer.unique(), reverse=True)
                for m, lab in [('tuning/si_ev_spearman', 'Spearman ρ(SI, EV)'),
                               ('tuning/median_si_alive', 'median SI (alive)'),
                               ('tuning/median_ev_alive', 'median EV (alive)')]]
    emit(plot_scalar_grid(df, man, si_items, st, ncols=3,
                          suptitle='SI–EV coupling per network (alive units)'),
         'tuning_si_ev_paired')
    man_items = []
    for ln in sorted(df[df.metric == 'manifold/srsa_rho'].layer.unique()):
        man_items += [('manifold/srsa_rho', ln, '', 'sRSA ρ'),
                      ('manifold/hill_x0', ln, '', 'Hill dh₀'),
                      ('manifold/hill_x_inf', ln, '', 'Hill dh∞'),
                      ('manifold/hill_t_half', ln, '', 'Hill dx½ (tiles)'),
                      ('manifold/sw_median', ln, '', 'SW dist (median)')]
    emit(plot_scalar_grid(df, man, man_items, st, ncols=5,
                          suptitle='Representational geometry'),
         'manifold_paired')
    emit(plot_scalar_grid(df, man, [
        ('coverage/coverage', '', '', 'coverage'),
        ('coverage/n_visited', '', '', 'tiles visited')], st, ncols=2,
        suptitle='Occupancy (confound check)'), 'coverage_paired')
    if man.get('grid'):
        emit(plot_grid_heatmaps(full, man, mode='mean', ref=ref),
             'grid_heatmaps')
        emit(plot_grid_heatmaps(full, man, mode='delta', ref=ref),
             'grid_heatmaps_delta')
    print(f'  wrote {len(written)} figure files to {out_dir}')
    return st, written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', default=None,
                    help='output dir (default logdir/_across/<manifest name>)')
    ap.add_argument('--sources', nargs='+', default=SOURCES, choices=SOURCES)
    ap.add_argument('--force', action='store_true', help='ignore the cache')
    ap.add_argument('--bin_steps', type=int, default=50_000)
    ap.add_argument('--lift_min_count', type=int, default=20)
    ap.add_argument('--ev_thresholds', type=float, nargs='+', default=[0.4])
    ap.add_argument('--ref', default=None, help='reference group (default: '
                    'first in manifest groups)')
    ap.add_argument('--fmts', nargs='+', default=['svg', 'png'])
    ap.add_argument('--exclude_seeds', type=int, nargs='+', default=[],
                    help='drop these seeds (all groups), e.g. for a '
                    'matched-training-length sensitivity check; adds to the '
                    "manifest's exclude_seeds")
    ap.add_argument('--check', action='store_true',
                    help='only print the availability table')
    import plot_presentable as pp
    pp.add_presentable_arg(ap)
    args = ap.parse_args()
    pp.maybe_apply(args)
    man = load_manifest(args.manifest)
    if args.exclude_seeds:
        man['runs'] = [r for r in man['runs']
                       if r['seed'] not in set(args.exclude_seeds)]
        man['exclude_seeds'] = sorted(set(man['exclude_seeds'])
                                      | set(args.exclude_seeds))
    check_manifest(man)
    if args.check:
        return
    out = Path(args.out or default_out_dir(man))
    df = extract(man, out, sources=args.sources, force=args.force,
                 bin_steps=args.bin_steps, lift_min_count=args.lift_min_count,
                 ev_thresholds=tuple(args.ev_thresholds))
    st, written = make_all(df, man, out, fmts=args.fmts, ref=args.ref)
    try:
        from run_info import log_run_info
        log_run_info(str(out), 'across_nets', vars(args), outputs=written,
                     extra={'manifest': man['manifest_path'],
                            'n_runs': len(man['runs'])})
    except Exception as e:
        print(f'  (run_info not logged: {e})')


if __name__ == '__main__':
    main()
