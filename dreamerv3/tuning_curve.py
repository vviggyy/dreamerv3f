"""
Spatial tuning curve analysis for DreamerV3 world model representations.

Classifies neurons into spatial cell types (place cells, border cells, HD cells,
etc.) using tuning curves and derived metrics, following the approach in the pRNN
repo (TuningCurveAnalysis.py). Uses pynapple for tuning curve and mutual
information computations.

Usage:
  # Full analysis (all layers, parallel):
  python dreamerv3/tuning_curve.py \
    --data ./logdir/crafter_small_1m/trajectories \
    --save ./logdir/crafter_small_1m/tuning_results \
    --n_jobs -1

  # With held-out data for EV reliability:
  python dreamerv3/tuning_curve.py \
    --data ./logdir/.../trajectories_train \
    --test_data ./logdir/.../trajectories_test \
    --save ./logdir/.../tuning_results

  # Filter specific layers:
  python dreamerv3/tuning_curve.py \
    --data ./logdir/.../trajectories \
    --save ./results --layers dyn/deter dyn/stoch

  # Interactive viewer from precomputed results (no recomputation):
  python dreamerv3/tuning_curve.py --from_pkl tuning_results.pkl
  python dreamerv3/tuning_curve.py --from_pkl tuning_results.pkl --layers dyn/deter
"""

import argparse
import gc
import pickle
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pynapple as nap
import plot_presentable as pp
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter, label, maximum_filter, convolve
from scipy.signal import correlate2d
def _tc_cmap(world_bg=False):
    """Black->red colormap for tuning curves. Firing ramps from black (low) to
    bright red/orange (peak) so active fields stand out.

    NaN/masked (unvisited) bins: by default dark grey, which keeps the eye on the
    visited region. With ``world_bg=True`` they are left TRANSPARENT (alpha 0) so
    a faint Crafter world map drawn behind the tuning map shows through on
    unvisited tiles — same treatment as the occupancy_fullset figures."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'kr', ['black', '#cc0000', '#ff3b00', '#ff8a00']).copy()
    if world_bg:
        cmap.set_bad(alpha=0.0)  # unvisited -> transparent (world shows through)
    else:
        cmap.set_bad('#4d4d4d')  # dark grey for unvisited bins
    return cmap


def _draw_tuning_map(ax, tc, world_img=None, native=False, **imshow_kw):
    """Draw one neuron's 2D tuning map on ``ax``. When ``world_img`` is given, the
    faint Crafter world map is drawn behind it and unvisited (NaN) tiles are left
    transparent so the terrain shows through — identical to the occupancy_fullset
    style. Extent/orientation mirror plot_population_tuning_map so the world and
    the tuning map share one tile frame. Returns the tuning-map image handle
    (for colorbars).

    ``native``: orientation of the y-axis.
      - False (default): the y-up "tuning" frame (origin='lower') used by the
        decode/occupancy overlays — a vertical reflection of gameplay.
      - True: Crafter's native gameplay orientation (y increases downward,
        origin='upper'). The caller MUST render ``world_img`` with
        ``_render_world_img(..., frame='native')`` so the terrain matches.
    """
    nx, ny = tc.shape
    if native:
        extent = [-0.5, nx - 0.5, ny - 0.5, -0.5]   # y increases downward
        tc_origin = 'upper'
    else:
        extent = [-0.5, nx - 0.5, -0.5, ny - 0.5]   # y increases upward
        tc_origin = 'lower'
    if world_img is not None:
        ax.imshow(world_img, origin='upper', aspect='equal', extent=extent,
                  alpha=0.4, zorder=0)
    return ax.imshow(np.ma.masked_invalid(tc.T), origin=tc_origin,
                     interpolation='nearest',
                     cmap=_tc_cmap(world_bg=world_img is not None),
                     aspect='equal', extent=extent, zorder=1, **imshow_kw)


# Reuse data loading from decode_position
from run_info import log_run_info
from decode_position import (
    LAYER_ORDER,
    _prepare_single_layer,
    filter_stuck_episodes,
    load_episodes,
    prepare_data,
    prepare_data_layers,
)


def _discover_layer_names(episodes):
    """Return sorted list of act/* layer names without loading activations."""
    keys = set()
    for ep in episodes:
        keys.update(k[len('act/'):] for k in ep if k.startswith('act/'))
    return sorted(keys)


def _strip_heavy_keys(episodes):
    """Drop image data from episodes in-place to free memory."""
    for ep in episodes:
        for k in ['image', 'images']:
            if k in ep:
                del ep[k]


def _strip_activation_keys(episodes):
    """Drop all act/* keys from episodes in-place to free memory.

    This allows layer-by-layer reloading from individual episode files,
    keeping only lightweight keys (player_pos, reward, action, etc.) in RAM.
    """
    for ep in episodes:
        act_keys = [k for k in ep if k.startswith('act/')]
        for k in act_keys:
            del ep[k]
        # Also drop deter/stoch top-level keys (duplicated in act/dyn/*)
        for k in ['deter', 'stoch']:
            if k in ep:
                del ep[k]


def _reload_layer_from_files(episode_indices, layer_name, return_facing=False):
    """Reload a single layer's activations from individual episode files.

    Args:
        episode_indices: List of (episode_index, episode_file) tuples to load.
        layer_name: Layer name (e.g. 'enc/cnn0') — reads act/{layer_name}.
        return_facing: If True, also return aligned facing directions.

    Returns:
        X, pos, groups as concatenated arrays.
        If return_facing=True: X, pos, groups, facing (or None if no facing data).
    """
    act_key = f'act/{layer_name}'
    all_x, all_pos, all_groups, all_facing = [], [], [], []
    for i, ep_file in episode_indices:
        with open(ep_file, 'rb') as f:
            ep = pickle.load(f)
        arr = ep.get(act_key)
        p = ep.get('player_pos')
        if arr is None or p is None or len(arr) == 0:
            continue
        p = np.array(p, dtype=np.float32)
        a = np.array(arr, dtype=np.float32)
        T = min(len(p), len(a))
        if a.ndim > 2:
            a = a[:T].reshape(T, -1)
        else:
            a = a[:T]
        all_pos.append(p[:T])
        all_x.append(a)
        all_groups.append(np.full(T, i))
        if return_facing:
            f_arr = ep.get('player_facing')
            if f_arr is not None and len(f_arr) > 0:
                all_facing.append(np.array(f_arr, dtype=np.float32)[:T])
        del ep  # free immediately
    if not all_pos:
        raise ValueError(f"No valid episodes for layer {layer_name}")
    result = (np.concatenate(all_x), np.concatenate(all_pos), np.concatenate(all_groups))
    if return_facing:
        facing = np.concatenate(all_facing) if all_facing else None
        return result + (facing,)
    return result

# ---------------------------------------------------------------------------
# Autocorrelation metrics (from pRNN TuningCurveAnalysis.py)
# ---------------------------------------------------------------------------

def pf_autocorr(tuning_curves_array, peak_norm=True):
    """2D autocorrelation of each neuron's tuning curve.

    Args:
        tuning_curves_array: (N_neurons, H, W) array of tuning curves.
        peak_norm: Normalize each autocorrelation by its peak.

    Returns:
        (N_neurons, 2H-1, 2W-1) array of autocorrelations.
    """
    results = []
    for tc in tuning_curves_array:
        ac = correlate2d(np.nan_to_num(tc), np.nan_to_num(tc), mode='full')
        if peak_norm and ac.max() > 0:
            ac = ac / ac.max()
        results.append(ac)
    return np.array(results)


def count_autocorr_peaks(autocorr, min_distance=5, threshold=0.15,
                         smooth_sigma=1.5, prominence=0.1):
    """DEPRECATED: use count_tuning_curve_peaks instead.

    Peak finding on the autocorrelation is noisy and requires halving
    due to the symmetric structure. count_tuning_curve_peaks operates
    directly on tuning curves with relative thresholds.

    Count distinct peaks in a 2-D autocorrelation map.

    Applies Gaussian smoothing to suppress noise, then detects local maxima
    that are both (a) the tallest point within a *min_distance* radius and
    (b) prominent — i.e. they rise at least *prominence* above the highest
    saddle connecting them to a taller peak.  This ensures that only
    coherent, round bumps are counted rather than noisy single-pixel
    fluctuations.

    Args:
        autocorr: 2-D autocorrelation array (peak-normalised to [0, 1]).
        min_distance: Minimum separation (pixels) between peaks.
        threshold: Absolute height threshold — candidates below this are
            discarded.
        smooth_sigma: Gaussian sigma (pixels) applied before peak finding.
            Set to 0 to disable smoothing.
        prominence: Minimum prominence — a peak must rise this much above
            the lowest contour that separates it from a taller neighbour.

    Returns:
        Number of detected peaks (int).
    """
    ac = autocorr.copy()
    if smooth_sigma > 0:
        ac = gaussian_filter(ac, sigma=smooth_sigma)

    # Find local maxima separated by at least min_distance
    filter_size = 2 * min_distance + 1
    local_max = (maximum_filter(ac, size=filter_size) == ac) & (ac > threshold)

    # Label connected peak regions and get their coordinates / heights
    labeled, num_candidates = label(local_max)
    if num_candidates == 0:
        return 0

    # For each candidate, record the peak height in the smoothed map
    peak_heights = np.zeros(num_candidates)
    for i in range(1, num_candidates + 1):
        peak_heights[i - 1] = ac[labeled == i].max()

    # Estimate prominence: for each peak, prominence = peak_height minus
    # the minimum value on the path to a taller peak.  We approximate this
    # with the minimum autocorrelation value in the annulus between
    # min_distance and 2*min_distance around the peak.
    from scipy.ndimage import minimum_filter
    bg = minimum_filter(ac, size=2 * filter_size + 1)
    prominences = np.zeros(num_candidates)
    for i in range(1, num_candidates + 1):
        mask = labeled == i
        ph = ac[mask].max()
        # Background level around this peak
        bg_level = bg[mask].min()
        prominences[i - 1] = ph - bg_level

    n_peaks = int(np.sum((prominences >= prominence) & (peak_heights > threshold)))
    return n_peaks


def count_tuning_curve_peaks(tc, smooth_sigma=1.5, min_area=4, mad_k=3.0,
                             prominence_frac=0.15, **legacy):
    """Count contiguous place FIELDS on a 2-D tuning curve, robust to spotty noise.

    A field = a connected region of bins above a ROBUST threshold
    (median + mad_k * 1.4826 * MAD, computed over visited bins) that (a) spans at
    least ``min_area`` tiles and (b) has prominence >= prominence_frac * range.

    This replaces the previous threshold-on-max + single-bin-local-maxima version,
    which counted ~8 "peaks" on pure-noise maps (every scattered hot pixel passed).
    The median+MAD threshold is immune to a single outlier bin inflating the max,
    and the min-area requirement rejects single-bin noise spots so the count tracks
    real multi-field structure rather than speckle.

    Args:
        tc: 2-D tuning curve (H, W); NaN = unvisited.
        smooth_sigma: Gaussian sigma (tiles) before detection (0 = off).
        min_area: minimum contiguous tiles for a region to count as a field.
        mad_k: robust threshold = median + mad_k * 1.4826 * MAD over visited bins.
        prominence_frac: a field's peak must exceed the threshold by at least this
            fraction of the tuning-curve range.
        **legacy: absorbs retired kwargs (min_distance, threshold_frac).
    Returns:
        Number of detected fields (int).
    """
    tc_f = np.array(tc, dtype=float)
    valid = ~np.isnan(tc_f)
    if valid.sum() < min_area:
        return 0
    if smooth_sigma > 0:                       # NaN-aware smoothing
        base = np.nanmin(tc_f)
        sm = gaussian_filter(np.where(valid, tc_f, base), sigma=smooth_sigma)
        sm[~valid] = np.nan
        tc_f = sm
    vals = tc_f[valid]
    rng = float(np.nanmax(vals) - np.nanmin(vals))
    if rng <= 0:
        return 0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    thr = med + mad_k * 1.4826 * mad if mad > 0 else med + 0.5 * rng
    abs_prom = prominence_frac * rng

    supra = (tc_f > thr) & valid
    labeled, n = label(supra)
    if n == 0:
        return 0
    count = 0
    for i in range(1, n + 1):
        mask = labeled == i
        if mask.sum() < min_area:
            continue
        if (tc_f[mask].max() - thr) < abs_prom:
            continue
        count += 1
    return count


def find_peaks_2d(tc, smooth_sigma=1.5, mad_k=3.0, prominence_frac=0.15,
                  height=None):
    """2-D analogue of ``scipy.signal.find_peaks(x, height=, prominence=)`` on a
    tuning curve. Returns (peaks [(row, col), ...], prominences, heights), sorted
    by prominence, for local maxima with height >= ``height`` and topographic
    prominence >= ``prominence_frac`` * range.

    Prominence is the exact 2-D generalization of find_peaks': how far a peak
    drops before you can reach a taller peak = its height minus the height of
    its key saddle. Computed by flooding visited bins from the top down
    (8-connected union-find): when two "islands" first touch at bin s, the
    island whose summit is lower dies with prominence = summit - z[s]. The
    global max gets prominence = its height - the lowest visited bin.

    Unlike count_tuning_curve_peaks (connected supra-threshold REGIONS), this
    separates two bumps that sit in one above-threshold blob if the dip between
    them is deep enough, and it doesn't need a min-area rule — a 1-bin spike
    has ~0 prominence after smoothing. NaN = unvisited (walls): two peaks only
    "connect" through visited bins.

    ``height`` defaults to the same robust threshold as count_tuning_curve_peaks
    (median + mad_k * 1.4826 * MAD over visited bins).
    """
    z = np.array(tc, dtype=float)
    valid = ~np.isnan(z)
    if valid.sum() < 2:
        return [], np.array([]), np.array([])
    if smooth_sigma > 0:                       # NaN-aware smoothing (as above)
        base = np.nanmin(z)
        z = gaussian_filter(np.where(valid, z, base), sigma=smooth_sigma)
        z[~valid] = np.nan
    vals = z[valid]
    zmin, zmax = float(vals.min()), float(vals.max())
    rng = zmax - zmin
    if rng <= 0:
        return [], np.array([]), np.array([])
    if height is None:
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        height = med + mad_k * 1.4826 * mad if mad > 0 else med + 0.5 * rng
    min_prom = prominence_frac * rng
    # Only bins >= height - min_prom can matter: a qualifying peak (>= height)
    # still unmerged at that level already has prominence >= min_prom.
    floor = height - min_prom
    H, W = z.shape
    flat = np.flatnonzero(valid & (z >= floor))
    flat = flat[np.argsort(-z.flat[flat], kind='stable')]
    parent = {}
    summit = {}                                # root -> flat idx of its summit

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prom = {}                                  # summit idx -> prominence
    for p in flat:
        r, c = divmod(int(p), W)
        roots = set()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    q = rr * W + cc
                    if q in parent:
                        roots.add(find(q))
        parent[p] = p
        if not roots:
            summit[p] = p                      # new local maximum
            continue
        roots = sorted(roots, key=lambda k: -z.flat[summit[k]])
        keep = roots[0]
        for k in roots[1:]:                    # lower islands die at this saddle
            prom[summit[k]] = z.flat[summit[k]] - z.flat[p]
            parent[k] = keep
        parent[p] = keep
    # Islands never merged above the floor: prominence >= summit - floor
    # (exact for the global max, which is the tallest: summit - zmin).
    for k in {find(p) for p in parent}:
        s = summit[k]
        prom[s] = (zmax - zmin) if z.flat[s] == zmax else z.flat[s] - floor
    peaks = [(s, pr) for s, pr in prom.items()
             if pr >= min_prom and z.flat[s] >= height]
    peaks.sort(key=lambda t: -t[1])
    coords = [divmod(int(s), W) for s, _ in peaks]
    return (coords, np.array([pr for _, pr in peaks]),
            np.array([z.flat[s] for s, _ in peaks]))


def count_tc_peaks_prominence(tc, smooth_sigma=1.5, mad_k=3.0,
                              prominence_frac=0.15, **legacy):
    """Number of find_peaks_2d peaks (prominence-based #peaks)."""
    return len(find_peaks_2d(tc, smooth_sigma=smooth_sigma, mad_k=mad_k,
                             prominence_frac=prominence_frac)[0])


def spatial_coherence(tc):
    """Muller-Kubie spatial coherence: Pearson r between each visited bin's rate
    and the mean rate of its (up to 8) visited neighbours.

    A smooth, contiguous field => neighbouring bins agree => high coherence.
    Speckled noise => bins uncorrelated with neighbours => coherence ~ 0. So this
    is a direct 'spottiness' meter and the natural reliability gate for the
    field-shape metrics. Returns NaN if too few visited bins / no variance.
    """
    tc = np.asarray(tc, float)
    valid = ~np.isnan(tc)
    if valid.sum() < 5:
        return np.nan
    filled = np.where(valid, tc, 0.0)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], float)
    nsum = convolve(filled, kernel, mode='constant', cval=0.0)
    ncnt = convolve(valid.astype(float), kernel, mode='constant', cval=0.0)
    m = valid & (ncnt > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        nmean = nsum / ncnt
    a, b = tc[m], nmean[m]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spatial_sparsity(tc, occ):
    """Skaggs sparsity: (sum p*lambda)^2 / sum p*lambda^2, p = occupancy prob.

    In (0,1]: ~1 = diffuse/uniform firing, small = concentrated in few tiles. A
    threshold-free field-concentration measure (robust `fieldsize` alternative that
    never NaNs on multi-peak cells). Returns NaN only if no valid/visited bins.
    """
    tc = np.asarray(tc, float); occ = np.asarray(occ, float)
    valid = (~np.isnan(tc)) & (occ > 0)
    if valid.sum() < 3:
        return np.nan
    p = occ[valid] / occ[valid].sum()
    lam = np.clip(tc[valid], 0, None)          # relu-ish rates; clip negatives
    den = float((p * lam ** 2).sum())
    if den == 0:
        return np.nan
    return float((p * lam).sum() ** 2 / den)


def calculate_field_size(tc_autocorr, threshold=0.5):
    """Size of central field in autocorrelation (sqrt of area)."""
    field = tc_autocorr > threshold
    labeled, num_features = label(field)
    if num_features == 0:
        return np.nan
    whicharea = labeled[tc_autocorr == np.max(tc_autocorr)]
    centerlabeled = labeled == whicharea
    return np.sqrt(np.sum(centerlabeled))


def calculate_field_asymmetry(tc_autocorr, threshold=0.5):
    """Major/minor axis ratio of central autocorrelation field."""
    field = tc_autocorr > threshold
    labeled, num_features = label(field)
    if num_features == 0:
        return np.nan
    whicharea = labeled[tc_autocorr == np.max(tc_autocorr)]
    centerlabeled = labeled == whicharea
    coords = np.column_stack(np.nonzero(centerlabeled))
    if len(coords) < 2:
        return 1.0
    yc, xc = field.shape[0] // 2, field.shape[1] // 2
    coords = coords - [yc, xc]
    cov = np.cov(coords.T)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.sort(eigvals)[::-1]
    major_axis = 2 * np.sqrt(max(eigvals[0], 0))
    minor_axis = max(2 * np.sqrt(max(eigvals[1], 0)), 1.0)
    return major_axis / minor_axis


# ---------------------------------------------------------------------------
# Global spatial autocorrelation metrics (Moran's I, Geary's C, Getis-Ord G)
# ---------------------------------------------------------------------------

def _inverse_distance_weights(valid_mask, dist_cutoff=0):
    """Build inverse-distance weight matrix for valid bins on a 2D grid.

    Args:
        valid_mask: (H, W) boolean array, True for non-NaN bins.
        dist_cutoff: Max distance in tiles. Pairs beyond this get weight 0.
            0 means no cutoff (all pairs weighted).
    Returns:
        W: (N, N) weight matrix, N = number of valid bins.
        valid_indices: (N, 2) array of (row, col) for each valid bin.
    """
    valid_indices = np.argwhere(valid_mask)  # (N, 2)
    N = len(valid_indices)
    if N < 2:
        return np.zeros((N, N)), valid_indices
    # Pairwise Euclidean distances
    diff = valid_indices[:, None, :] - valid_indices[None, :, :]  # (N, N, 2)
    dist = np.sqrt((diff ** 2).sum(axis=2))  # (N, N)
    # Inverse distance, diagonal = 0
    with np.errstate(divide='ignore'):
        W = np.where(dist > 0, 1.0 / dist, 0.0)
    # Apply distance cutoff
    if dist_cutoff > 0:
        W[dist > dist_cutoff] = 0.0
    return W, valid_indices


def global_morans_i(tc, dist_cutoff=0):
    """Global Moran's I for a single 2D tuning curve. NaN bins excluded.

    I = (N / W_sum) * (z^T @ W @ z) / (z^T @ z)
    where z = x - mean(x).

    Returns NaN if fewer than 3 valid bins or zero variance.
    """
    valid_mask = ~np.isnan(tc)
    N = valid_mask.sum()
    if N < 3:
        return np.nan
    vals = tc[valid_mask]
    z = vals - vals.mean()
    ss = (z ** 2).sum()
    if ss == 0:
        return np.nan
    W, _ = _inverse_distance_weights(valid_mask, dist_cutoff=dist_cutoff)
    W_sum = W.sum()
    if W_sum == 0:
        return np.nan
    I = (N / W_sum) * (z @ W @ z) / ss
    return float(I)


def gearys_c(tc, dist_cutoff=0):
    """Geary's C for a single 2D tuning curve. NaN bins excluded.

    C = ((N-1) / (2 * W_sum)) * sum_ij(w_ij * (x_i - x_j)^2) / sum(z_i^2)

    Returns NaN if fewer than 3 valid bins or zero variance.
    """
    valid_mask = ~np.isnan(tc)
    N = valid_mask.sum()
    if N < 3:
        return np.nan
    vals = tc[valid_mask]
    z = vals - vals.mean()
    ss = (z ** 2).sum()
    if ss == 0:
        return np.nan
    W, _ = _inverse_distance_weights(valid_mask, dist_cutoff=dist_cutoff)
    W_sum = W.sum()
    if W_sum == 0:
        return np.nan
    diff = vals[:, None] - vals[None, :]  # (N, N)
    numer = (W * diff ** 2).sum()
    C = ((N - 1) / (2 * W_sum)) * numer / ss
    return float(C)


def getis_ord_g(tc, dist_cutoff=0):
    """Getis-Ord General G for a single 2D tuning curve. NaN bins excluded.

    G = sum_ij(w_ij * x_i * x_j) / sum_ij(x_i * x_j), i != j

    Returns NaN if fewer than 3 valid bins or zero denominator.
    """
    valid_mask = ~np.isnan(tc)
    N = valid_mask.sum()
    if N < 3:
        return np.nan
    vals = tc[valid_mask]
    W, _ = _inverse_distance_weights(valid_mask, dist_cutoff=dist_cutoff)
    cross = vals[:, None] * vals[None, :]  # (N, N)
    # Exclude diagonal
    np.fill_diagonal(cross, 0)
    denom = cross.sum()
    if denom == 0:
        return np.nan
    G = (W * cross).sum() / denom
    return float(G)


def _compute_spatial_autocorr_metrics(tuning_curves, dist_cutoff=0):
    """Compute Moran's I, Geary's C, Getis-Ord G for an array of tuning curves.

    Args:
        tuning_curves: (N_neurons, H, W) array.
        dist_cutoff: Max distance in tiles for weight matrix (0=no cutoff).
    Returns:
        morans, gearys, getis: each (N_neurons,) arrays.
    """
    morans = np.array([global_morans_i(tc, dist_cutoff) for tc in tuning_curves])
    gearys = np.array([gearys_c(tc, dist_cutoff) for tc in tuning_curves])
    getis = np.array([getis_ord_g(tc, dist_cutoff) for tc in tuning_curves])
    return morans, gearys, getis


# ---------------------------------------------------------------------------
# EV reliability (from pRNN TuningCurveAnalysis.py makeFAKEdata)
# ---------------------------------------------------------------------------

def compute_ev_reliability(activations, positions, tuning_curves_array, area):
    """Explained variance of tuning curve predictions.

    For each neuron, look up the tuning curve value at visited positions
    and compute EV = 1 - Var(residual) / Var(real).

    Args:
        activations: (N, D) actual neural activations.
        positions: (N, 2) integer (x, y) positions.
        tuning_curves_array: (D, H, W) tuning curves.
        area: (width, height) of the map.

    Returns:
        ev: (D,) explained variance per neuron.
    """
    N, D = activations.shape
    px = np.clip(positions[:, 0].astype(int), 0, area[0] - 1)
    py = np.clip(positions[:, 1].astype(int), 0, area[1] - 1)
    predicted = np.zeros_like(activations)
    for d in range(D):
        tc = tuning_curves_array[d]
        if np.isnan(tc).all():
            continue
        predicted[:, d] = np.nan_to_num(tc[px, py])
    residual = activations - predicted
    var_real = np.var(activations, axis=0)
    var_residual = np.var(residual, axis=0)
    ev = 1.0 - var_residual / np.where(var_real > 0, var_real, 1.0)
    ev[var_real == 0] = 0.0
    ev[np.isinf(ev)] = 0.0
    return ev


# ---------------------------------------------------------------------------
# Cell classification (from pRNN TuningCurveAnalysis.py groupCells)
# ---------------------------------------------------------------------------

GROUP_NAMES = [
    'untuned', 'HD_cells', 'single_field', 'border_cells',
    'spatial_HD', 'complex_cells', 'dead',
]


def classify_cells(metrics, SI_thresh=0.5, EV_unthresh=0.15, HD_thresh=0.5,
                   border_thresh=0, border_symmetrythresh=3, EV_thresh=0.5,
                   place_symmetrythresh=3):
    """Classify neurons into cell types based on spatial metrics.

    Returns:
        groups: dict {group_name: bool array}
        group_ids: int array of group index per neuron
    """
    SI = metrics['SI']
    EVs = metrics['EVs']
    HD_info = metrics['HD_info']
    border_score = metrics['border_score']
    pf_peaks = metrics['pf_peaks']
    fieldasymmetry = metrics['fieldasymmetry']
    fieldsize = metrics['fieldsize']

    dead = np.isnan(fieldasymmetry) & np.isnan(fieldsize)
    untuned = (
        ~dead
        & (EVs <= EV_unthresh)
        & (SI <= SI_thresh)
        & (HD_info <= HD_thresh)
    )
    HD_cells = (
        ~dead
        & (EVs <= EV_unthresh)
        & (SI <= SI_thresh)
        & (HD_info > HD_thresh)
    )
    border_cells = (
        ~untuned & ~HD_cells & ~dead
        & (border_score > border_thresh)
        & (fieldasymmetry > border_symmetrythresh)
    )
    single_field = (
        ~untuned & ~HD_cells & ~border_cells & ~dead
        & (pf_peaks == 1)
        & (EVs > EV_thresh)
        & (fieldasymmetry < place_symmetrythresh)
    )
    spatial_HD = (
        ~untuned & ~HD_cells & ~border_cells & ~single_field & ~dead
        & (SI > SI_thresh)
        & (HD_info > HD_thresh)
    )
    complex_cells = (
        ~border_cells & ~single_field & ~untuned
        & ~HD_cells & ~spatial_HD & ~dead
    )

    groups = {
        'untuned': untuned,
        'HD_cells': HD_cells,
        'single_field': single_field,
        'border_cells': border_cells,
        'spatial_HD': spatial_HD,
        'complex_cells': complex_cells,
        'dead': dead,
    }
    group_ids = np.argmax(np.column_stack(list(groups.values())), axis=1)
    return groups, group_ids


# ---------------------------------------------------------------------------
# Pynapple-based tuning curve + mutual information computation
# ---------------------------------------------------------------------------

def build_pynapple_objects(positions, activations, groups, area, facing=None):
    """Build pynapple TsdFrame objects from concatenated episode data.

    Each episode gets a separate time epoch with gaps between episodes
    so pynapple treats them as separate intervals.

    Args:
        positions: (N, 2) array of (x, y) positions.
        activations: (N, D) array of neural activations.
        groups: (N,) array of episode indices.
        area: (width, height) tuple.
        facing: (N, 2) optional array of (dx, dy) facing direction.

    Returns:
        rates: nap.TsdFrame of activations
        position: nap.TsdFrame of (x, y)
        hd: nap.Tsd of head direction angle (or None)
        epoch: nap.IntervalSet
    """
    unique_eps = np.unique(groups)
    gap = 1000  # time gap between episodes

    timestamps = np.zeros(len(positions))
    starts, ends = [], []
    t_offset = 0
    for ep_idx in unique_eps:
        mask = groups == ep_idx
        n_steps = mask.sum()
        t_start = t_offset
        t_end = t_offset + n_steps - 1
        timestamps[mask] = np.arange(t_start, t_end + 1)
        starts.append(t_start)
        ends.append(t_end)
        t_offset = t_end + gap

    epoch = nap.IntervalSet(start=starts, end=ends)

    position = nap.TsdFrame(
        t=timestamps, d=positions.astype(float),
        columns=['x', 'y'], time_support=epoch,
    )
    rates = nap.TsdFrame(
        t=timestamps, d=activations.astype(float),
        time_support=epoch,
    )

    hd = None
    if facing is not None:
        angles = np.arctan2(facing[:, 1].astype(float),
                            facing[:, 0].astype(float))
        hd = nap.Tsd(t=timestamps, d=angles, time_support=epoch)

    return rates, position, hd, epoch


def compute_tuning_curves_and_si(rates, position, epoch, area, smooth_sigma=0):
    """Compute 2D spatial tuning curves and mutual information via pynapple.

    Args:
        smooth_sigma: Gaussian smoothing sigma (in bins) applied to tuning
            curves before computing SI. 0 = no smoothing.

    Returns:
        tc_array: (N_neurons, area_x, area_y) tuning curves
        si_values: (N_neurons,) spatial information in bits/spike
    """
    nb_bins = (area[0], area[1])
    minmax = (-0.5, area[0] - 0.5, -0.5, area[1] - 0.5)

    place_fields, _ = nap.compute_2d_tuning_curves_continuous(
        rates, position, ep=epoch,
        nb_bins=nb_bins, minmax=minmax,
    )

    # Optional Gaussian smoothing before SI computation
    if smooth_sigma > 0:
        for neuron_idx in place_fields:
            tc = place_fields[neuron_idx]
            tc = np.nan_to_num(tc, nan=0.0)
            place_fields[neuron_idx] = gaussian_filter(tc, sigma=smooth_sigma)

    si_df = nap.compute_2d_mutual_info(
        place_fields, position, position.time_support, bitssec=False, minmax=minmax
    )

    # Convert place_fields dict to array (keep NaN for unvisited bins)
    n_neurons = rates.shape[1]
    tc_array = np.full((n_neurons, area[0], area[1]), np.nan)
    for neuron_idx in place_fields:
        tc_array[neuron_idx] = place_fields[neuron_idx]

    si_values = si_df['SI'].values

    return tc_array, si_values


def compute_hd_info(activations, facing):
    """Head-direction Skaggs information + per-direction tuning curves.

    Crafter facing is categorical (4 cardinal directions), so this bins by
    direction INDEX, not angle. The previous version binned atan2 angles on a
    4-bin (-pi, pi) grid: the 4 angles sit exactly on the bin edges, so up and
    left were merged into one bin and another bin stayed empty -- HD_info (and
    the HD_cells / spatial_HD classes built on it) were unreliable before
    2026-12-16. See dreamerv3/hd_tuning.py for the full cell-level analysis.

    Returns:
        hd_info: (N_neurons,) Skaggs info in bits/spike (NaN where undefined)
        hd_eta2: (N_neurons,) variance explained by direction
        hd_tc:   (N_neurons, 4) mean activation per direction (E, N, W, S)
    """
    from hd_tuning import hd_skaggs_info, eta2, facing_to_dir
    if facing is None:
        n = activations.shape[1]
        return np.zeros(n), np.zeros(n), np.full((n, 4), np.nan)
    info, tc = hd_skaggs_info(activations, facing)
    return info, eta2(activations, facing_to_dir(facing)), tc


# ---------------------------------------------------------------------------
# Per-layer analysis pipeline
# ---------------------------------------------------------------------------

def analyze_layer(layer_name, activations, positions, groups, area,
                  facing=None, test_activations=None, test_positions=None,
                  test_groups=None, compute_hd=True, smooth_sigma=0,
                  dist_cutoff=0, peak_smooth_sigma=1.5,
                  peak_threshold_frac=0.75, peak_prominence_frac=0.1,
                  field_coh_floor=0.5, field_ev_floor=0.15,
                  peak_method='fields'):
    """Full tuning curve analysis for one layer.

    Args:
        layer_name: str identifier.
        activations: (N, D) array of neural activations (train set).
        positions: (N, 2) positions.
        groups: (N,) episode indices.
        area: (width, height).
        facing: (N, 2) optional facing direction.
        test_activations: optional held-out activations for EV.
        test_positions: optional held-out positions for EV.
        test_groups: optional held-out episode groups.
        compute_hd: whether to compute HD metrics.
        smooth_sigma: Gaussian smoothing sigma (bins) for tuning curves before SI.
        dist_cutoff: Max distance (tiles) for spatial autocorr weights (0=no cutoff).
        peak_smooth_sigma: Gaussian sigma (pixels) for smoothing tuning curves
            before peak counting (default 1.5, 0=off).
        peak_threshold_frac: Fraction of tuning curve max — peaks below this
            are discarded (default 0.75).
        peak_prominence_frac: Minimum prominence as fraction of tuning curve
            range (max - min). Default 0.1.
        peak_method: which count becomes ``pf_peaks`` (used for single_field
            classification): 'fields' = count_tuning_curve_peaks (connected
            supra-threshold regions, default/legacy), 'prominence' =
            find_peaks_2d (local maxima with 2-D topographic prominence). Both
            are always stored as ``pf_peaks_fields`` / ``pf_peaks_prom``.

    Returns:
        dict with tuning_curves, metrics, groups, group_ids.
    """
    n_neurons = activations.shape[1]
    print(f"  [{layer_name}] {n_neurons} neurons, {len(activations)} samples")

    # Build pynapple objects
    rates, position, hd, epoch = build_pynapple_objects(
        positions, activations, groups, area,
        facing=None,  # HD is computed categorically below
    )

    # Tuning curves + spatial info
    tc_array, si_values = compute_tuning_curves_and_si(
        rates, position, epoch, area, smooth_sigma=smooth_sigma,
    )

    # HD info (categorical over the 4 facing directions; see compute_hd_info)
    if compute_hd and facing is not None:
        hd_info, hd_eta2, hd_tc = compute_hd_info(activations, facing)
    else:
        hd_info, hd_eta2, hd_tc = compute_hd_info(activations, None)

    # EV reliability: use test data if available, else train data
    if test_activations is not None and test_positions is not None:
        ev_act = test_activations
        ev_pos = test_positions
    else:
        ev_act = activations
        ev_pos = positions
    evs = compute_ev_reliability(ev_act, ev_pos, tc_array, area)

    # Autocorrelation metrics
    autocorrs = pf_autocorr(tc_array, peak_norm=True)
    # Peak counting on tuning curves directly (no halving needed)
    peaks_fields = np.array([count_tuning_curve_peaks(
        tc, smooth_sigma=peak_smooth_sigma,
        threshold_frac=peak_threshold_frac,
        prominence_frac=peak_prominence_frac,
    ) for tc in tc_array])
    peaks_prom = np.array([count_tc_peaks_prominence(
        tc, smooth_sigma=peak_smooth_sigma,
        prominence_frac=peak_prominence_frac,
    ) for tc in tc_array])
    if peak_method not in ('fields', 'prominence'):
        raise ValueError(f'peak_method must be fields|prominence, got {peak_method}')
    peaks = peaks_prom if peak_method == 'prominence' else peaks_fields
    fieldsizes = np.array([calculate_field_size(ac) for ac in autocorrs])
    fieldasymmetries = np.array([calculate_field_asymmetry(ac) for ac in autocorrs])

    # Global spatial autocorrelation metrics
    morans, gearys, getis = _compute_spatial_autocorr_metrics(tc_array, dist_cutoff=dist_cutoff)

    # Field-quality metrics: Muller-Kubie coherence (spottiness meter) + Skaggs
    # sparsity (threshold-free concentration). Occupancy from visited bins.
    occ = np.zeros((area[0], area[1]), float)
    _px = np.clip(positions[:, 0].astype(int), 0, area[0] - 1)
    _py = np.clip(positions[:, 1].astype(int), 0, area[1] - 1)
    np.add.at(occ, (_px, _py), 1)
    coherence = np.array([spatial_coherence(tc) for tc in tc_array])
    sparsity = np.array([spatial_sparsity(tc, occ) for tc in tc_array])
    # Reliability gate: the fragile autocorr field descriptors are only
    # meaningful on cells with a coherent, reliable field. Spotty/noise cells
    # (low coherence or low EV) get fieldsize/asymmetry NaN'd below; robust
    # pf_peaks already reports 0 for them.
    reliable = (coherence >= field_coh_floor) & (evs >= field_ev_floor)

    # Border score: NaN (no terrain data at analysis time)
    border_score = np.full(n_neurons, np.nan)

    metrics = {
        'SI': si_values,
        'HD_info': hd_info,
        'HD_eta2': hd_eta2,
        'EVs': evs,
        'border_score': border_score,
        'pf_peaks': peaks,
        'pf_peaks_fields': peaks_fields,
        'pf_peaks_prom': peaks_prom,
        'fieldsize': fieldsizes,
        'fieldasymmetry': fieldasymmetries,
        'morans_i': morans,
        'gearys_c': gearys,
        'getis_ord_g': getis,
        'coherence': coherence,
        'sparsity': sparsity,
        'reliable': reliable,
    }

    # Cell classification (on raw field metrics, before gating)
    cell_groups, group_ids = classify_cells(metrics)

    # Gate the fragile autocorr field descriptors to NaN on unreliable cells.
    metrics['fieldsize'] = np.where(reliable, fieldsizes, np.nan)
    metrics['fieldasymmetry'] = np.where(reliable, fieldasymmetries, np.nan)

    return {
        'layer_name': layer_name,
        'tuning_curves': tc_array,
        'metrics': metrics,
        'cell_groups': cell_groups,
        'group_ids': group_ids,
        'hd_tuning_curves': hd_tc,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_si_ev_scatter(metrics, group_ids, layer_name, save_path,
                       tc_array=None, interactive=False):
    """SI vs EV scatter. If interactive=True and tc_array provided, click a
    point to display its tuning curve in a side panel."""
    if interactive and tc_array is not None:
        return _interactive_si_ev(metrics, layer_name, tc_array)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(metrics['SI'], metrics['EVs'], s=8, alpha=0.5, color='steelblue')
    ax.set_xlabel('Spatial Information (bits/spike)')
    ax.set_ylabel('Explained Variance')
    ax.set_title(f'{layer_name}: SI vs EV')
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def save_neuron_tuning_svg(tc_array, metrics, layer_name, idx, out_path):
    """Save a single neuron's 2D tuning curve as a standalone SVG (vector).

    tc_array: (n_neurons, H, W). idx: neuron number. metrics: dict with 'SI'/'EVs'
    for the title (optional — falls back gracefully if absent).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tc = tc_array[idx]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(np.ma.masked_invalid(tc.T), origin='lower',
              interpolation='nearest', cmap=_tc_cmap())
    si = metrics.get('SI') if isinstance(metrics, dict) else None
    ev = metrics.get('EVs') if isinstance(metrics, dict) else None
    title = f'{layer_name}  neuron {idx}'
    if si is not None and ev is not None:
        title += f'\nSI={si[idx]:.3f}  EV={ev[idx]:.3f}'
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    return out_path


def _interactive_si_ev(metrics, layer_name, tc_array, save_dir=None):
    """Interactive SI vs EV scatter — click a point to show its tuning curve.

    Press 's' to save the currently-selected neuron's tuning curve as an SVG
    into save_dir (default: cwd). Selected neuron numbers are printed on exit.
    """
    si = metrics['SI']
    ev = metrics['EVs']
    save_dir = Path(save_dir) if save_dir else Path('.')
    safe_layer = layer_name.replace('/', '_')
    state = {'idx': None, 'saved': []}
    # Free the 's' key from matplotlib's default "save figure" binding so it
    # only triggers our per-neuron SVG save.
    if 's' in plt.rcParams.get('keymap.save', []):
        plt.rcParams['keymap.save'] = [
            k for k in plt.rcParams['keymap.save'] if k != 's']

    fig, (ax_scatter, ax_tc) = plt.subplots(1, 2, figsize=(11, 5),
                                             gridspec_kw={'width_ratios': [1, 1]})
    ax_scatter.scatter(si, ev, s=10, alpha=0.5, color='steelblue', picker=True)
    ax_scatter.set_xlabel('Spatial Information (bits/spike)')
    ax_scatter.set_ylabel('Explained Variance')
    ax_scatter.set_title(f'{layer_name}: SI vs EV  (click a point, press "s" to save)')

    ax_tc.set_title('Tuning curve')
    ax_tc.axis('off')
    ax_tc.text(0.5, 0.5, 'Click a point\nin the scatter',
               ha='center', va='center', transform=ax_tc.transAxes,
               fontsize=12, color='grey')

    highlight = ax_scatter.scatter([], [], s=60, facecolors='none',
                                   edgecolors='red', linewidths=1.5, zorder=5)

    def on_pick(event):
        ind = event.ind[0]
        state['idx'] = ind
        # Update highlight
        highlight.set_offsets([[si[ind], ev[ind]]])
        # Draw tuning curve
        ax_tc.clear()
        tc = tc_array[ind]
        im = ax_tc.imshow(np.ma.masked_invalid(tc.T), origin='lower',
                          interpolation='nearest', cmap=_tc_cmap())
        ax_tc.set_title(f'Neuron {ind}  SI={si[ind]:.3f}  EV={ev[ind]:.3f}'
                        f'\n(press "s" to save SVG)')
        for spine in ax_tc.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(0.8)
        ax_tc.set_xlabel('x')
        ax_tc.set_ylabel('y')
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key != 's' or state['idx'] is None:
            return
        idx = state['idx']
        out = save_dir / f'{safe_layer}_neuron{idx}_tuning.svg'
        save_neuron_tuning_svg(tc_array, metrics, layer_name, idx, out)
        if idx not in state['saved']:
            state['saved'].append(idx)
        print(f"  saved neuron {idx} -> {out}")
        ax_tc.set_title(f'Neuron {idx}  SI={si[idx]:.3f}  EV={ev[idx]:.3f}'
                        f'\nSAVED -> {out.name}')
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('pick_event', on_pick)
    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.tight_layout()
    plt.show()
    if state['saved']:
        print(f"[{layer_name}] saved neurons: "
              f"{','.join(str(i) for i in state['saved'])}")
    return fig


def plot_cell_types(group_ids, layer_name, save_path):
    """Histogram of cell type fractions."""
    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = plt.get_cmap('viridis', len(GROUP_NAMES))
    counts, bins, patches = ax.hist(
        group_ids,
        bins=np.arange(-0.5, len(GROUP_NAMES) + 0.5),
        density=True,
    )
    for gidx, patch in enumerate(patches):
        patch.set_facecolor(cmap(gidx))
    ax.set_xticks(range(len(GROUP_NAMES)))
    ax.set_xticklabels(GROUP_NAMES, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Fraction')
    ax.set_title(f'{layer_name}: Cell Type Distribution')
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_example_tuning_curves(tc_array, metrics, group_ids, layer_name,
                               save_path, n_examples=20, area=None,
                               sort_by='SI', ev_filter=0.0,
                               show_autocorr=False, world_img=None,
                               two_tailed=False, native=False,
                               annotate_ev=False, descending=None):
    """Grid of example tuning curves sorted by a metric (SI, EV, morans_i, etc.).

    ``annotate_ev``: also print each neuron's EV reliability in its title (so you
    can eyeball which high-metric cells are actually spatially tuned, without
    subsetting by an EV threshold). ``descending``: None = metric-appropriate
    default (high-first except gearys_c); True/False force highest/lowest-first.

    Args:
        ev_filter: For autocorr metrics (morans_i, gearys_c, getis_ord_g),
            only show neurons with EV > ev_filter. Set 0 to disable.
        show_autocorr: If True, show spatial autocorrelation next to each
            tuning curve (doubles the columns).
        two_tailed: If True, show BOTH extremes — the n/2 lowest and n/2 highest
            by the metric (lowest first). Useful for metrics where both ends are
            informative, e.g. sparsity (low = concentrated field, high = diffuse).
    """
    n_neurons = tc_array.shape[0]
    # Map sort_by name to metrics dict key
    _sort_key_map = {'EV': 'EVs', 'SI': 'SI',
                     'morans_i': 'morans_i', 'gearys_c': 'gearys_c',
                     'getis_ord_g': 'getis_ord_g', 'fieldsize': 'fieldsize',
                     'pf_peaks': 'pf_peaks', 'coherence': 'coherence',
                     'sparsity': 'sparsity'}
    metric_key = _sort_key_map.get(sort_by, sort_by)
    if metric_key not in metrics:
        print(f"  Warning: metric '{metric_key}' not found, falling back to SI")
        metric_key = 'SI'
        sort_by = 'SI'
    vals = metrics[metric_key]
    # Build candidate mask: exclude NaN/Inf values
    candidate_mask = np.isfinite(vals)
    # For autocorr metrics, also require EV above threshold
    _autocorr_metrics = {'morans_i', 'gearys_c', 'getis_ord_g', 'fieldsize', 'pf_peaks'}
    if sort_by in _autocorr_metrics and ev_filter > 0 and 'EVs' in metrics:
        candidate_mask &= np.isfinite(metrics['EVs']) & (metrics['EVs'] > ev_filter)
    candidates = np.where(candidate_mask)[0]
    if len(candidates) == 0:
        print(f"  Warning: no valid neurons for {sort_by} (ev_filter={ev_filter}), skipping")
        return
    n_show = min(n_examples, len(candidates))
    asc = candidates[np.argsort(vals[candidates])]  # ascending (lowest first)
    if two_tailed and n_show >= 2:
        # n/2 lowest then n/2 highest (dedup if candidate pool is small)
        k = n_show // 2
        lo = list(asc[:k])
        hi = [i for i in asc[::-1] if i not in set(lo)][:n_show - k]
        selected = np.array(lo + hi, dtype=int)[:n_show]
    elif descending is True:
        selected = asc[::-1][:n_show]    # forced highest-first (all metrics)
    elif descending is False:
        selected = asc[:n_show]          # forced lowest-first
    elif sort_by == 'gearys_c':
        selected = asc[:n_show]          # ascending — lowest C = most clustered
    else:
        selected = asc[::-1][:n_show]    # descending — highest = best

    # Layout: each neuron gets 1 column (or 2 if show_autocorr)
    neurons_per_row = min(5, n_show)
    nrows = int(np.ceil(n_show / neurons_per_row))
    if show_autocorr:
        ncols = neurons_per_row * 2  # TC + autocorr side by side
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(neurons_per_row * 3.5, nrows * 2))
    else:
        ncols = neurons_per_row
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 2, nrows * 2))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    _evs = metrics.get('EVs') if annotate_ev else None

    def _title(neuron_idx, val):
        t = f'n{neuron_idx}\n{sort_by}={val:.2f}'
        if _evs is not None:
            t += f'\nEV={float(_evs[neuron_idx]):.2f}'
        return t

    for idx, neuron_idx in enumerate(selected):
        r = idx // neurons_per_row
        tc = tc_array[neuron_idx]
        val = metrics[metric_key][neuron_idx]

        if show_autocorr:
            c_tc = (idx % neurons_per_row) * 2
            c_ac = c_tc + 1

            # Tuning curve
            ax = axes[r, c_tc]
            im = _draw_tuning_map(ax, tc, world_img=world_img, native=native)
            ax.set_title(_title(neuron_idx, val), fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(0.8)

            # Autocorrelation
            ax_ac = axes[r, c_ac]
            ac = correlate2d(np.nan_to_num(tc), np.nan_to_num(tc),
                             mode='full')
            if ac.max() > 0:
                ac = ac / ac.max()
            ax_ac.imshow(ac.T, origin='lower', interpolation='nearest',
                         cmap='RdBu_r', vmin=-0.2, vmax=1.0)
            peaks = int(metrics['pf_peaks'][neuron_idx]) if (
                'pf_peaks' in metrics and np.isfinite(metrics['pf_peaks'][neuron_idx])
            ) else 0
            ax_ac.set_title(f'peaks={peaks}', fontsize=7)
            ax_ac.set_xticks([])
            ax_ac.set_yticks([])
            for spine in ax_ac.spines.values():
                spine.set_edgecolor('gray')
                spine.set_linewidth(0.5)
        else:
            c = idx % ncols
            ax = axes[r, c]
            im = _draw_tuning_map(ax, tc, world_img=world_img, native=native)
            ax.set_title(_title(neuron_idx, val), fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(0.8)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label('Mean activation', fontsize=5)
            cb.ax.tick_params(labelsize=5)
            # Plain decimal tick labels (no scientific "1e-5" offset text, which
            # from near-dead cells with tiny activation otherwise overlaps the
            # panel title). Set via cb.formatter + update_ticks so it sticks and
            # the labels stay HONEST (true values, e.g. 0.00001 — not a bare
            # mantissa with the exponent hidden).
            from matplotlib.ticker import ScalarFormatter, MaxNLocator
            _sf = ScalarFormatter(useOffset=False)
            _sf.set_scientific(False)
            cb.formatter = _sf
            cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            cb.update_ticks()

    # Hide unused axes
    for idx in range(n_show, nrows * neurons_per_row):
        r = idx // neurons_per_row
        if show_autocorr:
            c_tc = (idx % neurons_per_row) * 2
            axes[r, c_tc].axis('off')
            axes[r, c_tc + 1].axis('off')
        else:
            c = idx % ncols
            axes[r, c].axis('off')

    fig.suptitle(
        f'{layer_name}: Tuning Curves — lowest (top) + highest (bottom) {sort_by}'
        if two_tailed else f'{layer_name}: Top Tuning Curves (by {sort_by})',
        fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_tuning_with_autocorr(tc_array, metrics, layer_name, save_path,
                              n_examples=10, sort_by='EV', world_img=None):
    """Top tuning curves (row 1) with their spatial autocorrelations (row 2).

    Shows the top-N neurons by EV (or SI) with their 2D autocorrelation below,
    annotated with the number of peaks detected.

    Args:
        tc_array: (N_neurons, H, W) tuning curves.
        metrics: dict with 'SI', 'EVs', 'pf_peaks'.
        layer_name: name for title.
        save_path: output file path.
        n_examples: how many neurons to show.
        sort_by: 'EV' or 'SI'.
    """
    n_neurons = tc_array.shape[0]
    metric_key = 'EVs' if sort_by == 'EV' else 'SI'
    vals = metrics[metric_key]
    # Filter out NaN/Inf before sorting
    valid = np.where(np.isfinite(vals))[0]
    if len(valid) == 0:
        print(f"  Warning: no finite values for {sort_by} in {layer_name}, skipping")
        return
    n_show = min(n_examples, len(valid))
    order = valid[np.argsort(vals[valid])[::-1]]
    selected = order[:n_show]

    fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 4.5),
                              squeeze=False)

    for col, neuron_idx in enumerate(selected):
        tc = tc_array[neuron_idx]
        ev_val = metrics['EVs'][neuron_idx]
        si_val = metrics['SI'][neuron_idx]
        peaks = int(metrics['pf_peaks'][neuron_idx]) if np.isfinite(
            metrics['pf_peaks'][neuron_idx]) else 0

        # Row 0: tuning curve
        ax_tc = axes[0, col]
        _draw_tuning_map(ax_tc, tc, world_img=world_img)
        ax_tc.set_title(f'n{neuron_idx}\nEV={ev_val:.2f} SI={si_val:.2f}',
                        fontsize=6)
        ax_tc.set_xticks([])
        ax_tc.set_yticks([])

        # Row 1: autocorrelation
        ax_ac = axes[1, col]
        ac = correlate2d(np.nan_to_num(tc), np.nan_to_num(tc), mode='full')
        if ac.max() > 0:
            ac = ac / ac.max()
        ax_ac.imshow(ac.T, origin='lower', interpolation='nearest',
                     cmap='RdBu_r', vmin=-0.2, vmax=1.0)
        ax_ac.set_title(f'peaks={peaks}', fontsize=6)
        ax_ac.set_xticks([])
        ax_ac.set_yticks([])

    axes[0, 0].set_ylabel('Tuning Curve', fontsize=8)
    axes[1, 0].set_ylabel('Autocorrelation', fontsize=8)

    fig.suptitle(f'{layer_name}: Top {n_show} by {sort_by} + Spatial Autocorrelation',
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.subplots_adjust(hspace=0.4)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved {save_path}")


def plot_layer_si_ev_grid(all_results, save_path, m=5, seed=None, ev_thresh=None):
    """N×(1+M) grid: SI vs EV scatter (col 0) + M sampled tuning curves per layer.

    Sampled neurons are highlighted on the scatter with colored circles matching
    the tuning curve border color.

    Args:
        all_results: list of dicts with 'layer_name', 'metrics', 'tuning_curves'.
        save_path: output file path.
        m: number of sampled tuning curves per layer.
        seed: random seed for neuron sampling (None = random).
    """
    if seed is None:
        seed = np.random.randint(0, 2**31)
    layer_names = [r['layer_name'] for r in all_results]
    ordered = get_sorted_layers(layer_names)
    res_map = {r['layer_name']: r for r in all_results}
    display_order = [ln for ln in ordered if ln in res_map]
    n = len(display_order)
    if n == 0:
        return

    rng = np.random.RandomState(seed)
    ncols = 1 + m
    # Distinct colors for each sampled neuron
    sample_colors = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
                     '#911eb4', '#42d4f4', '#f032e6'][:m]
    fig, axes = plt.subplots(n, ncols, figsize=(2.5 * ncols, 2.5 * n),
                              squeeze=False)

    for row, ln in enumerate(display_order):
        res = res_map[ln]
        si = res['metrics']['SI']
        ev = res['metrics']['EVs']
        tc_array = res.get('tuning_curves')

        # Col 0: SI vs EV scatter
        ax = axes[row, 0]
        ax.scatter(si, ev, s=4, alpha=0.3, color='steelblue', rasterized=True)
        ax.set_xlabel('SI', fontsize=7)
        ax.set_ylabel('EV', fontsize=7)
        ax.set_title(ln, fontsize=8, fontweight='bold')
        ax.tick_params(labelsize=6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Cols 1..m: sampled tuning curves
        if tc_array is None or len(tc_array) == 0:
            for c in range(1, ncols):
                axes[row, c].axis('off')
            continue

        n_neurons = tc_array.shape[0]
        # Sample from neurons above ev_thresh, or top 10th percentile if not set
        if ev_thresh is not None:
            ev_cutoff = ev_thresh
        else:
            ev_cutoff = np.percentile(ev, 90)
        top_ev_idx = np.where(ev >= ev_cutoff)[0]
        if len(top_ev_idx) == 0:
            top_ev_idx = np.arange(n_neurons)
        chosen = rng.choice(top_ev_idx, size=min(m, len(top_ev_idx)), replace=False)

        # Highlight chosen neurons on the scatter with colored circles
        for c_idx, neuron_idx in enumerate(chosen):
            color = sample_colors[c_idx % len(sample_colors)]
            ax.scatter(si[neuron_idx], ev[neuron_idx],
                       s=50, facecolors='none', edgecolors=color,
                       linewidths=1.5, zorder=5)

        for c_idx, neuron_idx in enumerate(chosen):
            color = sample_colors[c_idx % len(sample_colors)]
            tc_ax = axes[row, 1 + c_idx]
            tc = tc_array[neuron_idx]
            tc_ax.imshow(np.ma.masked_invalid(tc.T), origin='lower',
                         interpolation='nearest', aspect='equal',
                         cmap=_tc_cmap())
            tc_ax.set_title(
                f'n{neuron_idx}\nSI={si[neuron_idx]:.2f} EV={ev[neuron_idx]:.2f}',
                fontsize=6, color=color)
            tc_ax.tick_params(labelsize=5)
            # Colored border to match scatter highlight
            for spine in tc_ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.5)

        # Hide unused columns
        for c_idx in range(len(chosen), m):
            axes[row, 1 + c_idx].axis('off')

    fig.suptitle(f'seed={seed}', fontsize=9, color='grey', y=1.0)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {save_path} (seed={seed})")


def plot_layer_si_ev(all_results, save_dir):
    """Horizontal boxplots of SI and EV across layers (like layer_comparison.svg).

    Produces two figures: layer_si.svg and layer_ev.svg, each with one box per
    layer ordered early → late.
    """
    # Collect per-layer arrays
    layer_names = [r['layer_name'] for r in all_results]
    ordered = get_sorted_layers(layer_names)
    display_order = [ln for ln in ordered if ln in layer_names]
    n = len(display_order)
    if n == 0:
        return

    # Map layer_name → result
    res_map = {r['layer_name']: r for r in all_results}

    section_colors = {
        'enc/cnn': '#0055cc',
        'enc/mlp': '#0099ff',
        'enc/tok': '#44ccff',
        'dyn/sto': '#ff9900',
        'dyn/det': '#ff5500',
        'pol/mlp': '#33aa00',
        'val/mlp': '#996600',
    }

    def _color(ln):
        for prefix, c in section_colors.items():
            if ln.startswith(prefix):
                return c
        return '#888888'

    for metric_key, metric_label, fname in [
        ('SI', 'Spatial Information (bits/spike)', 'layer_si.svg'),
        ('EVs', 'Explained Variance', 'layer_ev.svg'),
    ]:
        fig, ax = plt.subplots(figsize=(8, max(4, n * 0.5)))

        data_raw = [res_map[ln]['metrics'][metric_key] for ln in display_order]
        # Filter out NaN/Inf for clean boxplots
        data = [d[np.isfinite(d)] for d in data_raw]
        n_neurons = [len(d) for d in data]
        labels = [
            ln.replace('/', '/\n') + f' ({nn})'
            for ln, nn in zip(display_order, n_neurons)
        ]

        bp = ax.boxplot(data, vert=False, patch_artist=True,
                        labels=labels, widths=0.6, showfliers=False)

        for patch, ln in zip(bp['boxes'], display_order):
            patch.set_facecolor(_color(ln))
            patch.set_alpha(0.7)

        # Annotate means
        for i, (ln, d) in enumerate(zip(display_order, data), start=1):
            mean_v = np.nanmean(d)
            ax.text(mean_v, i, f' {mean_v:.3f}', va='center', fontsize=7,
                    color='black')

        ax.set_xlabel(metric_label, fontsize=11)
        ax.set_title(f'Per-Layer {metric_label}\n'
                     f'orange line = median, black number = mean',
                     fontsize=12)
        ax.grid(True, axis='x', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', labelsize=8)

        fig.tight_layout()
        out = save_dir / fname
        fig.savefig(out, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved {out}")


def plot_layer_si_ev_filtered(all_results, save_dir, ev_thresh=0.4):
    """Like plot_layer_si_ev but only for neurons with EV > ev_thresh."""
    layer_names = [r['layer_name'] for r in all_results]
    ordered = get_sorted_layers(layer_names)
    display_order = [ln for ln in ordered if ln in layer_names]
    n = len(display_order)
    if n == 0:
        return

    res_map = {r['layer_name']: r for r in all_results}

    section_colors = {
        'enc/cnn': '#0055cc',
        'enc/mlp': '#0099ff',
        'enc/tok': '#44ccff',
        'dyn/sto': '#ff9900',
        'dyn/det': '#ff5500',
        'pol/mlp': '#33aa00',
        'val/mlp': '#996600',
    }

    def _color(ln):
        for prefix, c in section_colors.items():
            if ln.startswith(prefix):
                return c
        return '#888888'

    for metric_key, metric_label, fname in [
        ('SI', 'Spatial Information (bits/spike)',
         f'layer_si_ev_gt{ev_thresh}.svg'),
        ('EVs', 'Explained Variance',
         f'layer_ev_ev_gt{ev_thresh}.svg'),
    ]:
        fig, ax = plt.subplots(figsize=(8, max(4, n * 0.5)))

        data = []
        n_neurons = []
        n_total = []
        for ln in display_order:
            m = res_map[ln]['metrics']
            evs = m['EVs']
            vals = m[metric_key]
            mask = np.isfinite(evs) & (evs > ev_thresh) & np.isfinite(vals)
            data.append(vals[mask])
            n_neurons.append(int(mask.sum()))
            n_total.append(len(vals))

        labels = [
            ln.replace('/', '/\n') + f' ({nn}/{nt})'
            for ln, nn, nt in zip(display_order, n_neurons, n_total)
        ]

        bp = ax.boxplot(data, vert=False, patch_artist=True,
                        labels=labels, widths=0.6, showfliers=False)

        for patch, ln in zip(bp['boxes'], display_order):
            patch.set_facecolor(_color(ln))
            patch.set_alpha(0.7)

        for i, (ln, d) in enumerate(zip(display_order, data), start=1):
            if len(d) > 0:
                mean_v = np.nanmean(d)
                ax.text(mean_v, i, f' {mean_v:.3f}', va='center', fontsize=7,
                        color='black')

        ax.set_xlabel(metric_label, fontsize=11)
        ax.set_title(f'Per-Layer {metric_label} (EV > {ev_thresh})\n'
                     f'orange line = median, black number = mean',
                     fontsize=12)
        ax.grid(True, axis='x', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', labelsize=8)

        fig.tight_layout()
        out = save_dir / fname
        fig.savefig(out, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved {out}")


def plot_layer_summary(all_results, save_path):
    """Cross-layer cell type fraction bar chart."""
    layer_names = [r['layer_name'] for r in all_results]
    n_groups = len(GROUP_NAMES)
    fractions = np.zeros((len(layer_names), n_groups))
    for i, res in enumerate(all_results):
        gids = res['group_ids']
        if len(gids) == 0:
            continue
        for g in range(n_groups):
            fractions[i, g] = np.mean(gids == g)

    fig, ax = plt.subplots(figsize=(max(8, len(layer_names) * 0.6), 5))
    cmap = plt.get_cmap('viridis', n_groups)
    x = np.arange(len(layer_names))
    bottom = np.zeros(len(layer_names))
    for g in range(n_groups):
        ax.bar(x, fractions[:, g], bottom=bottom, label=GROUP_NAMES[g],
               color=cmap(g), width=0.7)
        bottom += fractions[:, g]

    ax.set_xticks(x)
    ax.set_xticklabels(layer_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Fraction')
    ax.set_title('Cell Type Distribution Across Layers')
    ax.legend(fontsize=7, loc='upper right', ncol=2)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def _load_world_meta(data_path):
    """Best-effort world metadata (env_seed/area/fixed_seed/fixed_layout/island)
    for rendering the Crafter world-map reference panel. Preference order:
    (1) a lightweight ``trajectory_meta.json`` sidecar (written by
    eval_trajectory); (2) ``all_episodes.pkl`` metadata, but ONLY if the file is
    small enough to load safely (these can be tens of GB with activations, which
    would OOM — skipped above the size cap); (3) the run's ``config.yaml``
    (data_path.parent), deriving env_seed as main.py does
    (hash((seed, 0)) % 2**32-1). NOTE: the config.yaml fallback uses the
    *training* seed, which is wrong for seed-overridden eval rollouts (e.g.
    `trajectories_seed45` of a seed-104 run); prefer the sidecar for those.
    Returns None if nothing is available."""
    data_path = Path(data_path)
    sidecar = data_path / 'trajectory_meta.json'
    if sidecar.exists():
        try:
            import json
            with open(sidecar) as f:
                meta = json.load(f)
            if meta.get('env_seed') is not None:
                return meta
        except Exception:
            pass
    all_file = data_path / 'all_episodes.pkl'
    # Guard against multi-GB all_episodes.pkl (carries activations) — loading it
    # just for a few scalars would OOM.
    ALL_EP_SIZE_CAP = 200 * 1024 * 1024  # 200 MB
    if all_file.exists() and all_file.stat().st_size <= ALL_EP_SIZE_CAP:
        try:
            with open(all_file, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, dict) and 'episodes' in data:
                meta = {k: v for k, v in data.items() if k != 'episodes'}
                if meta.get('env_seed') is not None:
                    return meta
        except Exception:
            pass
    cfg_path = data_path.parent / 'config.yaml'
    if not cfg_path.exists():
        return None
    cfg = None
    try:
        from ruamel.yaml import YAML
        with open(cfg_path) as f:
            cfg = YAML(typ='safe').load(f)
    except Exception:
        try:
            import yaml
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
        except Exception:
            return None
    if not isinstance(cfg, dict):
        return None
    seed = cfg.get('seed', 0)
    env_cfg = cfg.get('env') if isinstance(cfg.get('env'), dict) else {}
    cr = env_cfg.get('crafter', {}) if isinstance(env_cfg.get('crafter'), dict) else {}
    meta = {
        'env_seed': hash((seed, 0)) % (2 ** 32 - 1),
        'fixed_seed': bool(cr.get('fixed_seed', False)),
        'fixed_layout': bool(cr.get('fixed_layout', False)),
    }
    if cr.get('island_border', False):
        meta['island'] = {
            'fill': cr.get('island_fill', 0.72),
            'roughness': cr.get('island_roughness', 0.16),
            'seed': cr.get('island_seed', -1),
        }
    return meta


def _render_world_img(world_meta, area, frame='tuning'):
    """Render the Crafter world RGB image for the reference panel, reusing
    plot_trajectories' reconstruction. Returns None on any failure (panel is
    then simply omitted).

    ``frame`` ('tuning' y-up, default, or 'native' y-down) must match how the
    overlay is drawn: pass 'native' together with ``native=True`` to the tuning
    maps for Crafter's upright gameplay orientation."""
    if not world_meta:
        return None
    try:
        from plot_trajectories import _render_crafter_world
        meta = dict(world_meta)
        meta.setdefault('area', list(area))
        world_img, _, _ = _render_crafter_world(meta, tile_size=8, frame=frame)
        return world_img
    except Exception as e:
        print(f"  (world-map panel skipped: {e})")
        return None


def plot_population_tuning_map(tc_array, occupancy, layer_name, save_path,
                               normalize='minmax', world_img=None,
                               evs=None, ev_thresh=0.0):
    """Tile every neuron's spatial tuning map and sum them element-wise.

    Each neuron already has a 2D tuning map M_i(x,y) = mean activation of neuron
    i in tile (x,y) (NaN on unvisited tiles). Summing them pixelwise,
    S(x,y) = sum_i M_i(x,y), gives the total population activation each tile
    evokes. The headline question is whether that population map simply mirrors
    where the agent spends its time (occupancy) or carves out its own spatial
    structure — so panel 3 is the raw occupancy and the title reports the
    Pearson r between the two over visited tiles.

    Panels: (1) summed population map, (2) the same normalized (``minmax`` ->
    [0,1], or ``zscore``), (3) occupancy (visit counts), and, when ``world_img``
    is supplied, (4) the Crafter world map for reference (all four share the
    same tile frame so the population structure can be read against terrain).

    Args:
        tc_array: (N_neurons, H, W) tuning curves, NaN = unvisited.
        occupancy: (H, W) visit counts, or None (old pkl) -> panel 3 shows the
            visited mask instead.
        normalize: 'minmax' or 'zscore' for panel 2.
        world_img: optional pre-rendered Crafter world RGB array (from
            plot_trajectories._render_crafter_world, origin='upper'); adds a
            4th reference panel aligned to the same (x, y) tile frame.
        evs: optional (N_neurons,) per-neuron EV reliability. When ``ev_thresh``
            > 0, only neurons with EV >= ev_thresh contribute to the sum — i.e.
            the population map of the spatially *reliable* units only. NaN EVs
            are excluded.
        ev_thresh: EV cutoff for the filter (0 = no filter, use all neurons).

    Returns the Pearson r (summed vs occupancy) or NaN if unavailable.
    """
    n_total = tc_array.shape[0]
    ev_tag = ''
    if ev_thresh and ev_thresh > 0 and evs is not None:
        keep = np.nan_to_num(np.asarray(evs, dtype=float), nan=-np.inf) >= ev_thresh
        if not keep.any():
            print(f"  [population map] no neurons with EV >= {ev_thresh} in "
                  f"{layer_name}; skipping filtered map.")
            return np.nan
        tc_array = tc_array[keep]
        ev_tag = f'  |  EV >= {ev_thresh:g} ({int(keep.sum())}/{n_total} units)'

    # Unvisited tiles are NaN identically across neurons (shared positions).
    visited = ~np.all(np.isnan(tc_array), axis=0)  # (H, W)
    summed = np.nansum(tc_array, axis=0)
    summed = np.where(visited, summed, np.nan)
    n_units = tc_array.shape[0]
    nx, ny = summed.shape
    extent = [-0.5, nx - 0.5, -0.5, ny - 0.5]  # tile frame shared by all panels

    if normalize == 'zscore':
        mu, sd = np.nanmean(summed), np.nanstd(summed)
        norm = (summed - mu) / (sd if sd > 0 else 1.0)
        norm_label = 'z-scored summed activation'
    else:  # minmax
        lo, hi = np.nanmin(summed), np.nanmax(summed)
        norm = (summed - lo) / (hi - lo if hi > lo else 1.0)
        norm_label = 'normalized summed activation [0,1]'

    if occupancy is not None:
        occ = np.where(visited, occupancy, np.nan)
        occ_title, occ_label = 'Occupancy (visit count)', 'visit count'
        v = visited.ravel()
        s, o = summed.ravel()[v], np.asarray(occupancy).ravel()[v]
        r = np.corrcoef(s, o)[0, 1] if s.size > 1 else np.nan
    else:
        occ = np.where(visited, 1.0, np.nan)
        occ_title = 'Visited mask (occupancy counts unavailable)'
        occ_label = 'visited'
        r = np.nan

    n_panels = 4 if world_img is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 6))
    panels = [
        (summed, f'Summed population map\nsum_i tuning_i(x,y)  ({n_units} units)',
         _tc_cmap(), 'summed activation'),
        (norm, f'Normalized ({normalize})', _tc_cmap(), norm_label),
        (occ, occ_title, 'hot', occ_label),
    ]
    for ax, (grid, title, cmap, cbar_label) in zip(axes, panels):
        im = ax.imshow(np.ma.masked_invalid(grid.T), origin='lower',
                       interpolation='nearest', cmap=cmap, aspect='equal',
                       extent=extent)
        plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    if world_img is not None:
        ax = axes[3]
        # World image is oriented for origin='upper'; the tile extent puts it in
        # the same (x, y) frame as the origin='lower' population/occupancy panels.
        ax.imshow(world_img, origin='upper', aspect='equal', extent=extent)
        ax.set_title('Crafter world', fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    suptitle = f'{layer_name}: population tuning map vs occupancy{ev_tag}'
    if np.isfinite(r):
        suptitle += f'  —  Pearson r(summed, occupancy) = {r:.3f}'
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    return r


def _emit_population_maps(res, occupancy, layer_dir, world_img, ev_thresh=0.0):
    """Write the unfiltered population map, plus (when ev_thresh > 0) an
    EV-filtered one (reliable units only) to population_map_ev{thresh}.svg."""
    ln = res['layer_name']
    evs = res['metrics'].get('EVs')
    r = plot_population_tuning_map(
        res['tuning_curves'], occupancy, ln,
        layer_dir / 'population_map.svg', world_img=world_img)
    print(f"  {ln}: population map r(summed, occupancy) = {r:.3f}")
    if ev_thresh and ev_thresh > 0:
        rf = plot_population_tuning_map(
            res['tuning_curves'], occupancy, ln,
            layer_dir / f'population_map_ev{ev_thresh:g}.svg',
            world_img=world_img, evs=evs, ev_thresh=ev_thresh)
        if np.isfinite(rf):
            print(f"  {ln}: population map (EV>={ev_thresh:g}) r = {rf:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def get_sorted_layers(layers):
    """Sort layer names by LAYER_ORDER, unknowns appended."""
    ordered = [ln for ln in LAYER_ORDER if ln in layers]
    ordered += sorted(k for k in layers if k not in LAYER_ORDER)
    return ordered


def extract_facing(episodes):
    """Extract facing direction from episodes, concatenated and aligned."""
    all_facing = []
    for ep in episodes:
        if 'player_facing' in ep and len(ep['player_facing']) > 0:
            f = np.array(ep['player_facing'], dtype=np.float32)
            all_facing.append(f)
        else:
            return None  # If any episode lacks facing, skip HD analysis
    if not all_facing:
        return None
    return np.concatenate(all_facing)


def extract_facing_aligned(episodes, groups):
    """Extract facing, aligned with the layer data (same episode filtering)."""
    all_facing = []
    unique_eps = np.unique(groups)
    valid_eps = []
    for i, ep in enumerate(episodes):
        if 'player_pos' not in ep:
            continue
        valid_eps.append(i)

    for ep_idx in valid_eps:
        ep = episodes[ep_idx]
        if 'player_facing' not in ep or len(ep['player_facing']) == 0:
            return None
        p = np.array(ep['player_pos'], dtype=np.float32)
        f = np.array(ep['player_facing'], dtype=np.float32)
        T = min(len(p), len(f))
        # Also check act/* key lengths to match prepare_data_layers truncation
        act_keys = [k for k in ep if k.startswith('act/')]
        for k in act_keys:
            arr = ep.get(k)
            if arr is not None and len(arr) > 0:
                T = min(T, len(arr))
        all_facing.append(f[:T])

    if not all_facing:
        return None
    return np.concatenate(all_facing)


def main():
    parser = argparse.ArgumentParser(
        description='Spatial tuning curve analysis for DreamerV3 representations')
    parser.add_argument('--data', default=None,
                        help='Path to trajectory data directory')
    parser.add_argument('--test_data', default=None,
                        help='Path to held-out trajectory data for EV reliability')
    parser.add_argument('--save', default=None,
                        help='Output directory for results')
    parser.add_argument('--layers', nargs='*', default=None,
                        help='Specific layers to analyze (default: all)')
    parser.add_argument('--max_neurons', type=int, default=0,
                        help='Max neurons per layer (0=all)')
    parser.add_argument('--no_hd', action='store_true',
                        help='Skip head direction analysis')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip plot generation')
    parser.add_argument('--pop_ev_thresh', type=float, default=0.0,
                        help='EV cutoff for the population tuning map: only '
                             'neurons with EV >= this contribute to the summed '
                             'map (0 = use all neurons). Filtered output is '
                             'saved as population_map_ev{thresh}.svg alongside '
                             'the unfiltered population_map.svg.')
    parser.add_argument('--n_jobs', type=int, default=1,
                        help='Parallel workers (-1=all CPUs)')
    # Classification thresholds
    parser.add_argument('--SI_thresh', type=float, default=0.5) 
    parser.add_argument('--EV_thresh', type=float, default=0.5) #used for cell-type classificatoin Upper bound
    parser.add_argument('--EV_unthresh', type=float, default=0.15) #also used for cell type class. lower poind
    parser.add_argument('--HD_thresh', type=float, default=0.5)
    parser.add_argument('--smooth_sigma', type=float, default=0,
                        help='Gaussian smoothing sigma (bins) on tuning curves before SI (0=off)')
    parser.add_argument('--peak_smooth_sigma', type=float, default=1.5,
                        help='Gaussian sigma (pixels) for smoothing tuning curves before peak counting (0=off)')
    parser.add_argument('--peak_threshold_frac', type=float, default=0.75,
                        help='Fraction of tuning curve max below which peaks are discarded (default 0.75)')
    parser.add_argument('--peak_prominence_frac', type=float, default=0.1,
                        help='Min prominence as fraction of tuning curve range (default 0.1)')
    parser.add_argument('--peak_method', choices=['fields', 'prominence'],
                        default='fields',
                        help="which #peaks drives pf_peaks/single_field: 'fields' "
                             "(connected supra-threshold regions, default) or "
                             "'prominence' (2-D find_peaks: local maxima with "
                             "topographic prominence >= peak_prominence_frac*range). "
                             "Both are stored as pf_peaks_fields / pf_peaks_prom.")
    parser.add_argument('--ev_filter', type=float, default=0.4,
                        help='EV cutoff for filtered SI/EV boxplots (default 0.4)') #used for "exmple tuning curves" 
    parser.add_argument('--dist_cutoff', type=float, default=7,
                        help='Max distance (tiles) for spatial autocorr weight matrix. '
                             'Pairs beyond this get weight 0. 0=no cutoff (default 7)')
    parser.add_argument('--min_bbox', type=float, default=0,
                        help='Min bounding-box area (tiles²) to keep an episode (0=no filter)')
    parser.add_argument('--interactive', action='store_true',
                        help='Show interactive SI vs EV scatter (click to see tuning curves)')
    parser.add_argument('--max_episodes', type=int, default=0,
                        help='Max episodes to use (0=all)')
    parser.add_argument('--area', type=int, nargs=2, default=None,
                        help='World area as W H (e.g. --area 32 32). '
                             'Overrides metadata. If not set, read from '
                             'metadata or inferred from positions.')
    parser.add_argument('--from_pkl', default=None,
                        help='Load precomputed tuning_results.pkl and show interactive viewer (no recomputation)')
    parser.add_argument('--plot_autocorr', action='store_true',
                        help='With --from_pkl: generate tuning+autocorr plots instead of interactive viewer')
    parser.add_argument('--save_neurons', default=None,
                        help='With --from_pkl: comma-separated neuron numbers to '
                             'save as standalone tuning-curve SVGs (no interaction). '
                             'e.g. --save_neurons 3,17,42. Uses --layers to pick the '
                             'layer(s); output goes to --save (or the pkl dir).')
    pp.add_presentable_arg(parser)
    args = parser.parse_args()
    pp.maybe_apply(args, poster=True, small_figsize=False)  # Tier-2 poster; no-op unless --presentable

    # Interactive viewer or autocorr plots from precomputed pkl
    if args.from_pkl:
        with open(args.from_pkl, 'rb') as f:
            results_dict = pickle.load(f)
        layers = results_dict['layers']
        layer_names = list(layers.keys())

        # --plot_autocorr: batch generate tuning+autocorr plots
        if args.plot_autocorr:
            # Recompute spatial autocorrelation metrics (dist_cutoff may differ)
            dc = getattr(args, 'dist_cutoff', 0)
            _autocorr_layers = [ln for ln in layer_names if ln in args.layers] if args.layers else layer_names
            for ln in _autocorr_layers:
                ld = layers[ln]
                print(f"  Computing spatial autocorr metrics for {ln} (dist_cutoff={dc})...")
                m, g, go = _compute_spatial_autocorr_metrics(ld['tuning_curves'], dist_cutoff=dc)
                ld['metrics']['morans_i'] = m
                ld['metrics']['gearys_c'] = g
                ld['metrics']['getis_ord_g'] = go
            pkl_path = Path(args.from_pkl)
            out_dir = Path(args.save) if args.save else pkl_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            ordered = get_sorted_layers(layer_names)
            if args.layers:
                ordered = [ln for ln in ordered if ln in args.layers]
            # World map for the tuning-map backgrounds (unvisited tiles show terrain)
            world_img = _render_world_img(
                results_dict.get('world_meta'),
                list(layers[ordered[0]]['tuning_curves'].shape[1:])) if ordered else None
            for ln in ordered:
                ld = layers[ln]
                safe_name = ln.replace('/', '_')
                layer_dir = out_dir / safe_name
                layer_dir.mkdir(parents=True, exist_ok=True)
                plot_tuning_with_autocorr(
                    ld['tuning_curves'], ld['metrics'], ln,
                    layer_dir / 'tuning_with_autocorr.pdf',
                    n_examples=10, sort_by='EV', world_img=world_img,
                )
                for metric_name in ('morans_i', 'gearys_c', 'getis_ord_g', 'fieldsize', 'pf_peaks', 'coherence', 'sparsity'):
                    plot_example_tuning_curves(
                        ld['tuning_curves'], ld['metrics'],
                        ld.get('group_ids', np.zeros(len(ld['metrics']['SI']), dtype=int)),
                        ln,
                        layer_dir / f'example_tuning_curves_{metric_name}.pdf',
                        sort_by=metric_name,
                        ev_filter=args.ev_filter,
                        show_autocorr=(metric_name == 'pf_peaks'),
                        world_img=world_img,
                        two_tailed=(metric_name in ('sparsity', 'coherence')),
                    )
            print("Done.")
            return

        # Batch reclassify + replot when --save is provided (non-interactive)
        if args.save and not args.interactive and not args.save_neurons:
            save_dir = Path(args.save)
            save_dir.mkdir(parents=True, exist_ok=True)

            # Rebuild all_results list from pkl layers
            all_results = []
            ordered = get_sorted_layers(layer_names)
            if args.layers:
                ordered = [ln for ln in ordered if ln in args.layers]
            for ln in ordered:
                ld = layers[ln]
                cell_groups, group_ids = classify_cells(
                    ld['metrics'],
                    SI_thresh=args.SI_thresh,
                    EV_thresh=args.EV_thresh,
                    EV_unthresh=args.EV_unthresh,
                    HD_thresh=args.HD_thresh,
                )
                all_results.append({
                    'layer_name': ln,
                    'tuning_curves': ld['tuning_curves'],
                    'metrics': ld['metrics'],
                    'cell_groups': cell_groups,
                    'group_ids': group_ids,
                })

            # Infer area from tuning curve shape
            tc0 = all_results[0]['tuning_curves']
            area = list(tc0.shape[1:])  # (n_neurons, H, W) -> [H, W]
            occupancy = results_dict.get('occupancy')  # None for old pkls
            world_img = _render_world_img(results_dict.get('world_meta'), area)

            # Plots
            if not args.no_plots:
                print("\nGenerating plots...")
                for res in all_results:
                    ln = res['layer_name']
                    safe_name = ln.replace('/', '_')
                    layer_dir = save_dir / safe_name
                    layer_dir.mkdir(parents=True, exist_ok=True)
                    plot_si_ev_scatter(
                        res['metrics'], res['group_ids'], ln,
                        layer_dir / 'si_ev_scatter.svg',
                        tc_array=res['tuning_curves'],
                    )
                    plot_cell_types(
                        res['group_ids'], ln,
                        layer_dir / 'cell_types.svg',
                    )
                    plot_example_tuning_curves(
                        res['tuning_curves'], res['metrics'], res['group_ids'], ln,
                        layer_dir / 'example_tuning_curves.pdf',
                        area=area, sort_by='SI', world_img=world_img,
                    )
                    plot_example_tuning_curves(
                        res['tuning_curves'], res['metrics'], res['group_ids'], ln,
                        layer_dir / 'example_tuning_curves_ev.pdf',
                        area=area, sort_by='EV', world_img=world_img,
                    )
                    _emit_population_maps(res, occupancy, layer_dir, world_img,
                                          ev_thresh=args.pop_ev_thresh)
                if len(all_results) > 1:
                    plot_layer_summary(all_results, save_dir / 'layer_summary.svg')
                    plot_layer_si_ev(all_results, save_dir)
                    plot_layer_si_ev_filtered(all_results, save_dir, ev_thresh=args.ev_filter)
                    plot_layer_si_ev_grid(all_results, save_dir / 'layer_si_ev_grid.svg', ev_thresh=args.EV_thresh)
                print(f"Plots saved to {save_dir}")
            print("Done.")
            return

        # Save specific neurons by number as standalone SVGs (no interaction)
        if args.save_neurons:
            out_dir = Path(args.save) if args.save else Path(args.from_pkl).parent
            out_dir.mkdir(parents=True, exist_ok=True)
            sel_layers = ([ln for ln in layer_names if ln in args.layers]
                          if args.layers else layer_names)
            if not sel_layers:
                parser.error(f"--layers {args.layers} matched no layer in the pkl "
                             f"(available: {layer_names})")
            idxs = [int(s) for s in args.save_neurons.split(',') if s.strip() != '']
            for ln in sel_layers:
                ld = layers[ln]
                tc = ld['tuning_curves']
                n = tc.shape[0]
                safe = ln.replace('/', '_')
                for idx in idxs:
                    if idx < 0 or idx >= n:
                        print(f"  skip neuron {idx}: out of range for {ln} (0..{n-1})")
                        continue
                    out = out_dir / f'{safe}_neuron{idx}_tuning.svg'
                    save_neuron_tuning_svg(tc, ld['metrics'], ln, idx, out)
                    print(f"  saved {ln} neuron {idx} -> {out}")
            print("Done.")
            return

        # Interactive viewer
        interactive_save_dir = Path(args.save) if args.save else Path(args.from_pkl).parent
        if len(layer_names) == 1:
            ln = layer_names[0]
        else:
            print("Available layers:")
            for i, ln in enumerate(layer_names):
                n = len(layers[ln]['metrics']['SI'])
                print(f"  [{i}] {ln} ({n} neurons)")
            choice = input("Select layer number (or 'all' for sequential): ").strip()
            if choice == 'all':
                for ln in layer_names:
                    ld = layers[ln]
                    _interactive_si_ev(ld['metrics'], ln, ld['tuning_curves'],
                                       save_dir=interactive_save_dir)
                print("Done.")
                return
            ln = layer_names[int(choice)]
        ld = layers[ln]
        _interactive_si_ev(ld['metrics'], ln, ld['tuning_curves'],
                           save_dir=interactive_save_dir)
        return

    if not args.data or not args.save:
        parser.error("--data and --save are required unless using --from_pkl")

    save_dir = Path(args.save)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load episodes — lightweight approach to avoid OOM.
    # 1) Identify episode files and discover layers from first file only
    # 2) Load lightweight data (pos, facing) from all episodes
    # 3) Per-layer analysis reloads activations one layer at a time from files
    data_path = Path(args.data)
    ep_files = sorted(data_path.glob('episode_*.pkl'))
    if args.max_episodes > 0:
        ep_files = ep_files[:args.max_episodes]
    if not ep_files:
        raise ValueError(f"No episode_*.pkl files found in {data_path}")
    print(f"Found {len(ep_files)} episode files in {data_path}")

    # Discover layer names from first episode only
    with open(ep_files[0], 'rb') as f:
        first_ep = pickle.load(f)
    layer_names = [k[len('act/'):] for k in first_ep if k.startswith('act/')]
    del first_ep
    if not layer_names:
        print("  No act/* layers found, falling back to deter/stoch only")
        layer_names = ['dyn/deter', 'dyn/stoch']
    ordered = get_sorted_layers(layer_names)
    if args.layers:
        ordered = [ln for ln in ordered if ln in args.layers]
    print(f"  Layers to analyze: {ordered}")

    # Load lightweight data only (pos, facing, achievements — no activations)
    print(f"Loading lightweight episode data...")
    lightweight_eps = []
    for ep_file in ep_files:
        with open(ep_file, 'rb') as f:
            ep = pickle.load(f)
        light = {k: ep[k] for k in ['player_pos', 'player_facing', 'reward',
                                      'action', 'achievements']
                 if k in ep}
        light['_source_file'] = ep_file
        lightweight_eps.append(light)
        del ep
    gc.collect()
    print(f"  {len(lightweight_eps)} episodes loaded (lightweight)")

    if args.min_bbox > 0:
        n_before = len(lightweight_eps)
        lightweight_eps = filter_stuck_episodes(lightweight_eps, args.min_bbox)
        print(f"  {n_before} → {len(lightweight_eps)} episodes after bbox filter "
              f"(min_bbox={args.min_bbox})")

    if args.area:
        area = tuple(args.area)
    else:
        all_pos = np.concatenate([ep['player_pos'] for ep in lightweight_eps])
        area = (int(all_pos[:, 0].max()) + 1, int(all_pos[:, 1].max()) + 1)
        print(f"  (area inferred from position data)")
    print(f"  Area: {area}")

    # Occupancy map (visit counts) at the same integer-tile binning the tuning
    # curves use — stored in the pkl so the population map regenerates under
    # --from_pkl without the raw trajectories.
    occ_pos = np.concatenate([ep['player_pos'][:, :2] for ep in lightweight_eps])
    occupancy = np.zeros((area[0], area[1]), dtype=np.float64)
    occ_ix = np.clip(np.round(occ_pos[:, 0]).astype(int), 0, area[0] - 1)
    occ_iy = np.clip(np.round(occ_pos[:, 1]).astype(int), 0, area[1] - 1)
    np.add.at(occupancy, (occ_ix, occ_iy), 1.0)

    # World-map metadata for the population-map reference panel (stored in the
    # pkl so the 4th panel regenerates under --from_pkl).
    world_meta = _load_world_meta(args.data)

    # Build episode file index from surviving (post-filter) episodes
    ep_file_index = [(i, ep['_source_file']) for i, ep in enumerate(lightweight_eps)]

    # Load test data if provided — same lightweight approach
    test_ep_file_index = None
    if args.test_data:
        test_data_path = Path(args.test_data)
        test_ep_files = sorted(test_data_path.glob('episode_*.pkl'))
        print(f"Found {len(test_ep_files)} test episode files in {test_data_path}")
        test_light = []
        for ep_file in test_ep_files:
            with open(ep_file, 'rb') as f:
                ep = pickle.load(f)
            light = {k: ep[k] for k in ['player_pos', 'player_facing', 'reward',
                                          'action', 'achievements']
                     if k in ep}
            light['_source_file'] = ep_file
            test_light.append(light)
            del ep
        gc.collect()
        if args.min_bbox > 0:
            n_before = len(test_light)
            test_light = filter_stuck_episodes(test_light, args.min_bbox)
            print(f"  {n_before} → {len(test_light)} test episodes after bbox filter")
        test_ep_file_index = [(i, ep['_source_file']) for i, ep in enumerate(test_light)]
        del test_light
        gc.collect()

    # Analyze each layer — reload activations from individual episode files
    all_results = []
    facing = None  # extracted from first layer load
    test_facing = None

    for li, ln in enumerate(ordered):
        print(f"\n--- Loading layer: {ln} ---")
        need_facing = (li == 0 and not args.no_hd)
        if need_facing:
            X, pos, groups, facing = _reload_layer_from_files(
                ep_file_index, ln, return_facing=True)
        else:
            X, pos, groups = _reload_layer_from_files(ep_file_index, ln)
        if args.max_neurons > 0 and X.shape[1] > args.max_neurons:
            X = X[:, :args.max_neurons]
        mem_mb = X.nbytes / 1e6
        print(f"  {ln}: {X.shape} ({mem_mb:.0f} MB)")

        test_X, test_pos, test_groups = None, None, None
        if test_ep_file_index is not None:
            if need_facing:
                test_X, test_pos, test_groups, test_facing = _reload_layer_from_files(
                    test_ep_file_index, ln, return_facing=True)
            else:
                test_X, test_pos, test_groups = _reload_layer_from_files(
                    test_ep_file_index, ln)
            if args.max_neurons > 0 and test_X.shape[1] > args.max_neurons:
                test_X = test_X[:, :args.max_neurons]

        result = analyze_layer(
            ln, X, pos, groups, area,
            facing=facing,
            test_activations=test_X,
            test_positions=test_pos,
            test_groups=test_groups,
            compute_hd=not args.no_hd and facing is not None,
            smooth_sigma=args.smooth_sigma,
            dist_cutoff=args.dist_cutoff,
            peak_smooth_sigma=args.peak_smooth_sigma,
            peak_threshold_frac=args.peak_threshold_frac,
            peak_prominence_frac=args.peak_prominence_frac,
            peak_method=args.peak_method,
        )
        all_results.append(result)

        # Free the large activation array before next layer
        del X, pos, groups, test_X, test_pos, test_groups
        gc.collect()

    # Reclassify with custom thresholds if provided
    for res in all_results:
        res['cell_groups'], res['group_ids'] = classify_cells(
            res['metrics'],
            SI_thresh=args.SI_thresh,
            EV_thresh=args.EV_thresh,
            EV_unthresh=args.EV_unthresh,
            HD_thresh=args.HD_thresh,
        )

    # Save results
    results_dict = {
        'metadata': {
            'data_path': str(args.data),
            'test_data_path': str(args.test_data) if args.test_data else None,
            'area': area,
            'n_episodes': len(ep_file_index),
            'n_test_episodes': len(test_ep_file_index) if test_ep_file_index else 0,
            'group_names': GROUP_NAMES,
            'thresholds': {
                'SI_thresh': args.SI_thresh,
                'EV_thresh': args.EV_thresh,
                'EV_unthresh': args.EV_unthresh,
                'HD_thresh': args.HD_thresh,
            },
        },
        'occupancy': occupancy,
        'world_meta': world_meta,
        'layers': {},
    }
    for res in all_results:
        ln = res['layer_name']
        results_dict['layers'][ln] = {
            'tuning_curves': res['tuning_curves'],
            'metrics': res['metrics'],
            'cell_groups': {k: v for k, v in res['cell_groups'].items()},
            'group_ids': res['group_ids'],
            'hd_tuning_curves': res.get('hd_tuning_curves'),
        }

    results_path = save_dir / 'tuning_results.pkl'
    with open(results_path, 'wb') as f:
        pickle.dump(results_dict, f)
    print(f"\nResults saved to {results_path}")

    # Print summary
    print("\n=== Summary ===")
    for res in all_results:
        ln = res['layer_name']
        gids = res['group_ids']
        n = len(gids)
        print(f"\n  {ln} ({n} neurons):")
        for g, name in enumerate(GROUP_NAMES):
            count = np.sum(gids == g)
            pct = 100 * count / n if n > 0 else 0
            print(f"    {name:20s}: {count:5d} ({pct:5.1f}%)")

    # Plots
    if not args.no_plots:
        print("\nGenerating plots...")
        world_img = _render_world_img(world_meta, area)
        for res in all_results:
            ln = res['layer_name']
            safe_name = ln.replace('/', '_')
            layer_dir = save_dir / safe_name
            layer_dir.mkdir(parents=True, exist_ok=True)

            plot_si_ev_scatter(
                res['metrics'], res['group_ids'], ln,
                layer_dir / 'si_ev_scatter.svg',
                tc_array=res['tuning_curves'],
                interactive=args.interactive,
            )
            plot_cell_types(
                res['group_ids'], ln,
                layer_dir / 'cell_types.svg',
            )
            plot_example_tuning_curves(
                res['tuning_curves'], res['metrics'], res['group_ids'], ln,
                layer_dir / 'example_tuning_curves.pdf',
                area=area, sort_by='SI', world_img=world_img,
            )
            plot_example_tuning_curves(
                res['tuning_curves'], res['metrics'], res['group_ids'], ln,
                layer_dir / 'example_tuning_curves_ev.pdf',
                area=area, sort_by='EV', world_img=world_img,
            )
            plot_tuning_with_autocorr(
                res['tuning_curves'], res['metrics'], ln,
                layer_dir / 'tuning_with_autocorr.pdf',
                n_examples=10, sort_by='EV', world_img=world_img,
            )
            _emit_population_maps(res, occupancy, layer_dir, world_img,
                                  ev_thresh=args.pop_ev_thresh)
            for metric_name in ('morans_i', 'gearys_c', 'getis_ord_g', 'fieldsize', 'pf_peaks', 'coherence', 'sparsity'):
                plot_example_tuning_curves(
                    res['tuning_curves'], res['metrics'], res['group_ids'], ln,
                    layer_dir / f'example_tuning_curves_{metric_name}.pdf',
                    area=area, sort_by=metric_name,
                    ev_filter=args.ev_filter,
                    show_autocorr=(metric_name == 'pf_peaks'),
                    world_img=world_img,
                    two_tailed=(metric_name in ('sparsity', 'coherence')),
                )

        if len(all_results) > 1:
            plot_layer_summary(all_results, save_dir / 'layer_summary.svg')
            plot_layer_si_ev(all_results, save_dir)
            plot_layer_si_ev_filtered(all_results, save_dir, ev_thresh=args.ev_filter)
            plot_layer_si_ev_grid(all_results, save_dir / 'layer_si_ev_grid.svg', ev_thresh=args.EV_thresh)

        print(f"Plots saved to {save_dir}")

    print("\nDone.")

    log_run_info(save_dir, 'tuning_curve', vars(args))


if __name__ == '__main__':
    main()
