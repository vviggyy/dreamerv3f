#!/bin/bash
# =====================================================================
# pipeline/estimate_resources.sh — pre-submit disk + GPU-hour estimate for a
# run_0All_* wrapper, checked against the free quota of the filesystem that
# ./logdir resolves to. Called by pipeline/submit_split.sh before submitting;
# also usable on its own:
#
#   bash pipeline/estimate_resources.sh <wrapper.sh> <n_nets> [phases]
#
# Exit 0 = fits (or check disabled / quota unreadable), 3 = estimated peak does
# not fit (submit_split aborts unless DISK_CHECK=warn).
#
# Priors (measured 2026-12-22 on ~60 completed 25m cowmob-A nets, see
# memory resource-priors.md):
#   trajectories (full activations) = 0.343 MB per eval step (r=0.98 vs steps),
#     i.e. EVAL_EPISODES x avg episode length; median ep length 647 -> ~21 GB/net,
#     long-survival nets up to ~2.8k -> ~94 GB. vitals-only eval ~0.002 MB/step.
#   everything else kept per net (ckpt, plots, tuning, decode) ~0.9 GB.
#   25m H100: train 11.7 h per 1.1M steps, analysis 0.55 h. 1m: 7.4 h / 0.24 h.
#   NOTE size1m trajectory size is unmeasured -> the 25m rate is used (upper bound).
#
# Worst-case peak = every net's eval finishes before any analysis deletes its
# trajectories (analysis competes with training for GPUs), so the peak is
# n_nets x per-net trajectories even when DELETE_TRAJECTORIES=true.
#
# Knobs (env):
#   DISK_CHECK      on (default: abort if peak > free - margin) | warn | off
#   DISK_MARGIN_GB  headroom kept free on the (shared!) fileset (default 200)
#   EST_EP_LEN      assumed mean eval episode length (default 647 = measured median)
#   EST_EP_LEN_HI   pessimistic length for the "high" line (default 2000)
#   EST_MB_PER_STEP override the per-step trajectory size (default 0.343)
# =====================================================================
set -uo pipefail

WRAPPER="${1:?usage: estimate_resources.sh <wrapper.sh> <n_nets> [phases]}"
N="${2:?n_nets}"
PHASES="${3:-train eval analysis}"
DISK_CHECK="${DISK_CHECK:-on}"
[ "$DISK_CHECK" = off ] && { echo "[estimate] DISK_CHECK=off — skipped"; exit 0; }
cd "$(dirname "$0")/.."

# Resolve the knobs the wrapper would end up with: defaults.sh, then the
# wrapper's own assignments of the few knobs that matter (env overrides are
# honoured exactly as in the wrapper, since it uses := / :- forms).
read -r SIZE EVAL_EPISODES DELETE_TRAJ RUN_ANALYSIS ENV_STEPS < <(
    set +eu
    HERE="$PWD"
    # replay IN FILE ORDER: wrappers set ': ${X:=v}' defaults BEFORE sourcing
    # defaults.sh and plain overrides AFTER it, so order decides the value.
    eval "$(grep -E '^[[:space:]]*(SIZE|EVAL_EPISODES|ENV_STEPS|RUN_ANALYSIS)=|^[[:space:]]*: "\$\{(DELETE_TRAJECTORIES|RUN_ANALYSIS|ENV_STEPS|SIZE)|^[[:space:]]*source .*pipeline/defaults\.sh' "$WRAPPER")" >/dev/null 2>&1
    grep -qE '^[[:space:]]*source .*pipeline/defaults\.sh' "$WRAPPER" || source pipeline/defaults.sh >/dev/null 2>&1
    echo "${SIZE:-size25m} ${EVAL_EPISODES:-100} ${DELETE_TRAJECTORIES:-false} ${RUN_ANALYSIS:-true} ${ENV_STEPS:-1100000}"
)

MB_STEP="${EST_MB_PER_STEP:-0.343}"
[ "$RUN_ANALYSIS" != true ] && MB_STEP="${EST_MB_PER_STEP:-0.002}"
L="${EST_EP_LEN:-647}"; LHI="${EST_EP_LEN_HI:-2000}"
KEEP_GB=0.9
has() { [[ " $PHASES " == *" $1 "* ]]; }

case "$SIZE" in
    size25m) TRAIN_H=11.7; ANA_H=0.55 ;;
    size1m)  TRAIN_H=7.4;  ANA_H=0.24 ;;
    *)       TRAIN_H="";   ANA_H="" ;;
esac

# Which fileset does ./logdir live on (follows the symlink after the pi move)?
LOGROOT="$(readlink -f logdir 2>/dev/null || echo "$PWD/logdir")"
case "$LOGROOT" in
    */pi/levenstein*)  FS="radev:pi_levenstein" ;;
    */scratch/*)       FS="radev:scratch" ;;
    */project/*)       FS="radev:project" ;;
    *)                 FS="" ;;
esac
FREE=""
if [ -n "$FS" ] && command -v getquota >/dev/null; then
    FREE=$(getquota 2>/dev/null | awk -v fs="$FS" '$1==fs && ($2=="GRP"||$2=="FILESET"||$2=="USR") {print $4-$3; exit}')
fi

awk -v n="$N" -v eps="$EVAL_EPISODES" -v mb="$MB_STEP" -v L="$L" -v LHI="$LHI" \
    -v keep="$KEEP_GB" -v del="$DELETE_TRAJ" -v ev="$(has eval && echo 1 || echo 0)" \
    -v tr="$(has train && echo 1 || echo 0)" -v an="$(has analysis && echo 1 || echo 0)" \
    -v th="$TRAIN_H" -v ah="$ANA_H" -v steps="$ENV_STEPS" -v free="$FREE" \
    -v margin="${DISK_MARGIN_GB:-200}" -v fs="$FS" -v root="$LOGROOT" -v size="$SIZE" \
    -v ra="$RUN_ANALYSIS" -v mode="$DISK_CHECK" '
BEGIN {
    traj   = ev * eps * L   * mb / 1024          # GB per net
    trajhi = ev * eps * LHI * mb / 1024
    peak   = n * (traj   + tr*keep)
    peakhi = n * (trajhi + tr*keep)
    final  = n * (tr*keep + (del=="true" ? 0 : traj))
    printf "[estimate] %s, %d net(s), phases: %s%s%s\n", size, n, (tr?"train ":""), (ev?"eval ":""), (an?"analysis":"")
    printf "[estimate]   eval: %d eps, %s eval, DELETE_TRAJECTORIES=%s\n", eps, (ra=="true"?"full-activation":"vitals-only"), del
    printf "[estimate]   trajectories/net: ~%.1f GB (ep len %d), up to ~%.0f GB (ep len %d)\n", traj, L, trajhi, LHI
    printf "[estimate]   PEAK disk (all evals before any analysis): ~%.0f GB  (pessimistic %.0f GB)\n", peak, peakhi
    printf "[estimate]   kept after the run: ~%.0f GB\n", final
    if (th != "") {
        gh = n * (tr*th*steps/1100000 + an*ah)
        printf "[estimate]   GPU-hours: ~%.0f (train %.1f h/net at %d steps + analysis %.2f h/net)\n", gh, th*steps/1100000, steps, ah
    } else printf "[estimate]   GPU-hours: no prior for %s\n", size
    if (free == "") { printf "[estimate]   free quota on %s: UNKNOWN (getquota unavailable) — not checked\n", root; exit 0 }
    printf "[estimate]   free on %s: %d GB (margin %d GB kept)\n", fs, free, margin
    if (peak > free - margin) {
        printf "[estimate] !! estimated peak %.0f GB does NOT fit in %d GB free - %d GB margin.\n", peak, free, margin
        printf "[estimate] !! Free space, submit fewer tasks, or rerun with DISK_CHECK=warn to submit anyway.\n"
        exit (mode=="warn" ? 0 : 3)
    }
    if (peakhi > free - margin)
        printf "[estimate]   OK for typical nets; the pessimistic case (%.0f GB) would not fit — watch long-survival nets.\n", peakhi
    else printf "[estimate]   OK: fits even in the pessimistic case.\n"
}'
