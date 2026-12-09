#!/bin/bash
# =====================================================================
# pipeline/submit_split.sh — submit a run_0All_* wrapper as THREE chained jobs
# so a GPU is held only while it is needed:
#
#   1. train     steps 1-2    GPU (any of H100/H200/A100, first free)
#   2. eval      steps 3-3c   CPU only (step 3 runs --jax.platform cpu)
#   3. analysis  steps 4-12b  GPU
#
# eval waits for train to SUCCEED (array jobs: task-by-task via aftercorr, so
# seed 3's eval starts as soon as seed 3 finishes training). analysis waits for
# eval to FINISH, whatever its exit code (afterany, submitted one job per array
# task so it stays task-by-task): a spurious non-zero eval exit can no longer
# cancel analysis, and a real eval failure is still caught because the analysis
# phase refuses to start without the step-3 stamp. Fix and resubmit a failed
# phase — the stamp files resume from where it stopped.
#
# Usage:
#   bash pipeline/submit_split.sh run_0All_cowmobsweep_A_seeds.sh            # uses the wrapper's --array
#   bash pipeline/submit_split.sh run_0All_cowmobsweep_A_seeds.sh 0-6%4      # override array spec
#   PHASES="eval analysis" bash pipeline/submit_split.sh WRAPPER 1           # resume later phases only
# Env vars (all optional) pass through to the wrapper as usual (sbatch exports
# the environment), e.g. PERCOND_MANIFOLD=true bash pipeline/submit_split.sh ...
#
# Resource overrides (sbatch CLI options beat the wrapper's #SBATCH header):
#   GPU_REQ   default: --partition=gpu --qos=qos_levenstein --gres=gpu:h100:1  (lab QOS: H100-only,
#             8 lab-wide; overflow e.g. GPU_REQ="--partition=gpu --qos=qos_nmi --gres=gpu:h200:1")
#   EVAL_REQ  default: --partition=day --qos=normal --gres=none --cpus-per-task=8 --time=24:00:00 (day max 24h)
#   SUBMIT_DRY_RUN=1  print the sbatch commands instead of submitting
#   AFTER_JOB=<id>    make the first listed phase wait on an already-submitted job
# =====================================================================
set -euo pipefail

WRAPPER="${1:?usage: submit_split.sh <run_0All_wrapper.sh> [array_spec]}"
ARRAY="${2:-}"
[ -f "$WRAPPER" ] || { echo "no such wrapper: $WRAPPER"; exit 1; }

PHASES="${PHASES:-train eval analysis}"
GPU_REQ=(${GPU_REQ:---partition=gpu --qos=qos_levenstein --gres=gpu:h100:1})
EVAL_REQ=(${EVAL_REQ:---partition=day --qos=normal --gres=none --cpus-per-task=8 --time=24:00:00})

NAME="$(grep -m1 -oP '^#SBATCH --job-name=\K\S+' "$WRAPPER" || basename "$WRAPPER" .sh)"
IS_ARRAY=false
{ [ -n "$ARRAY" ] || grep -q '^#SBATCH --array=' "$WRAPPER"; } && IS_ARRAY=true
ARRAY_OPT=(); [ -n "$ARRAY" ] && ARRAY_OPT=(--array="$ARRAY")
DEP_KIND=afterok; [ "$IS_ARRAY" = true ] && DEP_KIND=aftercorr

# Task ids of the array (for per-task afterany): "0-8%3" -> 0 1 ... 8
expand_array() {
    local spec="${1%%%*}" part out=()
    IFS=',' read -ra parts <<< "$spec"
    for part in "${parts[@]}"; do
        if [[ "$part" == *-* ]]; then out+=($(seq "${part%-*}" "${part#*-}"))
        else out+=("$part"); fi
    done
    echo "${out[@]}"
}
ARRAY_SPEC="${ARRAY:-$(grep -m1 -oP '^#SBATCH --array=\K\S+' "$WRAPPER" || true)}"

submit() {  # submit [label] sbatch-args...  -> sets $jid
    local label="$1"; shift
    local cmd=(sbatch --parsable "$@" "$WRAPPER")
    if [ -n "${SUBMIT_DRY_RUN:-}" ]; then echo "${cmd[*]}"; jid="DRYRUN_${label}"
    else jid=$("${cmd[@]}"); jid="${jid%%;*}"; echo "${label}: job ${jid}"; fi
}

prev="${AFTER_JOB:-}"   # AFTER_JOB=<jobid>: chain the first phase onto an existing job
for phase in $PHASES; do
    case "$phase" in
        train|analysis) REQ=("${GPU_REQ[@]}") ;;
        eval)           REQ=("${EVAL_REQ[@]}") ;;
        *) echo "unknown phase: $phase"; exit 2 ;;
    esac
    COMMON=("${REQ[@]}" --job-name="${NAME}_${phase}" --export="ALL,PIPELINE_PHASE=${phase}")
    if [ "$phase" = analysis ] && [ "$IS_ARRAY" = true ] && [ -n "$prev" ]; then
        # one job per task, each waiting (afterany) on the same task of $prev
        ids=()
        for t in $(expand_array "$ARRAY_SPEC"); do
            submit "analysis[$t]" --array="$t" "${COMMON[@]}" --dependency="afterany:${prev}_${t}"
            ids+=("$jid")
        done
        prev="${ids[*]}"
        continue
    fi
    DEP=(); [ -n "$prev" ] && DEP=(--dependency="${DEP_KIND}:${prev}")
    submit "$phase" "${ARRAY_OPT[@]}" "${COMMON[@]}" "${DEP[@]}"
    [ -n "$prev" ] && echo "   (after ${DEP_KIND}:${prev})"
    prev="$jid"
done
