#!/bin/bash
# =====================================================================
# pipeline/submit_split.sh — submit a run_0All_* wrapper as THREE chained jobs
# so a GPU is held only while it is needed:
#
#   1. train     steps 1-2    GPU (any of H100/H200/A100, first free)
#   2. eval      steps 3-3c   CPU only (step 3 runs --jax.platform cpu)
#   3. analysis  steps 4-12b  GPU
#
# Each phase waits for the previous one to SUCCEED (array jobs: task-by-task,
# via aftercorr, so seed 3's eval starts as soon as seed 3 finishes training —
# it doesn't wait for the whole array). A failed phase stops that task's chain;
# fix and resubmit — the stamp files resume from where it stopped.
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

prev="${AFTER_JOB:-}"   # AFTER_JOB=<jobid>: chain the first phase onto an existing job
for phase in $PHASES; do
    case "$phase" in
        train|analysis) REQ=("${GPU_REQ[@]}") ;;
        eval)           REQ=("${EVAL_REQ[@]}") ;;
        *) echo "unknown phase: $phase"; exit 2 ;;
    esac
    DEP=(); [ -n "$prev" ] && DEP=(--dependency="${DEP_KIND}:${prev}")
    cmd=(sbatch --parsable "${ARRAY_OPT[@]}" "${REQ[@]}" "${DEP[@]}"
         --job-name="${NAME}_${phase}"
         --export="ALL,PIPELINE_PHASE=${phase}" "$WRAPPER")
    if [ -n "${SUBMIT_DRY_RUN:-}" ]; then
        echo "${cmd[*]}"; prev="DRYRUN_${phase}"
    else
        prev=$("${cmd[@]}"); prev="${prev%%;*}"
        echo "${phase}: job ${prev}${DEP:+  (after ${DEP[0]#--dependency=})}"
    fi
done
