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
#   DISK_CHECK=on|warn|off  pre-submit disk estimate vs free quota (default on =
#                     abort if the worst-case peak won't fit; see estimate_resources.sh)
#
# GPU packing (train phase only; OFF by default):
#   PACK=N            train N array tasks concurrently on ONE GPU under NVIDIA MPS
#                     (pipeline/train_packed.sh). Tasks are grouped in array order,
#                     one packed job per group; each task's eval then waits on its
#                     own group job (afterany; eval checks the step-1 stamp itself).
#                     Measured on H100: N=2 -> 1.35x, N=3 -> 1.53x total throughput,
#                     but each net trains ~1.5x / ~2x SLOWER (~18 h / ~24 h). Only
#                     worth it when nets outnumber free GPUs. N=3 is the max (GPU mem).
#   PACK_CPUS_PER_RUN (4)  PACK_MEM_PER_RUN in GB (64; training peaks ~36 GB RSS)
#   PACK_TIME         default (12*N+6)h, e.g. 42:00:00 for N=3
#   e.g. PACK=3 bash pipeline/submit_split.sh run_0All_bigsweep.sh 0-23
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

PACK="${PACK:-1}"
PACK_CPUS_PER_RUN="${PACK_CPUS_PER_RUN:-4}"
PACK_MEM_PER_RUN="${PACK_MEM_PER_RUN:-64}"
[[ "$PACK" =~ ^[1-9][0-9]*$ ]] || { echo "PACK must be a positive integer"; exit 2; }
[ "$PACK" -gt 3 ] && echo "WARNING: PACK=$PACK > 3 — at 25m size 3 runs already use ~75/80 GB of an H100"
if [ "$PACK" -gt 1 ] && [ "$IS_ARRAY" != true ]; then
    echo "PACK>1 needs an array wrapper (it packs array tasks)"; exit 2; fi

# Task ids of the array: "0-8%3" -> 0 1 ... 8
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
TASKS=(); [ "$IS_ARRAY" = true ] && TASKS=($(expand_array "$ARRAY_SPEC"))

# Pre-submit disk/GPU-hour estimate vs free quota (pipeline/estimate_resources.sh).
# Aborts if the worst-case peak does not fit; DISK_CHECK=warn submits anyway,
# DISK_CHECK=off skips. In SUBMIT_DRY_RUN it only reports.
NNETS=1; [ "$IS_ARRAY" = true ] && NNETS=${#TASKS[@]}
if ! bash "$(dirname "$0")/estimate_resources.sh" "$WRAPPER" "$NNETS" "$PHASES"; then
    if [ -n "${SUBMIT_DRY_RUN:-}" ]; then echo "(dry run: would abort here)"
    else echo "submit_split: aborted by disk check (DISK_CHECK=warn to override)"; exit 3; fi
fi

submit() {  # submit <label> <script+args as one string> sbatch-opts...  -> sets $jid
    local label="$1" script="$2"; shift 2
    local cmd=(sbatch --parsable "$@" $script)
    if [ -n "${SUBMIT_DRY_RUN:-}" ]; then echo "${cmd[*]}"; jid="DRYRUN_${label}"
    else jid=$("${cmd[@]}"); jid="${jid%%;*}"; echo "${label}: job ${jid}"; fi
}

# Dependency state between phases (array wrappers):
#   ARR_PREV        previous phase was ONE array job -> aftercorr / <id>_<task>
#   TASK_PREV[t]    previous phase was one job per task (or per packed group)
ARR_PREV=""; declare -A TASK_PREV=()
PREV="${AFTER_JOB:-}"            # non-array chain
[ "$IS_ARRAY" = true ] && ARR_PREV="${AFTER_JOB:-}"

task_dep() {  # dependency job id for task $1 from the previous phase ("" if none)
    if [ -n "${TASK_PREV[$1]:-}" ]; then echo "${TASK_PREV[$1]}"
    elif [ -n "$ARR_PREV" ]; then echo "${ARR_PREV}_$1"; fi
}

for phase in $PHASES; do
    case "$phase" in
        train|analysis) REQ=("${GPU_REQ[@]}") ;;
        eval)           REQ=("${EVAL_REQ[@]}") ;;
        *) echo "unknown phase: $phase"; exit 2 ;;
    esac
    COMMON=("${REQ[@]}" --job-name="${NAME}_${phase}" --export="ALL,PIPELINE_PHASE=${phase}")

    # ---------- single (non-array) wrapper: simple chain
    if [ "$IS_ARRAY" != true ]; then
        DEP=(); if [ -n "$PREV" ]; then
            kind=afterok; [ "$phase" = analysis ] && kind=afterany
            DEP=(--dependency="${kind}:${PREV}"); fi
        submit "$phase" "$WRAPPER" "${COMMON[@]}" "${DEP[@]}"
        PREV="$jid"; continue
    fi

    # ---------- packed training: one job per group of PACK tasks
    if [ "$phase" = train ] && [ "$PACK" -gt 1 ]; then
        declare -A NEW=()
        for ((g=0; g<${#TASKS[@]}; g+=PACK)); do
            grp=("${TASKS[@]:g:PACK}"); k=${#grp[@]}
            DEP=(); [ -n "$ARR_PREV" ] && DEP=(--dependency="afterany:${ARR_PREV}")
            submit "train[pack ${grp[*]}]" "pipeline/train_packed.sh $WRAPPER ${grp[*]}" \
                "${REQ[@]}" --job-name="${NAME}_train_pack" \
                --output="logs/${NAME}_train_pack_%j.out" --error="logs/${NAME}_train_pack_%j.out" \
                --cpus-per-task=$((PACK_CPUS_PER_RUN * k)) --mem=$((PACK_MEM_PER_RUN * k))G \
                --time="${PACK_TIME:-$((12 * k + 6)):00:00}" --requeue --export=ALL "${DEP[@]}"
            for t in "${grp[@]}"; do NEW[$t]="$jid"; done
        done
        ARR_PREV=""; TASK_PREV=(); for t in "${!NEW[@]}"; do TASK_PREV[$t]="${NEW[$t]}"; done
        unset NEW; continue
    fi

    # ---------- per-task jobs: analysis always (afterany on its own task), and
    #            eval when the previous phase was per-task (e.g. packed training)
    if [ "$phase" = analysis ] || { [ "$phase" = eval ] && [ ${#TASK_PREV[@]} -gt 0 ]; }; then
        if [ -n "$ARR_PREV" ] || [ ${#TASK_PREV[@]} -gt 0 ]; then
            declare -A NEW=()
            for t in "${TASKS[@]}"; do
                d=$(task_dep "$t"); DEP=(); [ -n "$d" ] && DEP=(--dependency="afterany:${d}")
                submit "${phase}[$t]" "$WRAPPER" --array="$t" "${COMMON[@]}" "${DEP[@]}"
                NEW[$t]="$jid"
            done
            ARR_PREV=""; TASK_PREV=(); for t in "${!NEW[@]}"; do TASK_PREV[$t]="${NEW[$t]}"; done
            unset NEW; continue
        fi
    fi

    # ---------- one array job (train unpacked; eval after an array train; or no deps)
    DEP=(); [ -n "$ARR_PREV" ] && DEP=(--dependency="aftercorr:${ARR_PREV}")
    submit "$phase" "$WRAPPER" "${ARRAY_OPT[@]}" "${COMMON[@]}" "${DEP[@]}"
    ARR_PREV="$jid"; TASK_PREV=()
done
