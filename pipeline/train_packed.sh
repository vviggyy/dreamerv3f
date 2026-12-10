#!/bin/bash
# =====================================================================
# pipeline/train_packed.sh — run the TRAIN phase of several array tasks of a
# run_0All_* wrapper concurrently on ONE GPU under NVIDIA MPS ("packing").
#
# Not called by hand: pipeline/submit_split.sh submits this when PACK=N>1
# (default PACK=1 = off). Each packed job gets the task ids it owns as args:
#
#   sbatch ... pipeline/train_packed.sh <WRAPPER> <task> [<task> ...]
#
# Why: one small Dreamer training leaves most of an H100's SMs idle. Plain
# co-location just time-slices (1.02x); MPS lets kernels from different
# processes run at the same time. Measured (benchmark_gpu_share.sh, H100,
# cowmobA sweep config, 2026-12-09):
#     N=1  13.1k fps/train            1.00x   (~12 h / net)
#     N=2  8.8k each, 17.6k total     1.35x   (~18 h / net)
#     N=3  6.7k each, 20.0k total     1.53x   (~24 h / net)   GPU mem ~75/80 GB
# So packing only pays when there are more nets than free GPUs; each net is
# SLOWER. N=3 is the ceiling at this model size (GPU memory).
#
# Each task runs `PIPELINE_PHASE=train SLURM_ARRAY_TASK_ID=<task> bash WRAPPER`
# exactly as an unpacked array task would (same seed/logdir/stamps/resume),
# with XLA_PYTHON_CLIENT_MEM_FRACTION=0.9/N so the N JAX processes fit, and
# its output in logs/<jobname>_<jobid>_task<task>.out. One GPU logger per job.
# Exit status: 0 only if every task's training succeeded (stamps record which
# did; eval/analysis are chained per task and check the stamps themselves).
# =====================================================================
set -uo pipefail

WRAPPER="${1:?usage: train_packed.sh <wrapper> <task> [task...]}"; shift
TASKS=("$@")
N=${#TASKS[@]}
[ "$N" -ge 1 ] || { echo "no tasks given"; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

JOB="${SLURM_JOB_ID:-local}"
NAME="${SLURM_JOB_NAME:-packed}"
FRAC=$(awk -v n="$N" 'BEGIN{printf "%.3f", 0.9/n}')
echo "[packed] $(date -Is) host=$(hostname) job=$JOB wrapper=$WRAPPER tasks=${TASKS[*]} N=$N mem_fraction=$FRAC"

# --- one GPU logger for the whole job (children are told not to start theirs)
LOG_PID=""
if [ -z "${PIPELINE_DRY_RUN:-}" ] && nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi -L
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 \
        > "gpu_usage_${JOB}.log" &
    LOG_PID=$!
fi

# --- MPS daemon (private pipe/log dirs per job; skipped for N=1 / dry run / no GPU)
MPS_ON=false
if [ "$N" -gt 1 ] && [ -n "$LOG_PID" ]; then
    if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        MPS_ROOT="${TMPDIR:-/tmp}/mps_${JOB}"
        export CUDA_MPS_PIPE_DIRECTORY="$MPS_ROOT/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_ROOT/log"
        mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
        if nvidia-cuda-mps-control -d; then MPS_ON=true; echo "[packed] MPS daemon started"
        else echo "[packed] WARNING: MPS daemon failed to start -> plain time-slicing (no speedup)"; fi
    else
        echo "[packed] WARNING: nvidia-cuda-mps-control not found -> plain time-slicing (no speedup)"
    fi
fi

cleanup() {
    local rc=$?
    [ "$MPS_ON" = true ] && echo quit | nvidia-cuda-mps-control 2>/dev/null
    [ -n "$LOG_PID" ] && kill "$LOG_PID" 2>/dev/null
    exit $rc
}
trap cleanup EXIT

# --- launch one training per task
declare -A PID
for t in "${TASKS[@]}"; do
    out="logs/${NAME}_${JOB}_task${t}.out"
    PIPELINE_PHASE=train SLURM_ARRAY_TASK_ID="$t" GPU_LOG_DISABLE=1 \
    XLA_PYTHON_CLIENT_MEM_FRACTION="$FRAC" \
        bash "$WRAPPER" > "$out" 2>&1 &
    PID[$t]=$!
    echo "[packed] task $t -> pid ${PID[$t]}  log $out"
    sleep 20   # stagger JAX init/compilation so the N processes don't spike memory together
done

# --- wait for all; report each
fail=0
for t in "${TASKS[@]}"; do
    if wait "${PID[$t]}"; then echo "[packed] $(date -Is) task $t OK"
    else rc=$?; fail=1; echo "[packed] $(date -Is) task $t FAILED (exit $rc) — see logs/${NAME}_${JOB}_task${t}.out"; fi
done
exit $fail
