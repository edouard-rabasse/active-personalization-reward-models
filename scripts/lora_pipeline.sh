#!/bin/bash
# LoRA pipeline of one language on dev, as a chain of Slurm jobs pinned to one node (its local disk
# holds the Qwen caches and the adapter: data/lora is a symlink to /Data on that node).
#
#     sbatch -w albatros scripts/lora_pipeline.sh en lora_slots lora qwen
#     sbatch -w autruche scripts/lora_pipeline.sh fr slots base qwen_slots lora_slots lora
#     ACTIVEPREF_LORA_CONFIG=configs/lora_len1024.toml PIPELINE_TAG=len1024 \
#         sbatch -w brochet scripts/lora_pipeline.sh hi qwen_slots lora_slots lora
#
# Outside Slurm (when the controller is down), set PIPELINE_LIMIT to a large number of seconds; the
# processes then live only as long as the shell that started them.
#
# Arguments: the language (en = the primary analysis, otherwise R2 through $ACTIVEPREF_LANG), then the
# shared-model variants to fit and replay on dev, in order. Each stage runs once (a .done marker in
# data/logs/<lang>/); training resumes from its checkpoint. A job about to hit the partition's 2 h
# limit (SIGUSR1, 5 min before) resubmits itself on the same node and the next job carries on.
# Nothing here touches test users.
#SBATCH --job-name=lora-pipeline
#SBATCH --partition=SallesInfo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=/dev/null
set -uo pipefail

LANG_RUN=$1
shift
VARIANTS=("$@")
REPO=/users/eleves-b/2022/edouard.rabasse/Documents/active-personalization-reward-models
# $PIPELINE_TAG separates the logs of a run with another LoRA config ($ACTIVEPREF_LORA_CONFIG).
LOGS=$REPO/data/logs/$LANG_RUN${PIPELINE_TAG:+_$PIPELINE_TAG}
SELF=$REPO/scripts/lora_pipeline.sh
START=$(date +%s)
LIMIT=${PIPELINE_LIMIT:-$((2 * 3600 - 6 * 60))} # seconds this job may use (set it when run outside Slurm)
# $PIPELINE_DEADLINE (any `date -d` time, e.g. "2026-12-02 07:45"): no stage starts, and training stops,
# so that nothing runs past it (the room machines are for classes during the day).
if [ -n "${PIPELINE_DEADLINE:-}" ]; then
    until_deadline=$(($(date -d "$PIPELINE_DEADLINE" +%s) - START - 300))
    [ $until_deadline -lt $LIMIT ] && LIMIT=$until_deadline
fi

mkdir -p "$LOGS" /Data/edouard.rabasse/activepref/lora /Data/edouard.rabasse/.cache/huggingface
cd "$REPO" || exit 1
# One environment per node, on its local disk: the repo's .venv links to an interpreter on one node's
# disk only, and uv would rebuild it (on the shared home) from any other node.
export PYTHONUNBUFFERED=1 HF_HOME=/Data/edouard.rabasse/.cache/huggingface \
    UV_CACHE_DIR=/Data/edouard.rabasse/.uv_cache UV_PYTHON_INSTALL_DIR=/Data/edouard.rabasse/uv_python \
    UV_PROJECT_ENVIRONMENT=/Data/edouard.rabasse/venvs/activepref UV_NO_SYNC=1
[ "$LANG_RUN" = en ] && unset ACTIVEPREF_LANG || export ACTIVEPREF_LANG=$LANG_RUN

say() { echo "$(date '+%F %T') [${SLURM_JOB_ID:-no-slurm} $(hostname -s)] $*" >>"$LOGS/pipeline.log"; }

resubmit() {
    sbatch --parsable -w "$(hostname -s)" --job-name="lora-$LANG_RUN" "$SELF" "$LANG_RUN" "${VARIANTS[@]}" \
        >>"$LOGS/pipeline.log"
    say "resubmitted"
}

CHILD=
on_signal() {
    say "time limit close: stopping ${CHILD:+pid $CHILD} and resubmitting"
    [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null && wait "$CHILD"
    resubmit
    exit 0
}
trap on_signal USR1

# stage NAME COMMAND...: run COMMAND once, in the background so that the signal trap fires on time.
stage() {
    local name=$1
    shift
    [ -e "$LOGS/$name.done" ] && return 0
    export LEFT=$((LIMIT - ($(date +%s) - START))) # read by the train stage
    if [ $LEFT -lt 1500 ]; then # under 25 min: start it in a fresh job
        say "only ${LEFT}s left before $name"
        resubmit
        exit 0
    fi
    say "start $name: $*"
    "$@" >>"$LOGS/$name.log" 2>&1 &
    CHILD=$!
    wait "$CHILD"
    local code=$?
    CHILD=
    if [ $code -eq 0 ]; then
        touch "$LOGS/$name.done"
        say "done $name"
    elif [ $code -eq 75 ]; then # train-lora: time budget used up, checkpoint saved
        say "$name stopped on its time budget"
        resubmit
        exit 0
    else
        say "FAILED $name (exit $code), see $LOGS/$name.log"
        exit $code
    fi
}

say "job start (variants: ${VARIANTS[*]})"
if ! uv sync --frozen >>"$LOGS/uv_sync.log" 2>&1; then
    say "FAILED uv sync, see $LOGS/uv_sync.log"
    exit 1
fi
stage encode_qwen uv run encode-lora --encoder qwen
# The budget is computed when the stage starts (LEFT): 10 min are kept for the last step and the save.
stage train bash -c 'exec uv run train-lora --time-budget $((LEFT - 600))'
stage encode_lora uv run encode-lora --encoder lora
for v in "${VARIANTS[@]}"; do
    stage "fit_$v" uv run fit-shared-model --variant "$v"
    stage "selection_dev_$v" env CUDA_VISIBLE_DEVICES= uv run run-selection --group dev --variant "$v"
done
stage compare_dev uv run compare-encoders --group dev
say "pipeline finished"
