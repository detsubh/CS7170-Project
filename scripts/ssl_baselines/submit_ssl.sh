#!/bin/bash
# =============================================================================
# Submit scripts/ssl_baselines/run_ssl_baselines.sbatch as a test or a full run.
#
# Run from the project root on a login node:
#     scripts/ssl_baselines/submit_ssl.sh test    # one video per model, 15 min
#     scripts/ssl_baselines/submit_ssl.sh debug   # Debug split end to end, 30 min
#     scripts/ssl_baselines/submit_ssl.sh full    # Main split: cache + probes, 2 h
#     scripts/ssl_baselines/submit_ssl.sh probe   # probes only, on existing caches
#     scripts/ssl_baselines/submit_ssl.sh cache   # caching only, 15-min jobs
#     scripts/ssl_baselines/submit_ssl.sh status  # progress
#
# Optional 2nd argument: model (vjepa1 | videomae; default both). Further
# arguments go to sbatch (e.g. --partition=gpu --time=04:00:00).
# CHUNKS=N (debug/full/cache): per model, N chained caching jobs (CHUNK_TIME,
# default 00:15:00), each resuming the previous, then probe jobs (PROBE_TIME,
# default 00:15:00). DRY_RUN=1 prints the sbatch commands without submitting.
# Cancel with: scancel -u $USER --name=ssl-intphys
# =============================================================================
#
# Chunked runs: the caching jobs of one model run strictly one after another
# (--dependency=afterany), because each job starts by deleting unfinished .tmp
# files in the cache folder. The probe jobs run after the last caching job and
# stop with "no complete cache" if the cache is still incomplete.
#
# Before submitting, it checks that the data, checkpoints and jepa repo exist
# (paths from the sbatch's "EDIT THESE" block), so a missing file fails here
# instead of after waiting in the queue.
# =============================================================================
set -euo pipefail

SBATCH_FILE="scripts/ssl_baselines/run_ssl_baselines.sbatch"

usage() {
    awk 'NR > 2 && /^# =====/ { exit } NR > 2' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

RUN="${1:-}"
MODEL="${2:-both}"
[[ $# -ge 1 ]] && shift
[[ $# -ge 1 ]] && shift
EXTRA_ARGS=("$@")

CHUNKS="${CHUNKS:-1}"
CHUNK_TIME="${CHUNK_TIME:-00:15:00}"
PROBE_TIME="${PROBE_TIME:-00:15:00}"
DRY_RUN="${DRY_RUN:-0}"

case "${RUN}" in
    test)  STAGES="smoke";       SPLIT="${SPLIT:-Main}";  TIME="00:15:00" ;;
    debug) STAGES="cache probe"; SPLIT="Debug";           TIME="00:30:00" ;;
    full)  STAGES="cache probe"; SPLIT="${SPLIT:-Main}";  TIME="02:00:00" ;;
    probe) STAGES="probe";       SPLIT="${SPLIT:-Main}";  TIME="00:15:00" ;;
    cache) STAGES="cache";       SPLIT="${SPLIT:-Main}";  TIME="${CHUNK_TIME}" ;;
    status) ;;
    *)     usage ;;
esac
case "${MODEL}" in
    both)     MODELS=(vjepa1 videomae) ;;
    vjepa1)   MODELS=(vjepa1) ;;
    videomae) MODELS=(videomae) ;;
    *)        echo "ERROR: model must be vjepa1, videomae or both, got '${MODEL}'." >&2; exit 1 ;;
esac
if ! [[ "${CHUNKS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: CHUNKS must be a positive number, got '${CHUNKS}'." >&2; exit 1
fi
if (( CHUNKS > 1 )) && [[ "${RUN}" != "debug" && "${RUN}" != "full" && "${RUN}" != "cache" ]]; then
    echo "ERROR: CHUNKS only applies to cache, debug and full runs." >&2; exit 1
fi

if [[ ! -f data.py || ! -f "${SBATCH_FILE}" ]]; then
    echo "ERROR: run from the project root (cd ~/CS7170-Project), with ${SBATCH_FILE} in place." >&2
    exit 1
fi
mkdir -p slurm/logs

# Same paths the job will use: the "EDIT THESE" defaults, unless overridden in the environment
export SPLIT
eval "$(grep -E '^(DATA_ROOT|OUT_BASE|CKPT_DIR|JEPA_REPO|VJEPA_CKPT|VIDEOMAE_CKPT)=' "${SBATCH_FILE}")"

if [[ "${RUN}" == "status" ]]; then
    SPLIT="${SPLIT:-Main}"
    total=$(( $(wc -l < "${DATA_ROOT}/${SPLIT}/metadata.csv") - 1 ))
    for m in "${MODELS[@]}"; do
        dir="${OUT_BASE}/cache_$([[ "${m}" == "vjepa1" ]] && echo vjepa1 || echo videomaev2)/${SPLIT}"
        done_n=$( { find "${dir}/videos" -name '*.pt' 2>/dev/null || true; } | wc -l)
        state="incomplete"; [[ -f "${dir}/metadata.csv" ]] && state="complete"
        echo "${m}: ${done_n}/${total} videos cached (${state}) in ${dir}"
    done
    echo "Queued/running:"; squeue -u "${USER}" --name=ssl-intphys -o "%.14i %.9T %.10l %.10M %R" 2>/dev/null || true
    exit 0
fi

missing=0
check() { [[ -e "$1" ]] || { echo "MISSING: $1  ($2)" >&2; missing=1; }; }
check "${DATA_ROOT}/${SPLIT}/metadata.csv" "DATA_ROOT; README step 2"
for m in "${MODELS[@]}"; do
    if [[ "${m}" == "vjepa1" ]]; then
        check "${JEPA_REPO}/src/models" "JEPA_REPO; README step 3"
        check "${VJEPA_CKPT}" "VJEPA_CKPT; README step 3"
        [[ "${RUN}" == "probe" ]] && check "${OUT_BASE}/cache_vjepa1/${SPLIT}/metadata.csv" "cache incomplete: run more cache rounds, see 'status'"
    else
        check "${VIDEOMAE_CKPT}" "VIDEOMAE_CKPT; README step 3"
        [[ "${RUN}" == "probe" ]] && check "${OUT_BASE}/cache_videomaev2/${SPLIT}/metadata.csv" "cache incomplete: run more cache rounds, see 'status'"
    fi
done
[[ "${missing}" == "0" ]] || { echo "Not submitted." >&2; exit 1; }

# The cu128 torch wheel doesn't support V100s and T4s lack bf16: keep to A100/H200
BAD_NODES=$(sinfo -p gpu,gpu-short -N -h -o "%N %G" | grep -E "v100|t4" | awk '{print $1}' | sort -u | paste -sd, -)

# submit <stages> <poolings> <time> <array> <dependency job id or "">; sets LAST_ID
FAKE_ID=1000
LAST_ID=""
submit() {
    local stages="$1" poolings="$2" time="$3" array="$4" dep="$5"
    local cmd=(sbatch --parsable --partition=gpu,gpu-short --time="${time}" --array="${array}")
    [[ -n "${BAD_NODES}" ]] && cmd+=(--exclude="${BAD_NODES}")
    [[ -n "${dep}" ]] && cmd+=(--dependency=afterany:"${dep}")
    cmd+=("${EXTRA_ARGS[@]}" "${SBATCH_FILE}")
    echo "  STAGES=\"${stages}\" POOLINGS=\"${poolings}\" SPLIT=${SPLIT} ${cmd[*]}" >&2
    if [[ "${DRY_RUN}" == "1" ]]; then
        FAKE_ID=$((FAKE_ID + 1)); LAST_ID="dry${FAKE_ID}"
    else
        LAST_ID=$(STAGES="${stages}" POOLINGS="${poolings}" "${cmd[@]}" | cut -d';' -f1)
    fi
}

array_of() { [[ "$1" == "vjepa1" ]] && echo 0 || echo 1; }

# Latest queued or running ssl-intphys job of a model (array task 0 or 1), or "".
# New submissions wait for it, so caching jobs of one model never run side by side.
latest_job_for() {
    [[ "${NO_CHAIN:-0}" == "1" ]] && return 0
    local task="$1"
    squeue -u "${USER}" -h --name=ssl-intphys -o "%F %K" 2>/dev/null | tr -d '[]' | awk -v t="${task}" '
        { split($2, r, /[-,%]/); hit = ($2 == t) || ($2 ~ /[-,]/ && t >= r[1] && t <= r[2]) }
        hit && $1 > best { best = $1 }
        END { if (best) print best }'
}

if (( CHUNKS == 1 )); then
    if (( ${#MODELS[@]} == 2 )); then ARRAY="0-1"; else ARRAY="$(array_of "${MODELS[0]}")"; fi
    echo "Run: ${RUN} | model: ${MODEL} | split: ${SPLIT} | stages: ${STAGES} | time: ${TIME}"
    dep=""
    for m in "${MODELS[@]}"; do
        j=$(latest_job_for "$(array_of "${m}")")
        [[ -n "${j}" && ( -z "${dep}" || "${j}" -gt "${dep}" ) ]] && dep="${j}"
    done
    [[ -n "${dep}" ]] && echo "Waits for your queued/running job ${dep} to end first."
    submit "${STAGES}" "mean chunks" "${TIME}" "${ARRAY}" "${dep}"
    echo "Submitted job ${LAST_ID}"
else
    echo "Run: ${RUN} (chunked) | model: ${MODEL} | split: ${SPLIT}"
    if [[ "${RUN}" == "cache" ]]; then
        echo "Per model: ${CHUNKS} caching jobs of ${CHUNK_TIME}, one after another (no probes)"
    else
        echo "Per model: ${CHUNKS} caching jobs of ${CHUNK_TIME}, one after another, then probe jobs of ${PROBE_TIME}"
    fi
    for m in "${MODELS[@]}"; do
        echo "${m}:"
        prev="$(latest_job_for "$(array_of "${m}")")"; ids=()
        [[ -n "${prev}" ]] && echo "  waits for your queued/running job ${prev} first"
        for ((i = 1; i <= CHUNKS; i++)); do
            submit "cache" "mean chunks" "${CHUNK_TIME}" "$(array_of "${m}")" "${prev}"
            prev="${LAST_ID}"; ids+=("${prev}")
        done
        if [[ "${RUN}" != "cache" ]]; then
            # mean and chunks probes write to the same folder, so they also run in turn
            submit "probe" "mean" "${PROBE_TIME}" "$(array_of "${m}")" "${prev}";   prev="${LAST_ID}"; ids+=("${prev}")
            submit "probe" "chunks" "${PROBE_TIME}" "$(array_of "${m}")" "${prev}"; prev="${LAST_ID}"; ids+=("${prev}")
        fi
        echo "  jobs: ${ids[*]}"
    done
fi

[[ "${DRY_RUN}" == "1" ]] && echo "(dry run: nothing submitted)"
echo "Check with: squeue -u \$USER    Logs: slurm/logs/ssl-intphys_<jobid>_<task>.out"
