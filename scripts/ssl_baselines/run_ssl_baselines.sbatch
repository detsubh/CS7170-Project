#!/bin/bash
# =============================================================================
# V-JEPA 1 and VideoMAEv2 on IntPhys2: cache features, then train + eval probes
# (scripts/ssl_baselines/README.md)
#
# Submit with scripts/ssl_baselines/submit_ssl.sh from the project root; it picks the time limit,
# stages, model and GPU nodes for you:
#     scripts/ssl_baselines/submit_ssl.sh test      # one video per model, 15 min (do this first)
#     scripts/ssl_baselines/submit_ssl.sh debug     # Debug split end to end, 30 min
#     scripts/ssl_baselines/submit_ssl.sh full      # Main split: cache + probes, 2 h
#     scripts/ssl_baselines/submit_ssl.sh probe     # probes only, on existing caches, 30 min
#
# Submitted directly with plain `sbatch scripts/ssl_baselines/run_ssl_baselines.sbatch`, it runs the
# 15-minute test (STAGES=smoke), so a forgotten argument never starts a full run.
# For a direct full run: STAGES="cache probe" sbatch --time=02:00:00 --exclude=... scripts/ssl_baselines/run_ssl_baselines.sbatch
# The cu128 torch wheel has no V100 (CC 7.0) support and T4s lack bf16, so V100/T4
# nodes are excluded (submit_ssl.sh does this) and the job refuses to run on them.
#
# Array task 0 = vjepa1, task 1 = videomae, running in parallel.
#
# Stages (STAGES, default "smoke"):
#   smoke  get_activations.py on one IntPhys2 video (SMOKE_VIDEO, default: the first
#          video in metadata.csv). Checks checkpoint loading, GPU/dtype and decoding.
#   cache  cache_features.py over the whole split. Resumes where an earlier job stopped,
#          so a timed-out job can just be resubmitted.
#   probe  probe.py train, then eval, once per pooling variant in POOLINGS.
#
# The repo's scripts are not edited. Paths and the probe mode/pooling are passed by a
# small Python driver that overrides the config dicts in main(), and model_args.yaml
# is copied to a per-job file with the checkpoint paths filled in.
#
# Outputs: ${OUT_BASE}/cache_<model>/<split>/       (data.py format)
#          ${OUT_BASE}/probes_<model>/              (probe_eval*.csv, probe_scores*.csv, ...)
#          ${OUT_BASE}/smoke_<model>/layer_XX.pt
# Logs:    slurm/logs/
#
# Before the first submit, edit the "EDIT THESE" block below.
# =============================================================================
#SBATCH --job-name=ssl-intphys
#SBATCH --array=0-1
#SBATCH --partition=gpu,gpu-short      # runs in whichever starts first; limits: 1 GPU per job, 4 per user (array uses 2)
#SBATCH --gres=gpu:1                  # any type; submit_ssl.sh excludes V100/T4 nodes to get an A100 or H200
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00                # test default; submit_ssl.sh sets 15 min (cache/probe), 30 min (debug) or 2 h (full)
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.out
##SBATCH --account=my_account         # EDIT: if your cluster requires an account

set -euo pipefail

# ----------------------------- EDIT THESE ------------------------------------
# Python with torch, torchvision, diffusers, imageio, imageio-ffmpeg, numpy,
# pandas, pyyaml, tqdm installed (scripts/ssl_baselines/README.md, step 1).
module load miniconda3/25.9.1          # the Python the venv was built from (pyvenv.cfg "home")
source ${HOME}/venvs/cs7170/bin/activate
# conda activate cs7170

DATA_ROOT="${DATA_ROOT:-/scratch/${USER}/7170/IntPhys2}"   # your IntPhys2 download, holding Main/ and Debug/
OUT_BASE="${OUT_BASE:-/scratch/${USER}/7170}"              # caches and probe results go here
CKPT_DIR="${CKPT_DIR:-/scratch/${USER}/7170}"              # holds the checkpoints below
JEPA_REPO="${JEPA_REPO:-${CKPT_DIR}/jepa}"                # clone of facebookresearch/jepa
VJEPA_CKPT="${VJEPA_CKPT:-${CKPT_DIR}/vitl16.pth.tar}"
VIDEOMAE_CKPT="${VIDEOMAE_CKPT:-${CKPT_DIR}/vit_b_k710_dl_from_giant.pth}"

SPLIT="${SPLIT:-Main}"                   # Main or Debug (Debug is a quick end-to-end test); PhysionPP with DATA_ROOT=.../PhysionPP_ip2 (README step 5)
STAGES="${STAGES:-smoke}"                # any of: smoke cache probe (submit_ssl.sh sets this)
POOLINGS="${POOLINGS:-mean chunks}"      # probe feature_pooling variants to run
PAIR_BY="${PAIR_BY:-SceneIndex}"         # SceneIndex or scene (if eval skips most pairs)
SMOKE_VIDEO="${SMOKE_VIDEO:-}"           # smoke stage input; empty = first video of the split
OVERWRITE="${OVERWRITE:-0}"              # 1 = re-encode every video (cache stage)
# -----------------------------------------------------------------------------

MODELS=(vjepa1 videomae)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
case "${MODEL}" in
    vjepa1)   CACHE_ROOT="${OUT_BASE}/cache_vjepa1" ;;
    videomae) CACHE_ROOT="${OUT_BASE}/cache_videomaev2" ;;
esac
PROBE_DIR="${OUT_BASE}/probes_${MODEL}"
# Physion++ results go in their own folder so they never overwrite the IntPhys2 ones
[[ "${SPLIT}" == "PhysionPP" ]] && PROBE_DIR="${OUT_BASE}/probes_${MODEL}_physionpp"

for s in ${STAGES}; do
    [[ "${s}" =~ ^(smoke|cache|probe)$ ]] || { echo "ERROR: STAGES must be smoke/cache/probe, got '${STAGES}'." >&2; exit 1; }
done
for p in ${POOLINGS}; do
    [[ "${p}" =~ ^(mean|chunks)$ ]] || { echo "ERROR: POOLINGS must be mean/chunks, got '${POOLINGS}'." >&2; exit 1; }
done

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
if [[ ! -f "${PROJECT_ROOT}/data.py" || ! -d "${PROJECT_ROOT}/models/${MODEL}" ]]; then
    echo "ERROR: submit from the project root (sbatch scripts/ssl_baselines/run_ssl_baselines.sbatch)." >&2
    exit 1
fi
MODEL_DIR="${PROJECT_ROOT}/models/${MODEL}"
cd "${MODEL_DIR}"

# Inputs must exist before we spend GPU time
[[ -f "${DATA_ROOT}/${SPLIT}/metadata.csv" ]] || { echo "ERROR: ${DATA_ROOT}/${SPLIT}/metadata.csv not found (DATA_ROOT)." >&2; exit 1; }
if [[ "${MODEL}" == "vjepa1" ]]; then
    [[ -d "${JEPA_REPO}/src/models" ]] || { echo "ERROR: jepa repo not found at ${JEPA_REPO} (JEPA_REPO)." >&2; exit 1; }
    [[ -f "${VJEPA_CKPT}" ]] || { echo "ERROR: ${VJEPA_CKPT} not found (VJEPA_CKPT)." >&2; exit 1; }
else
    [[ -f "${VIDEOMAE_CKPT}" ]] || { echo "ERROR: ${VIDEOMAE_CKPT} not found (VIDEOMAE_CKPT)." >&2; exit 1; }
fi
if [[ " ${STAGES} " == *" probe "* && " ${STAGES} " != *" cache "* && ! -f "${CACHE_ROOT}/${SPLIT}/metadata.csv" ]]; then
    echo "ERROR: no complete cache at ${CACHE_ROOT}/${SPLIT} (run STAGES=cache first)." >&2
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1
mkdir -p "${OUT_BASE}" "${PROBE_DIR}"

# Per-job copy of model_args.yaml with this cluster's checkpoint paths
JOB_TMP="${TMPDIR:-/tmp}/ssl_${SLURM_JOB_ID}"
mkdir -p "${JOB_TMP}"
trap 'rm -rf "${JOB_TMP}"' EXIT
MODEL_CONFIG="${JOB_TMP}/model_args.yaml"
python - "${MODEL_DIR}/model_args.yaml" "${MODEL_CONFIG}" "${MODEL}" \
         "${JEPA_REPO}" "${VJEPA_CKPT}" "${VIDEOMAE_CKPT}" "${OUT_BASE}/smoke_${MODEL}" <<'EOF'
import sys, yaml
src, dst, model, jepa_repo, vjepa_ckpt, videomae_ckpt, smoke_dir = sys.argv[1:]
cfg = yaml.safe_load(open(src))
if model == "vjepa1":
    cfg["model"]["jepa_repo"] = jepa_repo
    cfg["model"]["checkpoint_path"] = vjepa_ckpt
else:
    cfg["model"]["checkpoint_path"] = videomae_ckpt
cfg["activations"]["features_dir"] = smoke_dir
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
EOF

echo "=============================================================="
echo "Model     : ${MODEL}"
echo "Split     : ${SPLIT}   (data: ${DATA_ROOT})"
echo "Stages    : ${STAGES}"
echo "Poolings  : ${POOLINGS}   pair_by ${PAIR_BY}"
echo "Cache     : ${CACHE_ROOT}/${SPLIT}"
echo "Probes    : ${PROBE_DIR}"
echo "Job       : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs"
echo "GPU       : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)"
echo "Python    : $(command -v python) ($(python --version 2>&1))"
echo "Git       : $(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)$([[ -n "$(git -C "${PROJECT_ROOT}" status --porcelain --untracked-files=no 2>/dev/null)" ]] && echo ' (uncommitted changes)')"
echo "Started   : $(date)"
echo "=============================================================="
python -c "import torch; print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), cuda available: {torch.cuda.is_available()}, bf16: {torch.cuda.is_available() and torch.cuda.is_bf16_supported()}')"
# Stop here rather than silently encoding on CPU (e.g. a node whose driver is older than the wheel's CUDA)
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no usable GPU; check the torch wheel against nvidia-smi (scripts/ssl_baselines/README.md, step 1).')"
# A100 (CC 8.0) or newer: older GPUs (V100, T4) are unsupported by the cu128 wheel or lack bf16
python -c "import sys, torch; cc = torch.cuda.get_device_capability(); name = torch.cuda.get_device_name(); sys.exit(0 if cc >= (8, 0) else f'ERROR: {name} (CC {cc[0]}.{cc[1]}) is too old; resubmit with --exclude of V100/T4 nodes (see header).')"

# ---- smoke: one video --------------------------------------------------------
if [[ " ${STAGES} " == *" smoke "* ]]; then
    if [[ -z "${SMOKE_VIDEO}" ]]; then
        SMOKE_VIDEO="$(python - "${DATA_ROOT}" "${SPLIT}" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
root, split = Path(sys.argv[1]), sys.argv[2]
df = pd.read_csv(root / split / "metadata.csv", dtype=str)
for name in df["file_name"]:
    for p in (root / split / name, root / name):
        if p.is_file():
            print(p); sys.exit()
sys.exit("no video from metadata.csv found under " + str(root / split))
EOF
)"
    fi
    echo; echo ">>> smoke test on ${SMOKE_VIDEO}  ($(date))"
    python get_activations.py --config "${MODEL_CONFIG}" --video_path "${SMOKE_VIDEO}"
    echo "<<< smoke test done; activations in ${OUT_BASE}/smoke_${MODEL}"
fi

# ---- cache: encode the whole split -------------------------------------------
if [[ " ${STAGES} " == *" cache "* ]]; then
    echo; echo ">>> cache_features.py  ($(date))"
    SECONDS=0
    python - "${DATA_ROOT}" "${CACHE_ROOT}" "${SPLIT}" "${MODEL_CONFIG}" "${OVERWRITE}" <<'EOF'
import sys
import cache_features
data_root, cache_root, split, model_config, overwrite = sys.argv[1:]
_cache_split = cache_features.cache_split
cache_features.cache_split = lambda cfg: _cache_split({
    **cfg, "data_root": data_root, "cache_root": cache_root, "split": split,
    "model_config": model_config, "overwrite": overwrite == "1",
})
cache_features.main()
EOF
    echo "<<< cache_features.py finished in $((SECONDS / 60)) min"
    python "${PROJECT_ROOT}/data.py" --cache_root "${CACHE_ROOT}" --split "${SPLIT}" \
        --feature activations --timesteps 0 2>&1 | tail -n 5 \
        || echo "WARNING: data.py check of the cache failed; see above." >&2
fi

# ---- probe: train, then eval, per pooling variant ----------------------------
if [[ " ${STAGES} " == *" probe "* ]]; then
    for pooling in ${POOLINGS}; do
        for mode in train eval; do
            echo; echo ">>> probe.py mode=${mode} feature_pooling=${pooling}  ($(date))"
            SECONDS=0
            python - "${CACHE_ROOT}" "${SPLIT}" "${PROBE_DIR}" "${mode}" "${pooling}" "${PAIR_BY}" <<'EOF'
import sys
import probe
cache_root, split, out_dir, mode, pooling, pair_by = sys.argv[1:]
gp = probe.gaussian_probe
overrides = {"cached_data_root": cache_root, "split": split, "output_dir": out_dir,
             "mode": mode, "feature_pooling": pooling, "pair_by": pair_by}
run = gp.train if mode == "train" else gp.evaluate
# probe.main() builds its config with mode="train" and calls gaussian_probe.train,
# so route that call to the requested mode with the overrides applied.
if split == "PhysionPP":
    # Official protocol: fit on the readout set, test on the official test list
    # (scripts/ssl_baselines/prep_physionpp.py names them readout_* and test_*), not a random scene split.
    def fixed_split(df, **_):
        is_test = df["name"].str.startswith("test_")
        print(f"PhysionPP fixed split: {int((~is_test).sum())} readout (train), {int(is_test.sum())} test")
        return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    gp.split_by_scene = fixed_split
gp.train = lambda cfg: run({**cfg, **overrides})
probe.main()
EOF
            echo "<<< probe.py ${mode} ${pooling} finished in $((SECONDS / 60)) min"
        done
    done
    echo; echo "Probe outputs in ${PROBE_DIR}:"; ls -1 "${PROBE_DIR}"/*.csv 2>/dev/null || true
fi

echo "Done: $(date)"
