# SSL encoder baselines (V-JEPA 1, VideoMAEv2) on SLURM

These scripts produced the encoder-baseline numbers in the report: frozen
V-JEPA 1 (ViT-L/16) and VideoMAEv2 (ViT-B, distilled from giant) features,
cached per layer, then linear-probed on IntPhys2 and Physion++. The model code
is in `models/vjepa1/` and `models/videomae/`. The probe is
`models/DiTs/gaussian_probe.py`, the same one the DiT experiments use.

| File | What it does |
|---|---|
| `run_ssl_baselines.sbatch` | One SLURM array job: task 0 = V-JEPA 1, task 1 = VideoMAEv2. Stages: `smoke`, `cache`, `probe` |
| `submit_ssl.sh` | Submits the sbatch as a test, debug or full run, optionally split into chained short jobs (`CHUNKS=N`) |
| `prep_physionpp.py` | Converts Physion++ into the IntPhys2 layout (`metadata.csv` + trimmed clips) |
| `make_results_sheet.py` | Collects probe results into one Excel workbook (`--dataset intphys2` or `physionpp`) |
| `make_encoder_figure.py` | AUROC vs relative depth for both datasets, from the two workbooks |

Run everything from the repository root. Paths below use `/scratch/$USER/7170`
as the work folder; to use another one, change the defaults in the sbatch's
"EDIT THESE" block, or set `DATA_ROOT`, `OUT_BASE` and `CKPT_DIR`.

## 1. Environment

Build the environment on a compute node: login nodes may kill a large `pip install torch`.

```bash
srun --partition=short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash
module load miniconda3/25.9.1          # or any Python >= 3.10
python -m venv ~/venvs/cs7170 && source ~/venvs/cs7170/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install diffusers imageio imageio-ffmpeg numpy pandas pyyaml tqdm huggingface_hub openpyxl matplotlib
python -c "import torch, diffusers, pandas, yaml; print('ok', torch.__version__)"
```

Pick the CUDA wheel (`cu128` here) to match the driver version that
`nvidia-smi` reports on the GPU nodes. If the job stops with "no usable GPU",
the wheel and the driver don't match. `diffusers` is only used to load videos.
If you use a different venv path or a conda env, change the `source` line in
the sbatch.

## 2. IntPhys2

You need a Hugging Face account (`hf auth login` once, on a login node). Accept
the dataset terms at https://huggingface.co/datasets/facebook/IntPhys2 if
asked. The dataset is CC BY-NC 4.0, for evaluation only.

```bash
mkdir -p /scratch/$USER/7170
hf download facebook/IntPhys2 --repo-type dataset \
    --include "Main/*" --include "Debug/*" \
    --local-dir /scratch/$USER/7170/IntPhys2
ls /scratch/$USER/7170/IntPhys2/Main/Videos | wc -l    # 1012
ls /scratch/$USER/7170/IntPhys2/Debug/Videos | wc -l   # 60
```

Repeat `--include` for each pattern (`hf` takes one pattern per flag). HeldOut
has no labels, so it isn't needed.

## 3. Checkpoints and the jepa repo

```bash
cd /scratch/$USER/7170
git clone https://github.com/facebookresearch/jepa.git          # V-JEPA 1 model code
wget https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar   # V-JEPA 1 ViT-L/16
hf download OpenGVLab/VideoMAE2 distill/vit_b_k710_dl_from_giant.pth --local-dir .
mv distill/vit_b_k710_dl_from_giant.pth . && rmdir distill
```

The sbatch expects `jepa/`, `vitl16.pth.tar` and `vit_b_k710_dl_from_giant.pth`
in `CKPT_DIR` (default `/scratch/$USER/7170`). `submit_ssl.sh` checks for all
of them before submitting.

## 4. Run on IntPhys2

```bash
scripts/ssl_baselines/submit_ssl.sh test      # one video per model, 15 min: do this first
scripts/ssl_baselines/submit_ssl.sh debug     # Debug split end to end (60 videos)
scripts/ssl_baselines/submit_ssl.sh full      # Main split: cache all layers, then probe
scripts/ssl_baselines/submit_ssl.sh status    # cached / total per model
```

- **Choosing models.** Add `vjepa1` or `videomae` to run one model (the default is both).
  Any further arguments go straight to sbatch, e.g. `--time=04:00:00`.
- **Shorter jobs.** `CHUNKS=N` splits caching into N chained 15-minute jobs per model,
  which start sooner in a busy queue. Caching resumes where the previous job
  stopped. If the cache is still incomplete, run
  `CHUNKS=2 scripts/ssl_baselines/submit_ssl.sh cache`, then
  `scripts/ssl_baselines/submit_ssl.sh probe`.
- **Checking first.** `DRY_RUN=1` prints the sbatch commands without submitting.
- **Cancelling.** `scancel -u $USER --name=ssl-intphys` cancels every job of a run.
- **Logs.** Logs go to `slurm/logs/`. Caches go to `$OUT_BASE/cache_vjepa1/<split>/` and `cache_videomaev2/<split>/`
  and probe results to `$OUT_BASE/probes_<model>/`.

Each probe trains a linear readout per layer with two feature poolings: `mean`
over time, and `chunks` (3 temporal chunks). The split is 70/30 by scene with
seed 42, using Adam at lr 1e-3, batch 32, for 200 epochs.

## 5. Physion++

Download and unzip the readout and test sets (about 7 GB):

```bash
mkdir -p /scratch/$USER/7170/PhysionPP && cd /scratch/$USER/7170/PhysionPP
wget -c https://physion-v2.s3.amazonaws.com/readout_data.zip
wget -c https://physion-v2.s3.amazonaws.com/test_data.zip
unzip -q -n readout_data.zip      # -> readout_data_v1/  (800 *_img.mp4)
unzip -q -n test_data.zip         # -> testdata_v1/      (4 physionpp-*_merge_*.csv)
```

Then convert them, from the repository root:

```bash
srun --partition=short --cpus-per-task=8 --mem=8G --time=00:30:00 \
     python -I scripts/ssl_baselines/prep_physionpp.py
```

This writes `/scratch/$USER/7170/PhysionPP_ip2/PhysionPP/` (`metadata.csv` and
`Videos/`). Readout videos are the training set and the official test CSVs are
the test set. Each clip is cut at the scenario's `start_frame_for_prediction`,
and the label is 1 if contact occurs. Check the summary it prints:

- 800 readout clips + 768 test clips;
- 384 test pairs with opposite labels;
- a contact rate of about 0.5.

If it times out, rerun it: finished clips are skipped. The `.pkl` files are read
with a restricted unpickler, which only rebuilds numpy arrays and basic types.
Use `--limit 4 --out <tmp dir>` for a quick check.

Run the models with the same submit script, pointed at the converted data:

```bash
export DATA_ROOT=/scratch/$USER/7170/PhysionPP_ip2 SPLIT=PhysionPP
scripts/ssl_baselines/submit_ssl.sh test
CHUNKS=3 scripts/ssl_baselines/submit_ssl.sh full videomae
CHUNKS=3 scripts/ssl_baselines/submit_ssl.sh full vjepa1
scripts/ssl_baselines/submit_ssl.sh status
unset DATA_ROOT SPLIT      # afterwards, or IntPhys2 runs from this shell use Physion++
```

On Physion++ the probe uses the fixed readout/test split instead of the random
scene split. The probe log reports it as `PhysionPP fixed split: 800 readout (train), 768 test`.
Results go to `$OUT_BASE/probes_<model>_physionpp/`.

## 6. Results sheet, figure and backup

```bash
python scripts/ssl_baselines/make_results_sheet.py                        # -> ~/ssl_probe_results_<date>.xlsx
python scripts/ssl_baselines/make_results_sheet.py --dataset physionpp    # -> ~/ssl_probe_results_physionpp_<date>.xlsx
python scripts/ssl_baselines/make_encoder_figure.py \
    ~/ssl_probe_results_<date>.xlsx ~/ssl_probe_results_physionpp_<date>.xlsx \
    figures/fig15_encoder_auroc_by_depth.png
```

`--root` reads results from another folder, for example a copy on your laptop,
and `--out` sets the file name. Each workbook has these sheets:

- README;
- Summary: best layer per model and pooling, with formulas over the other sheets;
- Probe metrics: per layer;
- Paired surprise;
- Setup;
- Per-video scores.

Back up the results before scratch is purged:

```bash
cd /scratch/$USER/7170
tar czf ~/ssl_results_$(date +%F).tar.gz probes_* PhysionPP_ip2/PhysionPP/metadata.csv   # add cache_* if your quota allows
```
