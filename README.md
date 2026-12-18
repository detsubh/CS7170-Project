# Effectiveness of Representation Alignment for Improving Physics in Video Generative Models

Code for a CS7170 course project. It asks how much intuitive physics is already
encoded in the internal representations of a text-to-video diffusion transformer, and
whether representation alignment (VideoREPA) improves it.

Linear probes are trained on frozen activations to classify videos as physically
possible or impossible, on [IntPhys2](https://github.com/facebookresearch/IntPhys2)
(`Main` split, scene-grouped cross-validation) and Physion++ (readout set for training,
official test set for testing). Four feature extractors are compared:

| Model | Folder | Features |
| --- | --- | --- |
| CogVideoX-2B, VideoREPA-2B | `models/DiTs` | Transformer blocks on VAE latents, forward-noised (Gaussian) or DDIM-inverted, at several noise levels |
| V-JEPA 1 (ViT-L/16) | `models/vjepa1` | Frozen encoder blocks on clean video |
| V-JEPA 2 | `models/vjepa2` | Frozen encoder blocks on clean video |
| VideoMAEv2 (ViT-B, VideoREPA's teacher) | `models/videomae` | Frozen encoder blocks on clean video |

Each file's docstring describes what it does; this README covers setup and the order in
which to run things. Every experiment has two stages: **cache activations**, then **run
the probes** on the cache.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install pandas tqdm scikit-learn matplotlib openpyxl   # probing, plots, tables
```

A CUDA GPU is needed in practice. All scripts are run from inside their own folder,
since they import their sibling modules (`utils.py`, `video_processing.py`, ...).

Paths in the YAML files and in the `config` dict of each `main()` are examples from the
course cluster and must be edited before running. The settings live in:

| Where | Settings for |
| --- | --- |
| `models/DiTs/args.yaml` | model paths and generation (`inference`), `cache_data`, `probe`, `seed_probe`, `recon`, `preprocess_physion` |
| `models/<encoder>/model_args.yaml` | encoder checkpoint, frames, resolution, layers |
| `config = dict(...)` in `main()` of `models/<encoder>/cache_features.py` and `probe.py` | data and cache paths, layers, probe hyperparameters |

### Models and checkpoints

- **CogVideoX-2B / VideoREPA-2B:** downloaded from Hugging Face on first use
  (`THUDM/CogVideoX-2b`, `aHapBean/VideoREPA`, subfolder `VideoREPA_2B/transformer`).
  `args.yaml` sets `local_files_only: True`; set it to `False` for the first download.
- **V-JEPA 2:** `facebook/vjepa2-vitl-fpc64-256` from Hugging Face (`transformers` >= 4.53).
  Set `model.model_path` in `models/vjepa2/model_args.yaml`.
- **V-JEPA 1:** needs the official code and weights. Set `model.jepa_repo` and
  `model.checkpoint_path` in `models/vjepa1/model_args.yaml`. Only `src/models/` of the
  repo is imported. Checkpoints are CC BY-NC 4.0. `arch` and `resolution` must match the
  checkpoint (`vit_large`/224 for `vitl16`).
  ```bash
  git clone https://github.com/facebookresearch/jepa.git
  wget https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar
  ```
- **VideoMAEv2:** the distilled ViT-B that VideoREPA aligns to. Set
  `model.checkpoint_path` in `models/videomae/model_args.yaml`. No other dependency is
  needed, since the encoder is vendored in `videomaev2_vit.py`. Note that this
  checkpoint was fine-tuned with Kinetics-710 labels, so it is not purely
  self-supervised.
  ```bash
  wget https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/distill/vit_b_k710_dl_from_giant.pth
  ```

### Data

- **IntPhys2** (CC BY-NC 4.0; accept the terms on Hugging Face and run `hf auth login`):
  ```bash
  hf download facebook/IntPhys2 --repo-type dataset --include "Main/*" --include "Debug/*" --local-dir <data_root>
  ```
  `Main` has 1012 labelled videos; `Debug` has 60 and is useful for a quick check.
- **Physion++:** download `readout_data.zip` and `test_data.zip` from
  `https://physion-v2.s3.amazonaws.com/`, unzip them, then convert them:
  - for the CogVideoX / VideoREPA experiments, set `preprocess_physion` in `args.yaml`
    and run `python preprocess_physion.py`;
  - for the encoder baselines on SLURM, use `scripts/ssl_baselines/prep_physionpp.py`
    (see below).

## Stage 1: cache activations

Caching runs the frozen model once per video and writes pooled activations, labels and
metadata in the format defined in `data.py`. Interrupted runs resume where they stopped.
Use a separate cache directory for each model.

### CogVideoX-2B and VideoREPA-2B

Edit the `cache_data` section of `models/DiTs/args.yaml`: `dataset` (`phys2` or
`physion_pp`), `model` (`CogVideoX-2b` or `Video-repa-2b`), `mode`, `data_root`,
`output_root`, noise levels and layers. Then:

```bash
cd models/DiTs
python cache_data.py
```

With several GPUs visible, the videos are split across them (one model copy per
GPU, all writing into the same output); set `num_gpus` or `CUDA_VISIBLE_DEVICES`
to limit it.

Run it once per model and mode:

- `fw_noised`: Gaussian forward noising at `noise_timesteps`. With a list of
  `gaussian_seed` values it writes one cache per seed (needed for `seed_probe.py`).
- `inv_noised`: DDIM inversion (IFE) at `noise_level_steps`.

### Encoders (V-JEPA 1, V-JEPA 2, VideoMAEv2)

Edit `data_root`, `cache_root` and `layers` in the `config` of `main()`, then:

```bash
cd models/vjepa1        # or vjepa2, videomae
python cache_features.py
```

The encoders have no noise or timestep, so activations are stored under a placeholder
timestep 0 and seed 0, and there is one probe per layer. Pooling is `time` (spatial
mean per temporal token), which serves both the `mean` and `chunks` feature variants of
the probes.

To inspect one video instead of a dataset (writes `features/layer_XX.pt`):

```bash
python get_activations.py --video_path ./clip.mp4      # in any model folder
```

## Stage 2: run the probes

### CogVideoX-2B and VideoREPA-2B

Edit the `probe` section of `args.yaml` (cache roots, `dataset`, `model`, `mode`, output
folder, training settings), then:

```bash
cd models/DiTs
python probe.py          # one probe per (noise level, layer, pooling); cross-validated on IntPhys2
python seed_probe.py     # same-seed vs cross-seed probes; needs the multi-seed fw_noised caches
```

`probe.py` writes metrics CSVs and paired-surprise CSVs to `result_output_root`.
`seed_probe.py` also writes its figures there.

### Encoders

Edit `cached_data_root` and `output_dir` in the `config` of `probe.py`. Run it with
`mode="train"`, then again with `mode="eval"`, and repeat both with
`feature_pooling="chunks"` for the second pooling variant:

```bash
cd models/vjepa1        # or vjepa2, videomae
python probe.py
```

These call `models/DiTs/gaussian_probe.py`. Keep `train_subset_fraction` and
`split_seed` identical across models so that all of them are tested on the same scenes.
Evaluation writes `probe_eval*.csv`, `probe_scores*.csv` and `probe_surprise*.csv`
(chunked runs add a `_chunks3` suffix). Surprise is
`logit(impossible) - logit(possible)`, and a pair is correct when the impossible
video scores higher. To regroup the pairs without re-evaluating:

```bash
python ../DiTs/surprise.py probes/probe_scores.csv --pair_by scene
```

### SLURM pipeline for the encoder baselines

`scripts/ssl_baselines/` runs the V-JEPA 1 and VideoMAEv2 caching and probing on
IntPhys2 and Physion++ as SLURM jobs, then collects the results into Excel workbooks and
a figure. Its steps, from the repository root:

```bash
# 1. place IntPhys2, the jepa repo and both checkpoints under /scratch/$USER/7170
#    (or set DATA_ROOT, OUT_BASE, CKPT_DIR)
scripts/ssl_baselines/submit_ssl.sh test      # one video per model, check first
scripts/ssl_baselines/submit_ssl.sh full      # cache all layers, then probe
scripts/ssl_baselines/submit_ssl.sh status

# Physion++: convert, then rerun with the converted data
python -I scripts/ssl_baselines/prep_physionpp.py
DATA_ROOT=/scratch/$USER/7170/PhysionPP_ip2 SPLIT=PhysionPP scripts/ssl_baselines/submit_ssl.sh full

# results
python scripts/ssl_baselines/make_results_sheet.py [--dataset physionpp]
python scripts/ssl_baselines/make_encoder_figure.py <intphys2.xlsx> <physionpp.xlsx> <out.png>
```

Options (single model, chunked jobs with `CHUNKS=N`, `DRY_RUN=1`) are described in the
header of `submit_ssl.sh`. The probes use a 70/30 scene split (seed 42) on IntPhys2 and
the fixed readout/test split on Physion++.

## Stage 3: analysis and figures

Edit the paths in the `args` dict of each script's `main()`, then run:

```bash
python plots.py     # figures and LaTeX tables from the probe CSVs
python tsne.py      # t-SNE of possible vs impossible videos for one layer and noise level
```

## Extra: generation and noising experiments (`models/DiTs`)

```bash
python inference.py          # text-to-video from the prompt in args.yaml
python get_activations.py --video_path ./clip.mp4
python recon.py              # DDIM inversion trajectory accuracy and reconstruction (recon section)
```

## Check a cache

```bash
python data.py --cache_root <cache dir> --feature activations --timesteps 0 --layers 8 14
```
