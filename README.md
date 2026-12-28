# Does Representation Alignment Make Video Diffusion Models Understand Intuitive Physics Better?

Code for a CS7170 course project. It asks how much intuitive physics is already
encoded in the internal representations of a text-to-video diffusion transformer, and
whether representation alignment (VideoREPA) improves it.

Linear probes are trained on frozen activations to classify videos as physically
possible or impossible, on [IntPhys2](https://github.com/facebookresearch/IntPhys2)
(`Main` split, scene-grouped cross-validation) and [Physion++](https://dingmyu.github.io/physion_v2/) (readout set for training,
official test set for testing). The feature extractors compared:

| `selected_model` | Model | Code | Features |
| --- | --- | --- | --- |
| `CogVideoX-2b`, `Video-repa-2b` (`DiT`: both) | CogVideoX-2B, VideoREPA-2B | `models/DiTs` | Transformer blocks on VAE latents, forward-noised (Gaussian) or DDIM-inverted, at several noise levels |
| `vjepa1` | V-JEPA 1 (ViT-L/16) | `models/vjepa1` | Frozen encoder blocks on clean video |
| `videomae` | VideoMAEv2 (ViT-B, VideoREPA's teacher) | `models/videomae` | Frozen encoder blocks on clean video |

Each file's docstring describes what it does; this README covers setup and the order in
which to run things. Every experiment has two stages: **cache activations**
(`S2_cache_data.py`), then **run the probes** on the cache (`S3_probe.py`). Both scripts serve
every model: the one they run is chosen in `args.yaml`.

## Layout

```
args.yaml                  all settings (see below)
config.py                  reads args.yaml and merges a model's settings over the common ones
data.py                    cache format: keys, metadata, scene-grouped splits
preprocess_physion.py      convert the raw Physion++ download
S1_inversion_traj_DiT.py   DDIM inversion accuracy and reconstruction (DiT)
S2_cache_data.py           stage 1: cache pooled activations, for the selected model(s)
S3_probe.py                stage 2: train and evaluate the linear probes
S4_seed_probe_DiT.py       same-seed vs cross-seed probing (DiT)
models/DiTs/               CogVideoX pipeline, noising/inversion, activations, inference
models/videomae/           VideoMAEv2 encoder (vendored in videomaev2_vit.py), preprocessing, activation hooks
models/vjepa1/             V-JEPA encoder (vendored in core/), preprocessing, activation hooks
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install pandas tqdm scikit-learn matplotlib openpyxl   # probing, figures, tables
```

A CUDA GPU is needed in practice. Run every script **from the repository root**: the
code imports `config`, `data` and the `models.*` packages from there. The scripts inside
`models/` are run as modules, e.g. `python -m models.DiTs.inference`.

### Settings: `args.yaml`

All settings live in the single `args.yaml` at the root. The paths in it are relative
placeholders (`./data`, `./cached_data`, `./checkpoints`, `./probe_results`): put your files
there or edit the paths. It has three parts:

| Part | Holds |
| --- | --- |
| `selected_model` | the models `S2_cache_data.py` and `S3_probe.py` run: `CogVideoX-2b`, `Video-repa-2b` (or `DiT` for both), `videomae` or `vjepa1`, or a list such as `[videomae, vjepa1, CogVideoX-2b]` to run them in turn |
| common sections: `preprocess_physion`, `cache_data`, `probe` | the settings shared by every model (dataset, data and cache paths, pooling, probe training, metrics) |
| model sections: `DiT`, `videomae`, `vjepa1` | each model's own sections (`DiT`: `inference`, `get_activations`, `recon`, `seed_probe`; encoders: `model`, `get_activations`) plus, under a common section's name, only the values that differ for that model |

A model's `cache_data` and `probe` blocks are deep-merged over the common ones, with the
model's values winning. For example, `videomae.cache_data` only sets
`spatial_pooling_stride: 8`.
`DiT.seed_probe` is the exception: it stands alone and is not merged with `probe`.

### Models and checkpoints

- **CogVideoX-2B / VideoREPA-2B:** downloaded from Hugging Face on first use
  (`THUDM/CogVideoX-2b`, `aHapBean/VideoREPA`, subfolder `VideoREPA_2B/transformer`).
  `DiT.inference` sets `local_files_only: True`; set it to `False` for the first download.
  Only the DiT code needs the full `diffusers` pipeline; it is imported only when `DiT`
  is selected.
- **V-JEPA 1:** the encoder definition is vendored in `models/vjepa1/core/` (the encoder
  files of [facebookresearch/jepa](https://github.com/facebookresearch/jepa); code and
  checkpoints are CC BY-NC 4.0, see `core/LICENSE`), so only the weights are needed.
  Set `vjepa1.model.checkpoint_path` to the downloaded `.pth.tar` file itself (it is a
  PyTorch checkpoint, not an archive; don't extract it). `arch` and `resolution` must
  match the checkpoint (`vit_large`/224 for `vitl16`).
  ```bash
  wget -P checkpoints https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar
  ```
- **VideoMAEv2:** the distilled ViT-B that VideoREPA aligns to. Set
  `videomae.model.checkpoint_path`. The encoder is vendored in `videomaev2_vit.py`.
  Note that this checkpoint was fine-tuned with Kinetics-710 labels, so it is not purely
  self-supervised.
  ```bash
  wget -P checkpoints https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/distill/vit_b_k710_dl_from_giant.pth
  ```

### Data

- **IntPhys2** (CC BY-NC 4.0; accept the terms on Hugging Face and run `hf auth login`):
  ```bash
  hf download facebook/IntPhys2 --repo-type dataset --include "Main/*" --include "Debug/*" --local-dir ./data/phys2
  ```
  `Main` has 1012 labelled videos; `Debug` has 60 and is useful for a quick check.
- **Physion++:** download `readout_data.zip` and `test_data.zip` from
  `https://physion-v2.s3.amazonaws.com/` and unzip them into `./data/readout_data_physion`
  and `./data/test_data_physion` (or set your own paths in the `preprocess_physion`
  section of `args.yaml`), then:
  ```bash
  python preprocess_physion.py
  ```
  It writes one folder per category with the videos and a `metadata.csv`; point
  `cache_data.data_root` at its output (`./data/processed_physion_pp`).

## Stage 1: cache activations

Caching runs the frozen model once per video and writes pooled activations, labels and
metadata in the format defined in `data.py`. Interrupted runs resume: videos already
cached are skipped.

Set `selected_model`, then the `cache_data` settings: `dataset` (`phys2` or
`physion_pp`), `data_root`, `split` (IntPhys2 only), `output_root`, `layers`, and
`activation_pooling`. Override them in the model's own `cache_data` block where a model
differs. Then:

```bash
python S2_cache_data.py
```

Each block output is pooled on the GPU, with both poolings by default:

- `mean`: the mean over all tokens.
- `spatial_mean`: the mean over each chunk of `spatial_pooling_stride` temporal tokens
  and over space. The chunks are chosen to cover comparable time spans across models.

| Model | Cache folder under `output_root` | Keys | `mean` | `spatial_mean` |
| --- | --- | --- | --- | --- |
| `DiT` | `<model>_<mode>/<split>`, e.g. `CogVideoX-2b_fw_noised/Main` | `t<t>_layer<l>_<pooling>` or `step<k>_layer<l>_<pooling>` | (1920,) | (3, 1920): latent frames 1-12, stride 4 |
| `videomae` | `VideoMAEv2/<split>` | `layer<l>_<pooling>` | (768,) | (3, 768): 24 temporal tokens, stride 8 |
| `vjepa1` | `VJEPA1/<split>` | `layer<l>_<pooling>` | (1024,) | (2, 1024): 8 temporal tokens, stride 4 |

Physion++ caches both splits, `readout_data` and `test_data`, in one pass. Each video is
trimmed to the frames before `start_frame_for_prediction` before the frames are sampled.

### DiT specifics (`DiT.cache_data`)

Every combination of the DiT models in `selected_model` and the modes in
`DiT.cache_data.noise_modes` is cached:

- `fw_noised`: Gaussian forward noising at `noise_timesteps`. With a list of
  `gaussian_seed` values it writes one cache per seed (needed for `S4_seed_probe_DiT.py`).
- `inv_noised`: DDIM inversion (IFE) at `noise_level_steps`.

The empty-prompt T5 embedding is cached at `null_text_embedding_path`, so T5 is not
loaded. With several GPUs visible, the videos are split across them (one model copy per
GPU, all writing into the same output); set `num_gpus` or `CUDA_VISIBLE_DEVICES` to
limit it.

### One video

To inspect one video instead of a dataset (writes `features/layer_XX.pt`, using the
model's `get_activations` section):

```bash
python -m models.videomae.get_activations --video_path ./clip.mp4   # or models.vjepa1 / models.DiTs
```

## Stage 2: run the probes

Set `selected_model`, then the `probe` section: `dataset` (one or a list, probed in
turn), `result_output_root`, and the training and early-stopping settings, shared by every model.
`probe.data` sets `physion_root` and `phys2_root`: one root per dataset, holding the caches
of every model (e.g. `DiTs/<model>_<mode>`, `VideoMAEv2`, `VJEPA1`). Each run finds its
cache folder by name at any depth under the root. The DiT models in `selected_model`, each
with every mode in `probe.data.noise_modes`, pick the DiT caches; the encoders ignore
`noise_modes`.
Then:

```bash
python S3_probe.py
```

One linear probe is trained per (noise level, layer, pooling) for DiT caches, and per
(layer, pooling) for the encoder caches. `spatial_mean` features are flattened.

- **IntPhys2:** `cv_folds`-fold cross-validation grouped by scene. Early stopping uses
  a validation split of each fold's training scenes.
- **Physion++:** trains on `readout_data` and tests on `test_data`. Early stopping uses
  a validation split of `readout_data`'s scenes (`scenario_subfolder`), so `test_data`
  is only scored.

Results go to `<result_output_root>/<dataset>/`:

- `probe_metrics_<cache folder>.csv`: one row per probe, with metrics averaged over
  folds, overall and per condition.
- On IntPhys2, also `relative_surprise[_scenes]_<cache folder>.csv`: per scene,
  `z(impossible) - z(possible)`, where `z = logit_impossible - logit_possible`.

Finished probes are skipped on a rerun; set `overwrite: True` to start over. A failing
run is logged and the others continue.

### Seed robustness (DiT)

The `DiT.seed_probe` section trains same-seed and cross-seed probes. It needs the
multi-seed `fw_noised` caches, and it writes its CSVs and figures to its own
`result_output_root`:

```bash
python S4_seed_probe_DiT.py
```

## Extra: generation and noising experiments (DiT)

```bash
python -m models.DiTs.inference          # text-to-video from DiT.inference.prompt
python -m models.DiTs.get_activations --video_path ./clip.mp4
python S1_inversion_traj_DiT.py          # DDIM inversion trajectory accuracy and reconstruction (DiT.recon)
```
