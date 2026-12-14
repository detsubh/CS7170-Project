# V-JEPA (`models/vjepa1`)

These scripts run the CogVideoX IntPhys2 probing pipeline with the original
V-JEPA video encoder (Bardes et al., 2024, *Revisiting Feature Prediction for
Learning Visual Representations from Video*), the model cited in the check-in
report. V-JEPA 1 is not in `transformers`, so the encoder comes from the official
[`facebookresearch/jepa`](https://github.com/facebookresearch/jepa) code and its
released checkpoints. The pipeline otherwise matches `models/vjepa2`.

| File | Role | CogVideoX counterpart |
| --- | --- | --- |
| `model_args.yaml` | jepa repo, checkpoint, arch, frames, resolution, resize mode, dtype, layers | `inference_args.yaml` + `act_args.yaml` |
| `utils.py` | Config loading, device/dtype, encoder construction and checkpoint loading | `utils.py` |
| `video_processing.py` | Same frame decoding/sampling as cvx; resize or jepa center crop + ImageNet normalization | `video_processing.py` |
| `get_activations.py` | Encoder block outputs for one video → `features/layer_XX.pt` | `get_activations.py` |
| `cache_features.py` | Encode IntPhys2 and cache pooled activations in the `data.py` format | `cache_data.py` (`fw_noised`) |
| `probe.py` | Runs `models/DiTs/gaussian_probe.py` with a V-JEPA config | `gaussian_probe.py` |

## Setup

```bash
git clone https://github.com/facebookresearch/jepa.git /path/to/jepa
wget https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar
```

Set `model.jepa_repo` and `model.checkpoint_path` in `model_args.yaml`. Only
`src/models/` from the jepa repo is imported (it needs only `torch` and
`numpy`); the repo itself does not need to be installed.

| Checkpoint | `arch` | `resolution` | Blocks | Hidden |
| --- | --- | --- | --- | --- |
| `vitl16.pth.tar` | `vit_large` | 224 | 24 | 1024 |
| `vith16.pth.tar` | `vit_huge` | 224 | 32 | 1280 |
| `vith16-384.pth.tar` | `vit_huge` | 384 | 32 | 1280 |

The weights are the EMA `target_encoder` entry of the checkpoint, with the
`module.` / `backbone.` prefixes stripped, as in the jepa frozen evaluation
(`evals/video_classification_frozen/eval.py`). Missing encoder weights or a
shape mismatch (e.g. the wrong `resolution` for the checkpoint) raise an error.

## Differences from `models/vjepa2`

- **Model loading.** The encoder is built with the jepa repo's `vit_large` /
  `vit_huge` (patch 16, tubelet 2, `uniform_power=True`, as in the released
  configs) instead of `AutoModel`. Only the encoder is loaded, not the predictor.
- **Input layout.** The jepa encoder takes `(batch, 3, frames, H, W)`;
  `collect_activations` permutes the `(batch, frames, 3, H, W)` output of
  `preprocess_video`.
- **Shape.** The checkpoints are trained on 16-frame clips at 224 px:
  8 × 14 × 14 = 1568 tokens. Other frame counts run because the positional
  embedding is interpolated, but they are out of distribution. There is no
  CLS token, so mean pooling covers every token.
- **Block outputs.** Hooks on `blocks[i]` record the residual stream before the
  encoder's final layer norm. The forward pass stops after the deepest
  requested block.
- **Resizing.** `resize_mode: resize` (the default) squashes the full frame to
  a square and keeps the whole field of view, like the cvx scripts.
  `resize_mode: center_crop` reimplements the jepa eval transform (resize the
  short side to `resolution * 256 / 224`, then center crop), which can crop out
  events near the frame edges. There is no HF processor.

As in `models/vjepa2`, there is no VAE, noise or timestep: every activation is
stored under a placeholder timestep 0 and seed 0 (`t0_layer{l}_seed0`), so
`data.py` and `gaussian_probe.py` run unchanged, there is one probe per layer, and
the cross-seed results are trivial.

## Temporal coverage

CogVideoX sees 49 frames (13 latent slices). Here, 16 frames are sampled
uniformly over the whole clip, so the stride between sampled frames is large and
a brief violation (e.g. an object vanishing for a few frames) can fall between
them. Report this as a limitation, or spot-check impossible clips. With `time`
pooling the encoder gives 8 temporal tokens, so the 3-chunk pooling splits them
unevenly (3/3/2; see below).

## Pooling variants and surprise

`cache_features.py` caches `pooling="time"`, the spatial mean per temporal slice
(8 slices at 16 frames). That one cache serves both of the report's pooling variants.
`gaussian_probe.py` builds the features at probe time:

- `feature_pooling="mean"` averages the slices. This is identical to mean pooling
  over all tokens, because every slice has the same number of tokens.
- `feature_pooling="chunks"` averages `num_chunks` contiguous groups of slices
  (8 → 3/3/2) and flattens them, so one linear probe sees all chunks.

Run `probe.py` train + eval once per variant. They can share `output_dir`, since
chunk files get a `_chunks3` suffix. Eval also writes `probe_scores*.csv` (per-video
score and surprise, `surprise = logit(impossible) - logit(possible)`) and
`probe_surprise*.csv` (paired accuracy: surprise(impossible) > surprise(possible)
within each `pair_by` group). If most groups are skipped for lacking a label,
rerun with `pair_by="scene"`, or use
`python ../DiTs/surprise.py probes/probe_scores.csv --pair_by scene`.

## Usage

```bash
cd models/vjepa1
python get_activations.py --video_path ./clip.mp4   # activations -> ./features
python cache_features.py                            # set data_root / cache_root in main()
python probe.py                                     # mode="train", then mode="eval"

cd ../..
python data.py --cache_root <vjepa1 cache dir> --feature activations --timesteps 0 --layers 8 14
```

Keep `train_subset_fraction` and `split_seed` in `probe.py` equal to the
CogVideoX probe config, so every model is trained and tested on the same scenes.

The jepa code and checkpoints are released under CC BY-NC 4.0 (see the jepa
repo's LICENSE).
