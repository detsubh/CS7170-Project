# VideoMAEv2 (`models/videomae`)

These scripts run the CogVideoX IntPhys2 probing pipeline with **VideoREPA's
frozen teacher**: the VideoMAEv2 ViT-B checkpoint `vit_b_k710_dl_from_giant.pth`,
which VideoREPA's TRD loss aligns CogVideoX's layer 18 to
(`finetune/models/cogvideox_t2v_align/lora_trainer.py` in the VideoREPA repo).
It is structured the same way as `models/vjepa1` and `models/vjepa2`. This folder
previously held VideoMAE v1 (`MCG-NJU/videomae-base`); that version is in git
history.

| File | Role | CogVideoX counterpart |
| --- | --- | --- |
| `model_args.yaml` | Checkpoint, arch, input protocol (frames, first-frame drop, size), resize mode, dtype, layers | `args.yaml` (inference section) + `act_args.yaml` |
| `videomaev2_vit.py` | Vendored VideoMAEv2 ViT encoder (MIT, OpenGVLab) with VideoREPA's position-embedding interpolation | — |
| `utils.py` | Config loading, device/dtype, checkpoint loading, encoder block lookup | `utils.py` |
| `video_processing.py` | Same frame decoding/sampling as cvx; first-frame drop, bicubic resize, ImageNet normalization | `video_processing.py` |
| `get_activations.py` | Encoder block outputs for one video → `features/layer_XX.pt` | `get_activations.py` |
| `cache_features.py` | Encode IntPhys2 and cache pooled activations in the `data.py` format | `cache_data.py` (`fw_noised`) |
| `probe.py` | Runs `models/DiTs/gaussian_probe.py` with a VideoMAEv2 config | `gaussian_probe.py` |

## Checkpoint

```bash
wget https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/distill/vit_b_k710_dl_from_giant.pth
```

Set `model.checkpoint_path` in `model_args.yaml`. The Hugging Face repo may ask
you to accept its terms and log in (`huggingface-cli login`) first. No
`transformers`, `timm` or VideoMAEv2 clone is needed: the encoder is defined in
`videomaev2_vit.py`.

**This is not a purely self-supervised model.** The VideoMAEv2 model zoo lists it
under *Distillation*: a ViT-B distilled from a ViT-g that was pretrained with
masked autoencoding and then **fine-tuned with labels on Kinetics-710**. It is the
right model to probe as *VideoREPA's teacher*, but describe it in the report as
"MAE-pretrained, supervised-fine-tuned, distilled", not as pure pixel prediction.

The checkpoint's classification head (`fc_norm`, `head`) is skipped. Any other key
that does not load, such as layer-scale `gamma_*` weights, raises an error.
VideoREPA itself loads with `strict=False` and only prints mismatches.

## Input protocol

The defaults reproduce how VideoREPA feeds its teacher:

| | VideoREPA protocol (default) | Native VideoMAEv2 |
| --- | --- | --- |
| Frames sampled | 49 (the CogVideoX frames) | 16 |
| `drop_first_frame` | `True` → 48 frames | `False` |
| Size | 160 × 240 (⅓ of 480 × 720) | 224 × 224 |
| Token grid | 24 × 10 × 15 = 3600 | 8 × 14 × 14 = 1568 |
| Position embeddings | interpolated (bicubic over space, then linear over time) | as pretrained |

With the default protocol, the encoder sees exactly CogVideoX's frames 1–48, and its
24 temporal tokens map 2:1 onto CogVideoX's latent frames 1–12. This makes features
directly comparable with CogVideoX/VideoREPA activations, including for CKA, and
`time` pooling gives 24 temporal tokens that split evenly into the report's 3
temporal chunks (8 each). The cost is that 48 frames at 160 × 240 is outside the
16 × 224 × 224 shape the teacher was trained on, which VideoREPA accepts as well.
To report the native protocol instead, or in addition, change the four settings
listed in `model_args.yaml` and use a separate `cache_root`.

Other preprocessing follows VideoREPA: ImageNet mean/std and bicubic resizing.
`resize_mode: resize` squashes the frame to the target size, keeping the whole field
of view. `center_crop` scales to cover the target size and crops the center.

## Differences from the CogVideoX pipeline

- **No VAE, noise or timestep.** The encoder sees clean pixels with every token
  visible. To keep the `(timesteps, layers, seeds)` cache layout, every activation
  is stored under a placeholder timestep 0 and seed 0 (`t0_layer{l}_seed0`), so
  `data.py` and `gaussian_probe.py` run unchanged. There is one probe per layer,
  and the cross-seed results are trivial. No latents are cached.
- **Block outputs.** Hooks on `blocks[i]` record the residual stream. There is no
  final norm, so block 11 equals the features VideoREPA aligns to. The forward pass
  stops after the deepest requested block.
- **Layers.** ViT-B has 12 blocks (0–11), and all are cached by default. Block 11 is
  the alignment target. Blocks 4 and 7 sit at the same relative depth as CogVideoX's
  10 and 18 of 30.

## Pooling variants and surprise

`cache_features.py` caches `pooling="time"`, the spatial mean per temporal slice
(24 slices with the default protocol). That one cache serves both of the report's pooling variants.
`gaussian_probe.py` builds the features at probe time:

- `feature_pooling="mean"` averages the slices. This is identical to mean pooling
  over all tokens, because every slice has the same number of tokens.
- `feature_pooling="chunks"` averages `num_chunks` contiguous groups of slices
  (24 → 8/8/8, aligned 2:1 with CogVideoX latent frames 1–12) and flattens them, so one linear probe sees all chunks.

Run `probe.py` train + eval once per variant. They can share `output_dir`, since
chunk files get a `_chunks3` suffix. Eval also writes `probe_scores*.csv` (per-video
score and surprise, `surprise = logit(impossible) - logit(possible)`) and
`probe_surprise*.csv` (paired accuracy: surprise(impossible) > surprise(possible)
within each `pair_by` group). If most groups are skipped for lacking a label,
rerun with `pair_by="scene"`, or use
`python ../DiTs/surprise.py probes/probe_scores.csv --pair_by scene`.

## Usage

```bash
cd models/videomae
python get_activations.py --video_path ./clip.mp4   # activations -> ./features
python cache_features.py                            # set data_root / cache_root in main()
python probe.py                                     # mode="train", then mode="eval"

cd ../..
python data.py --cache_root <videomaev2 cache dir> --feature activations --timesteps 0 --layers 4 11
```

Keep `train_subset_fraction` and `split_seed` in `probe.py` equal to the
CogVideoX probe config, so every model is trained and tested on the same scenes.
