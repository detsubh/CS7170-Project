# VideoMAE v1 (`models/videomae`)

These scripts run the CogVideoX IntPhys2 probing pipeline with the VideoMAE (v1)
video encoder ([`MCG-NJU/videomae-*`](https://huggingface.co/MCG-NJU), native in
`transformers` as `VideoMAEModel`). It is structured the same way as `models/vjepa2`.

| File | Role | CogVideoX counterpart |
| --- | --- | --- |
| `model_args.yaml` | Checkpoint, frames, resolution, resize mode, dtype, layers | `inference_args.yaml` + `act_args.yaml` |
| `utils.py` | Config loading, device/dtype, model loading, input-shape check, encoder block lookup | `utils.py` |
| `video_processing.py` | Same frame decoding/sampling as cvx; resize or center crop + ImageNet normalization | `video_processing.py` |
| `get_activations.py` | Encoder block outputs for one video → `features/layer_XX.pt` | `get_activations.py` |
| `cache_features.py` | Encode IntPhys2 and cache pooled activations in the `data.py` format | `cache_data.py` (`fw_noised`) |
| `probe.py` | Runs `models/cvx/gaussian_probe.py` with a VideoMAE config | `gaussian_probe.py` |

## Checkpoint

The default, `MCG-NJU/videomae-base`, is the **self-supervised** ViT-B, pretrained
on Kinetics-400 with masked autoencoding. These checkpoints are saved as
`VideoMAEForPreTraining`. `VideoMAEModel` loads only the encoder, and
`transformers` logs the decoder weights as `UNEXPECTED`, which is expected.
Avoid the `-finetuned-kinetics` / `-finetuned-ssv2` checkpoints unless you want
features after supervised action-classification fine-tuning.

## Differences from the CogVideoX pipeline

- **No VAE, noise or timestep.** The encoder sees clean pixels with no tube
  masking (`bool_masked_pos=None`), so it encodes every token. To keep the
  `(timesteps, layers, seeds)` cache layout, every activation is stored under a
  placeholder timestep 0 and seed 0 (`t0_layer{l}_seed0`), so `data.py` and
  `gaussian_probe.py` run unchanged. This means there is one probe per layer,
  and the cross-seed results are trivial. No latents are cached.
- **Fixed input shape.** VideoMAE's position embeddings are a fixed sinusoidal
  table, so `num_frames` and `resolution` must equal the checkpoint's (16 and
  224). `load_model` raises if they differ.
- **Tokens.** 16 frames at 224 px, tubelet 2 and patch 16, give
  8 × 14 × 14 = 1568 tokens. There is no CLS token, so mean pooling covers every
  token.
- **Temporal coverage.** 16 frames are sampled uniformly over the *whole* clip,
  like the other models. VideoMAE was pretrained on denser clips (stride 4 on
  Kinetics, about 2 s), so on long IntPhys2 videos the frames are further apart
  than in pretraining. Short, fast events can fall between sampled frames.
- **Block outputs.** Hooks on `encoder.layer[i]` record the residual stream
  before the final layer norm, which equals `hidden_states[i + 1]`. The forward
  pass stops after the deepest requested block.
- **Resizing.** `resize_mode: resize` (the default) squashes the full frame to a
  square and keeps the whole field of view, like the cvx and vjepa2 scripts.
  `resize_mode: center_crop` resizes the short side to 224, then center crops,
  as VideoMAE's released processor does. It is done in torch here, because the
  checkpoints ship a legacy feature-extractor config.
- **Layers.** ViT-B has 12 blocks (0–11). Blocks 4 and 7 sit at the same
  relative depth as CogVideoX's 10 and 18 of 30. The default sweep is
  `[2, 4, 7, 9, 11]`. For `videomae-large` (24 blocks), use e.g. `[4, 8, 14, 20, 23]`.

## Usage

```bash
cd models/videomae
python get_activations.py --video_path ./clip.mp4   # activations -> ./features
python cache_features.py                            # set data_root / cache_root in main()
python probe.py                                     # mode="train", then mode="eval"

cd ../..
python data.py --cache_root <videomae cache dir> --feature activations --timesteps 0 --layers 4 7
```

`model_args.yaml` sets `local_files_only: True`, so download the checkpoint
first, e.g. `huggingface-cli download MCG-NJU/videomae-base`, or set it to
`False` for the first run.

Keep `train_subset_fraction` and `split_seed` in `probe.py` equal to the
CogVideoX probe config, so every model is trained and tested on the same scenes.
