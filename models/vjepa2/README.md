# V-JEPA 2 (`models/vjepa2`)

These scripts run the CogVideoX IntPhys2 probing pipeline with the V-JEPA 2 video
encoder ([`facebook/vjepa2-*`](https://huggingface.co/collections/facebook/v-jepa-2),
native in `transformers` ≥ 4.53).

| File | Role | CogVideoX counterpart |
| --- | --- | --- |
| `model_args.yaml` | Checkpoint, frames, resolution, resize mode, dtype, layers | `args.yaml` (inference section) + `act_args.yaml` |
| `utils.py` | Config loading, device/dtype, model loading, encoder block lookup | `utils.py` |
| `video_processing.py` | Same frame decoding/sampling as cvx; resize + ImageNet normalization | `video_processing.py` |
| `get_activations.py` | Encoder block outputs for one video → `features/layer_XX.pt` | `get_activations.py` |
| `cache_features.py` | Encode IntPhys2 and cache pooled activations in the `data.py` format | `cache_data.py` (`fw_noised`) |
| `probe.py` | Runs `models/DiTs/gaussian_probe.py` with a V-JEPA 2 config | `gaussian_probe.py` |

## Differences from the CogVideoX pipeline

- **No VAE, noise or timestep.** The encoder sees clean pixels. To keep the
  `(timesteps, layers, seeds)` cache layout, every activation is stored under a
  placeholder timestep 0 and seed 0 (`t0_layer{l}_seed0`), so `data.py` and
  `gaussian_probe.py` run unchanged. This means there is one probe per layer, and
  the cross-seed results are trivial. No latents are cached, so `data.py`'s
  `feature="latents"` does not apply.
- **Tokens.** With 64 frames at 256 px, tubelet 2 and patch 16, the token grid is
  32 × 16 × 16 = 8192 tokens. There is no CLS token, so mean pooling covers every
  token, as it does for CogVideoX.
- **Block outputs.** Hooks on `encoder.layer[i]` record the residual stream
  before the encoder's final layer norm, which equals
  `hidden_states[i + 1]`. The forward pass stops after the deepest requested
  block, so the predictor never runs.
- **Resizing.** `resize_mode: resize` (the default) squashes the full frame to a
  square and keeps the whole field of view, like the cvx scripts.
  `resize_mode: processor` uses the released processor (resize the short side to
  292, then center crop to 256), which matches V-JEPA 2's own evaluation but can
  crop out events near the frame edges.

## Usage

```bash
cd models/vjepa2
python get_activations.py --video_path ./clip.mp4   # activations -> ./features
python cache_features.py                            # set data_root / cache_root in main()
python probe.py                                     # mode="train", then mode="eval"

cd ../..
python data.py --cache_root <vjepa2 cache dir> --feature activations --timesteps 0 --layers 8 14
```

Keep `train_subset_fraction` and `split_seed` in `probe.py` equal to the
CogVideoX probe config, so every model is trained and tested on the same scenes.
