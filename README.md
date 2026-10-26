# CS7170 project: Effectiveness of World models in improving physics in video generative models

This repository contains the code for a CS7170 course project that studies whether
world-model-style representations improve the physical plausibility of videos produced
by text-to-video diffusion models. It compares a baseline video generator
(CogVideoX-2B) with a physics-aware fine-tune of the same model (VideoREPA-2B),
and provides tooling to inspect the internal Transformer activations of the baseline.

## Repository layout

```
.
├── models/
│   ├── cvx/                    # Baseline: CogVideoX-2B
│   │   ├── run.py              # Text-to-video inference
│   │   ├── get_activations.py  # Inference + capture of intermediate Transformer activations
│   │   ├── read_activation.py  # Small example for loading a saved activation file
│   │   ├── inference_args.yaml # Prompt, output path and generation settings
│   │   ├── act_args.yaml       # Which Transformer blocks to record and where to save them
│   │   └── requirements.txt    # Python dependencies
│   └── video-repa/             # VideoREPA-2B (CogVideoX-2B with a fine-tuned transformer)
│       ├── run.py              # Text-to-video inference
│       └── inference_args.yaml # Prompt, checkpoint paths and generation settings
└── .gitignore
```

## Components

### `models/cvx` — CogVideoX-2B baseline

- **`run.py`** loads `CogVideoXPipeline` from Hugging Face (`THUDM/CogVideoX-2b` by default)
  or a local directory, generates a video from the prompt in `inference_args.yaml`, and
  saves it as an MP4. It enables VAE slicing/tiling and can optionally use sequential CPU
  offloading to reduce VRAM usage.
- **`get_activations.py`** runs the same inference while registering forward hooks on
  selected Transformer blocks (by default blocks `0, 5, 10, 15, 20, 25, 29` of the 30).
  Every captured block output is moved to the CPU and saved to
  `features/layer_XX.pt`, one file per layer, with one record per Transformer call
  during denoising.
- **`read_activation.py`** shows how to load one of these files and print the shape and
  dtype of each recorded activation.

### `models/video-repa` — VideoREPA-2B

- **`run.py`** loads the fine-tuned VideoREPA-2B transformer
  ([`aHapBean/VideoREPA`](https://huggingface.co/aHapBean/VideoREPA), subfolder
  `VideoREPA_2B/transformer`) and combines it with the VAE, T5 text encoder, tokenizer and
  scheduler from the base CogVideoX-2B model. Sampling follows VideoREPA's released
  inference: bfloat16, the DPM scheduler with trailing timestep spacing, dynamic
  classifier-free guidance and a CPU-seeded generator. The alignment projector weights
  used only for VideoREPA's training loss are dropped at load time.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r models/cvx/requirements.txt
```

The same environment is used for both models. A CUDA GPU is strongly recommended;
on CPU the scripts fall back to float32 and generation is extremely slow.

## Usage

All settings are read from YAML files next to each script; pass `--config` to use a
different file.

```bash
# Baseline CogVideoX-2B video
cd models/cvx
python run.py --config inference_args.yaml

# Baseline video + intermediate activations (written to ./features)
python get_activations.py --config inference_args.yaml --act_config act_args.yaml
python read_activation.py

# VideoREPA-2B video
cd ../video-repa
python run.py --config inference_args.yaml
```

Both models default to 49 frames at 720×480, 50 denoising steps, guidance scale 6.0,
seed 42 and 8 fps, so outputs for the same prompt can be compared directly. Model
weights are downloaded into the Hugging Face cache on first run unless
`local_files_only` is set to `true`.
