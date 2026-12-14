# CS7170 project: Effectiveness of World models in improving physics in video generative models

This repository contains the code for a CS7170 course project that studies whether
world-model-style representations improve the physical plausibility of videos produced
by text-to-video diffusion models. It works with a baseline video generator
(CogVideoX-2B) and a physics-aware fine-tune of the same model (VideoREPA-2B), and asks
how much the baseline's internal representations already encode intuitive physics:

- **Generation:** text-to-video inference for both models with matching settings.
- **Activation extraction:** encode a real video with the CogVideoX VAE, noise it to a
  diffusion timestep, and record the outputs of selected Transformer blocks.
- **Physics probing:** cache latents and activations for the
  [IntPhys2](https://github.com/facebookresearch/IntPhys2) benchmark and train linear
  probes that classify videos as physically possible or impossible.
- **Noising analysis:** compare DDIM inversion with Gaussian noising at a matched
  signal-to-noise ratio, by reconstruction quality and by how similar the resulting
  activations are.

## Repository layout

```
.
├── data.py                     # IntPhys2 cache format and PyTorch dataset for the probes
├── models/
│   ├── DiTs/                   # CogVideoX-2B and VideoREPA-2B
│   │   ├── inference.py        # Text-to-video inference
│   │   ├── get_activations.py  # Transformer activations for one input video
│   │   ├── read_activation.py  # Example for loading a saved activation file
│   │   ├── cache_data.py       # Cache IntPhys2 latents/activations (forward or inverse noising)
│   │   ├── gaussian_probe.py   # Train / evaluate possible-vs-impossible linear probes
│   │   ├── recon.py            # DDIM inversion vs SNR-matched Gaussian noising experiment
│   │   ├── diffusion.py        # VAE encode/decode, noising, DDIM inversion and denoising
│   │   ├── video_processing.py # Video loading and VAE preprocessing
│   │   ├── utils.py            # Config loading, device/dtype selection, pipeline loading
│   │   ├── args.yaml           # All settings; its inference section holds model, prompt, input/output paths, generation settings
│   │   ├── act_args.yaml       # Layers, timestep, prompt and seed for get_activations.py
│   │   └── requirements.txt    # Python dependencies
│   ├── video-repa/             # VideoREPA-2B (CogVideoX-2B with a fine-tuned transformer)
│   │   ├── run.py              # Text-to-video inference
│   │   └── inference_args.yaml # Prompt, checkpoint paths and generation settings
│   └── vjepa1/, videomae/,     # Frozen SSL encoders (V-JEPA 1, VideoMAEv2; vjepa2 extra):
│       vjepa2/                 #   feature caching and linear probes
├── scripts/
│   └── ssl_baselines/          # SLURM pipeline for the encoder baselines on IntPhys2 and Physion++ (see its README)
└── .gitignore
```

## Components

### Shared modules (`models/DiTs`)

- **`utils.py`** reads the `inference` section of `args.yaml`, picks the device and dtype (falling back to
  float32 on CPU), and loads `CogVideoXPipeline` from Hugging Face (`THUDM/CogVideoX-2b`
  by default) or a local directory, with VAE slicing/tiling and optional sequential CPU
  offloading.
- **`video_processing.py`** reads a video, samples a fixed number of frames uniformly,
  and resizes and normalises it into the `(batch, 3, frames, H, W)` layout in `[-1, 1]`
  that the CogVideoX VAE expects. Its `make_video_frame_grid(video_paths, fps)` helper
  returns a labeled PIL image containing frames sampled at the requested rate.
- **`diffusion.py`** wraps the pipeline's own VAE, scheduler and text encoder: VAE
  encoding/decoding, Gaussian forward noising, DDIM inversion and DDIM denoising on a
  shared timestep grid, text and rotary-embedding inputs for the Transformer, and
  noise-level statistics (SNR, effective SNR, finding the timestep that matches a given SNR).

### Generation

- **`models/DiTs/inference.py`** generates a video from the prompt in the
  `inference` section of `args.yaml` and saves it as an MP4.
- **`models/video-repa/run.py`** loads the fine-tuned VideoREPA-2B transformer
  ([`aHapBean/VideoREPA`](https://huggingface.co/aHapBean/VideoREPA), subfolder
  `VideoREPA_2B/transformer`) and combines it with the VAE, T5 text encoder, tokenizer and
  scheduler from the base CogVideoX-2B model. Sampling follows VideoREPA's released
  inference: the DPM scheduler with trailing timestep spacing, dynamic classifier-free
  guidance and a CPU-seeded generator. The alignment projector weights that are used only
  for VideoREPA's training loss are dropped at load time.

### Activation extraction

- **`get_activations.py`** VAE-encodes an input video, noises it to the timestep in
  `act_args.yaml` (default 500), runs a single Transformer forward pass, and saves the
  outputs of the selected blocks (default `0, 5, 10, 15, 20, 25, 29` of the 30) to
  `features/layer_XX.pt`. Each file also stores the timestep, prompt, video path and the
  `(frames, rows, cols)` token grid. Its `collect_activations` function can also be
  called from Python.
- **`read_activation.py`** loads one saved file and reshapes the token sequence back into
  that grid.

### Physics probing on IntPhys2

1. **`cache_data.py`** caches features for an IntPhys2 split (`Main` or `Debug`). The
   mode is set in the `cache_data` section of `args.yaml`:
   - **`fw_noised`** encodes every video once with the VAE and caches the fp16 latents
     together with the label (1 = possible, 0 = impossible), condition and scene. With
     `store_activations`, it also noises the latents to each configured timestep with each
     noise seed, runs the Transformer, and caches the pooled outputs of the chosen layers
     (defaults: timesteps `300, 800`, layers `10, 18`, seeds `0–3`, mean pooling to a
     1920-d vector).
   - **`inv_noised`** inverts each video's latents with DDIM inversion (IFE, from
     `recon.py`) and caches only the pooled Transformer activations at the requested
     noise-level steps and layers, with `mean` and/or `spatial_mean` pooling. These are
     read with `CachedNoisedActivationDataset` in `data.py`.

   Interrupted runs resume where they stopped.
2. **`data.py`** (repository root) defines that cache format and provides
   `CachedIntPhys2Dataset`, which can select any combination of timesteps, layers and seeds,
   plus a train/test split by scene, so that generations of the same scene never appear
   in both sets.
3. **`gaussian_probe.py`** in `mode="train"` fits one linear probe per
   (timestep, layer, seed) on the train split. In `mode="eval"` it tests every probe on
   the test split at every seed and writes `probe_eval.csv` (loss, accuracy and ROC AUC,
   overall and per condition, summarised separately for same-seed and cross-seed pairs) and
   `seed_cosine_similarity.csv` (how similar the activations from different noise seeds are).

### DDIM inversion vs Gaussian noising (`recon.py`)

For each input video and caption, `recon.py` noises the clean latents to each target
timestep with DDIM inversion, then finds the Gaussian timestep whose SNR is closest to
the inverted latents' effective SNR and noises the latents to it with each seed. For every
noised latent it records Transformer activations and noise statistics. It can also denoise
the latent back to a clean video with DDIM and measure latent MSE and PSNR, with a
VAE-only reconstruction as the upper bound. Results go to
`output/recon_roundtrip/metrics.csv`, along with optional MP4s of the noised and
reconstructed videos. The CSV also includes activation similarity (L2 and cosine) between
pairs of Gaussian seeds and between inverse-DDIM and Gaussian activations.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install pandas tqdm   # used by the probing scripts, not yet in requirements.txt
```

The same environment is used for both models. A CUDA GPU is strongly recommended;
on CPU the scripts fall back to float32 and run extremely slowly.
The `inference` section of `args.yaml` currently sets `local_files_only: true`, so model weights must already
be in the Hugging Face cache or a local directory. Set it to `false` to download them on
the first run.

## Usage

The generation and activation scripts read their settings from the YAML files next to
them; pass `--config` to use a different file.

```bash
cd models/DiTs
python inference.py --config args.yaml                        # CogVideoX-2B video
python get_activations.py --video_path ./clip.mp4             # activations -> ./features
python read_activation.py

cd ../video-repa
python run.py --config inference_args.yaml                    # VideoREPA-2B video
```

`cache_data.py` reads its settings from the `cache_data` section of `args.yaml`; the
other experiment scripts take theirs from the `config` dictionary in their `main()`
function. That includes dataset, cache and output paths, which currently point
to directories on the course cluster and need to be changed before running anywhere else.

```bash
cd models/DiTs
python cache_data.py         # 1. cache IntPhys2 latents and activations (mode in args.yaml)
python gaussian_probe.py     # 2. mode="train", then rerun with mode="eval"
python recon.py              # DDIM inversion vs Gaussian noising round trip

cd ../..
python data.py --cache_root <cache dir> --feature activations --timesteps 300 --layers 10 18
                             # check that the cache loads
```
