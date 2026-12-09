# Spatio-Temporal Latent World Model for Closed-Loop Driving

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-DINOv2%20ViT--S%2F14-1D4ED8)](https://github.com/facebookresearch/dinov2)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155.svg)](LICENSE)

Lightweight latent world model (**5.21M trainable parameters**) for vision-based autonomous driving in closed loop. A frozen **DINOv2 ViT-S/14** extracts `8×8` spatial patch grids across a 3-frame history (`Δt = 0.75 s`); a temporal motion CNN and a 3-step autoregressive **RSSM** jointly model latent scene dynamics and predict 3 future waypoints (`+0.75 s`, `+1.50 s`, `+2.25 s`) for steering and braking control.

<p align="center">
  <img src="assets/architecture.png" alt="WorldModelWaypointNetV2 Architecture" width="100%">
</p>

## Notebooks

| Notebook | Description | Run |
| :--- | :--- | :---: |
| [`01_train_world_model_v2.ipynb`](notebooks/01_train_world_model_v2.ipynb) | End-to-end training on all 10 chunks of `comma2k19` with `int8` `8×8` caching, motion cues, 5× curve/braking weighting, and synthetic lane-recovery augmentation. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FNAVA123/dinov2-world-model-driving/blob/main/notebooks/01_train_world_model_v2.ipynb) |
| [`02_eval_vista2_closed_loop.ipynb`](notebooks/02_eval_vista2_closed_loop.ipynb) | Pure closed-loop evaluation in VISTA 2.0 with FPS-synchronized 3-frame visual history, Flip-TTA, full braking down to `0 km/h`, and 3D trajectory HUD recording. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FNAVA123/dinov2-world-model-driving/blob/main/notebooks/02_eval_vista2_closed_loop.ipynb) |

## Method Summary

| Component | Specification |
| :--- | :--- |
| **Visual Perception** | Frozen `DINOv2 ViT-S/14` → `8×8` spatial grid (`64 × 384`) + `[CLS]` token (`384`), cached in per-frame symmetric `int8` (`cos > 0.9998`). |
| **Temporal Context** | 3-frame RGB history (`t − 1.50 s`, `t − 0.75 s`, `t`) + explicit spatial difference branch (`motion_conv`) for relative speed & braking cues. |
| **Latent World Model** | 3-step autoregressive RSSM (`GRUCell`, `h ∈ ℝ²⁵⁶`, `s ∈ ℝ³²`) supervised on future `[CLS]`, lower road strips (`8 × 384`), and `64×64` decoding. |
| **Closed-Loop Training** | `5×` weighting on curves & decelerations, lateral (`70%`) & longitudinal (`65%`) kinematic dropout, and perspective grid warping for lane recovery. |
| **Planning & Control** | 3 ego-centric waypoints (`+0.75 s`, `+1.50 s`, `+2.25 s`), Flip-TTA symmetry averaging, Pure Pursuit steering, and braking down to `0 km/h`. |

## Repository Structure

```text
dinov2-world-model-driving/
├── assets/
│   └── architecture.png                 # Model architecture overview
├── notebooks/
│   ├── 01_train_world_model_v2.ipynb    # Training pipeline (comma2k19)
│   └── 02_eval_vista2_closed_loop.ipynb # Closed-loop evaluation (VISTA 2.0)
├── videos/
│   ├── vista2_closed_loop.mp4           # VISTA 2.0 closed-loop rollout
│   ├── metadrive_benchmark.mp4          # MetaDrive 3D closed-loop benchmark
│   └── metadrive_fast_traffic.mp4       # MetaDrive fast-traffic & braking test
├── LICENSE
└── README.md
```

## Closed-Loop Demos

- **VISTA 2.0:** [`videos/vista2_closed_loop.mp4`](videos/vista2_closed_loop.mp4)
- **MetaDrive 3D Benchmark:** [`videos/metadrive_benchmark.mp4`](videos/metadrive_benchmark.mp4)
- **MetaDrive Fast Traffic:** [`videos/metadrive_fast_traffic.mp4`](videos/metadrive_fast_traffic.mp4)

## Citation

```bibtex
@misc{nava2026dinov2worldmodel,
  author = {Francisco Nava},
  title  = {Spatio-Temporal Latent World Model for Closed-Loop Autonomous Driving},
  year   = {2026},
  url    = {https://github.com/FNAVA123/dinov2-world-model-driving}
}
```

## License

Released under the [MIT License](LICENSE).
