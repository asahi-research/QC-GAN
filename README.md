# QC-GAN: A Parameter-Efficient Quaternion Conformer GAN for High-Fidelity Speech Enhancement

> 📄 **Interspeech 2026 — Long Paper Track** · 

Official implementation of **QC-GAN**, a parameter-efficient speech-enhancement
framework that combines a **Quaternion Conformer** generator with
**MetricGAN**-based training.

By encoding the magnitude and phase of the STFT with Hamilton's quaternion
algebra, QC-GAN reuses four real-valued sub-matrices across all components
through the *Hamilton product*. This structured weight sharing cuts the number
of layer parameters by roughly 4× while preserving the interdependency between
magnitude and phase — an inductive bias that is particularly valuable in the
ultra-compact regime.

On **VoiceBank+DEMAND**, QC-GAN reaches a **PESQ of 3.48 with only 0.89M
parameters** (comparable to state-of-the-art models at less than half their
size), and a **35K-parameter variant reaches a PESQ of 3.23**, surpassing
existing lightweight methods. Evaluation on the DNS-Challenge 3 blind test set
further confirms generalization to real-world conditions.

> **Authors:** Shogo Yamauchi, Hideaki Tamori, Makoto Sakai, Yosuke Yamano (The Asahi Shimbun Company),
> Tohru Nitta (Tokyo Woman's Christian University)

---

## Highlights

- **First application of Quaternion Neural Networks to single-channel speech enhancement**, including a fully quaternion **Two-Stage Quaternion Conformer (TSQ-Conformer)** bottleneck.
- **Parameter efficiency:** PESQ 3.48 @ 0.89M params (Base) and PESQ 3.23 @ 35K params (Tiny).
- **MetricGAN training:** a metric discriminator approximates PESQ to directly optimize perceptual quality.
- **Better phase preservation:** quaternion layers reduce group-delay error by ~9% versus a parameter-matched real-valued network.

## Architecture

![QC-GAN architecture](assets/model.png)

The generator follows a CMGAN-style design reformulated in the quaternion domain:

1. **Quaternion feature extraction** — the noisy STFT is mapped to a 4-channel quaternion input
   `[Δlog|Y|, log|Y|, Re(Y)/|Y|, Im(Y)/|Y|]` (real, i, j, k), jointly encoding spectral dynamics, the static magnitude envelope, and the (cos θ, sin θ) phase.
2. **Encoder** — a Quaternion Gated (QG) Dilated DenseNet (dilations 1, 2, 4, 8) with quaternion batch normalization, followed by frequency downsampling (F → F/2).
3. **Bottleneck** — a Two-Stage Quaternion Conformer that applies quaternion multi-head self-attention along the time axis and then the frequency axis, wrapped in a residual connection.
4. **Dual-branch decoder** — a *mask* branch estimating a magnitude mask and a *complex* branch estimating a complex residual; both upsample the frequency dimension with quaternion sub-pixel convolution (F/2 → F) before reconstructing the enhanced complex spectrogram.
5. **Metric discriminator** — a real-valued discriminator trained to approximate the normalized PESQ score.

## Repository structure

```
QC-GAN/
├── train.py                  # Distributed (DDP) training entry point
├── inference.py              # Batch evaluation and single-file enhancement
├── measure.py                # Parameter and (real / quaternion) MAC counter
├── metrics.py                # PESQ / composite metrics (CSIG, CBAK, COVL, SSNR)
├── dataloder.py              # VoiceBank+DEMAND dataset and dataloaders
├── utils.py                  # STFT helpers, quaternion features, TensorBoard logging
├── models/
│   ├── generator.py          # QuaternionGenerator (encoder, bottleneck, dual decoder)
│   ├── conformer.py          # Two-Stage Quaternion Conformer
│   ├── discriminator.py      # Metric discriminator + batch PESQ
│   └── loss.py               # PESQ loss and learnable sigmoid
├── core_qnn/                 # Quaternion layer library (see core_qnn/README.md)
│   ├── quaternion_layers.py
│   ├── quaternion_ops.py
│   └── quaternion_attention.py
├── configs/
│   ├── QC-GAN-800k.yaml      # Base model (~0.89M params)
│   └── QC-GAN-35k.yaml       # Tiny model (35K params)
├── checkpoints/
│   ├── QC-GAN-35k/best.pt    # Pretrained Tiny model  (PESQ 3.24)
│   └── QC-GAN-800k/best.pt   # Pretrained Base model  (PESQ 3.49)
└── assets/model.png
```

## Installation

```bash
git clone https://github.com/asahi-research/QC-GAN.git
cd QC-GAN

# (recommended) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# Cython must be installed before pesq
pip install Cython
pip install -r requirements.txt
```

**Verified environment.** The code was verified end-to-end against:

| Component   | Version                                    |
| ----------- | ------------------------------------------ |
| OS          | Linux                                      |
| Python      | 3.13 (compatible with 3.10–3.13)           |
| PyTorch     | 2.10.0 + CUDA 12.6 (requires **>= 2.2**)   |
| torchaudio  | 2.10.0                                     |
| GPU         | NVIDIA, CUDA 12.6 (paper used A100 80GB)   |

- **Training requires at least one NVIDIA GPU** — it uses `DistributedDataParallel` with the NCCL backend (one process per GPU). There is no CPU training path.
- **Inference** runs on a single GPU or on CPU (`--device cpu`).
- For a different CUDA toolkit, install the matching `torch` / `torchaudio` build from
  <https://pytorch.org/get-started/locally/>.

## Dataset preparation

Experiments use the 16 kHz [VoiceBank+DEMAND](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k)
dataset. Place (or symlink) it under `./data/` so the layout matches the paths
in the config files:

```
data/
└── VoiceBank-DEMAND-16k/
    ├── clean_trainset_28spk_wav/
    ├── noisy_trainset_28spk_wav/
    ├── clean_testset_wav/
    └── noisy_testset_wav/
```

To use a different location, edit the `data:` paths in the YAML configs (training)
and pass `--test_dir` (inference).

## Pretrained models

Two pretrained generators are provided in `checkpoints/`:

| Checkpoint            | Config             | Params  | 
| --------------------- | ------------------ | ------- | 
| `QC-GAN-35k/best.pt`  | `QC-GAN-35k.yaml`  | 35,341  | 
| `QC-GAN-800k/best.pt` | `QC-GAN-800k.yaml` | 888,390 | 

Each checkpoint must be paired with the config it was trained with.

## Inference

**Enhance a single file:**

```bash
python inference.py \
    --wav_file path/to/noisy.wav \
    --checkpoint checkpoints/QC-GAN-800k/best.pt \
    --config configs/QC-GAN-800k.yaml \
    --output_dir ./enhanced
```

**Evaluate on the test set** (the directory must contain `clean_testset_wav/`
and `noisy_testset_wav/`), reporting PESQ, STOI/ESTOI, SI-SDR, SSNR, CSIG/CBAK/COVL
and the real-time factor (RTF):

```bash
python inference.py \
    --checkpoint checkpoints/QC-GAN-800k/best.pt \
    --config configs/QC-GAN-800k.yaml \
    --test_dir ./data/VoiceBank-DEMAND-16k \
    --output_dir ./inference_results
```

The default STFT settings (`--n_fft 400 --hop 100`, Hann window) already match
the training configuration. Per-file and summary metrics are written as CSV
files under `--output_dir`. Use `--device cpu` to force CPU inference.

## Training

Training uses PyTorch `DistributedDataParallel` and is launched with
`torch.multiprocessing.spawn` (one process per GPU):

```bash
# Base model on GPUs 0-3
python train.py \
    --config configs/QC-GAN-800k.yaml \
    --gpus "0,1,2,3"

# Tiny model on a single GPU
python train.py \
    --config configs/QC-GAN-35k.yaml \
    --gpus "0"
```

Useful options:

- `--gpus "0,1,2,3"` — comma-separated GPU ids (defaults to all visible GPUs).
- `--resume path/to/best.pt` — resume from a checkpoint.
- `--main-rank N` — rank used for validation, logging, and checkpointing.

Outputs (best/periodic checkpoints and TensorBoard logs) are written to the
`checkpoint.output_dir` set in the config. Monitor training with:

```bash
tensorboard --logdir <output_dir>/tensorboard
```

## Measuring parameters and MACs

`measure.py` reports the parameter count and an analytical real-valued / quaternion
MAC breakdown (1 quaternion MAC = 16 real MACs), plus a `FlopCounterMode`
cross-check that includes the attention matmuls:

```bash
python measure.py
```

By default it analyzes the Tiny config; edit the `cfg` variable at the top of
the script to profile a different configuration.

## Results

### VoiceBank+DEMAND — comparison with state-of-the-art

| Model            | Params (M) | PESQ | STOI | CSIG | CBAK | COVL |
| ---------------- | ---------- | ---- | ---- | ---- | ---- | ---- |
| Noisy            | –          | 1.97 | 0.91 | 3.35 | 2.44 | 2.63 |
| CMGAN            | 1.83       | 3.41 | 0.96 | 4.63 | 3.94 | 4.12 |
| MP-SENet         | 2.05       | 3.50 | 0.96 | 4.73 | 3.95 | 4.22 |
| SE-Mamba         | 2.26       | 3.55 | 0.96 | 4.77 | 3.95 | 4.26 |
| **QC-GAN (Base)**| **0.89**   | 3.48 | 0.95 | 4.60 | 3.65 | 4.10 |

### VoiceBank+DEMAND — ultra-compact regime

| Model             | Params (K) | MACs (G)        | PESQ | STOI |
| ----------------- | ---------- | --------------- | ---- | ---- |
| RNNoise           | 60         | 0.04            | 2.33 | 0.92 |
| LiSenNet          | 37         | 0.06            | 3.07 | 0.94 |
| LSENet            | 39         | 0.24            | 3.12 | 0.95 |
| **QC-GAN (Tiny)** | **35**     | 3.75 (0.22 qMAC)| 3.23 | 0.94 |

### DNS-Challenge 3 (blind test set, DNSMOS)

| Model             | Params | OVRL | SIG  | BAK  | P808 MOS |
| ----------------- | ------ | ---- | ---- | ---- | -------- |
| NSNet2            | 2.7M   | 2.31 | 2.89 | 2.85 | 3.01     |
| DCCRN             | 3.7M   | 2.54 | 2.98 | 3.43 | 3.26     |
| CMGAN             | 1.83M  | 2.66 | 3.08 | 3.59 | 3.12     |
| **QC-GAN (Tiny)** | 35K    | 2.56 | 2.95 | 3.54 | 3.23     |
| **QC-GAN (Base)** | 0.89M  | 2.73 | 3.07 | 3.79 | 3.37     |

MACs are real-valued; for QC-GAN the value in parentheses is the quaternion-MAC
count of the parametrized layers (1 qMAC = 16 real MACs).

## Citation

This work is published in the **Interspeech 2026 Long Paper Track**
([paper PDF](QC-GAN_Interspeech2026.pdf)). If you find it useful, please cite:

```bibtex
@inproceedings{yamauchi2026qcgan,
  title     = {QC-GAN: A Parameter-Efficient Quaternion Conformer GAN for High-Fidelity Speech Enhancement},
  author    = {Yamauchi, Shogo and Tamori, Hideaki and Sakai, Makoto and Yamano, Yosuke and Nitta, Tohru},
  booktitle = {Proc. Interspeech 2026 (Long Paper Track)},
  year      = {2026}
}
```

## Acknowledgements

- The overall MetricGAN / dual-decoder design is inspired by [CMGAN](https://github.com/ruizhecao96/CMGAN) and MP-SENet.
- The quaternion layers in `core_qnn/` build on the quaternion neural-network formulation of Parcollet et al. and the Quaternion Transformer of Tay et al.
