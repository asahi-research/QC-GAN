"""
Inference script for speech enhancement with quaternion-based models.
Supports batch evaluation and single file processing.
"""

import os
import argparse
import time
from pathlib import Path

# CPU threading controls (set before importing torch)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import torch
import torchaudio
import numpy as np
import soundfile as sf
import pandas as pd
import yaml
from tqdm import tqdm
from pesq import pesq
from pystoi import stoi
from torch.utils.data import Dataset, DataLoader

from models.generator import QuaternionGenerator
from utils import compute_quaternion_features, power_compress, power_uncompress
from metrics import composite


class TestDataset(Dataset):
    """Dataset for batch processing test files"""
    def __init__(self, noisy_dir, clean_dir, n_fft=400, hop=100, window_type='hann'):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.n_fft = n_fft
        self.hop = hop
        self.window_type = window_type

        # Create window based on window_type
        if window_type == 'hann':
            self.window = torch.hann_window(n_fft)
        elif window_type == 'hamming':
            self.window = torch.hamming_window(n_fft)
        elif window_type == 'blackman':
            self.window = torch.blackman_window(n_fft)
        elif window_type == 'bartlett':
            self.window = torch.bartlett_window(n_fft)
        else:
            raise ValueError(f"Unsupported window type: {window_type}")

        # Get list of files
        self.files = sorted([f for f in os.listdir(noisy_dir) if f.endswith('.wav')])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        noisy_path = os.path.join(self.noisy_dir, filename)
        clean_path = os.path.join(self.clean_dir, filename)

        # Load audio
        noisy_wav, sr = torchaudio.load(noisy_path)
        clean_wav, _ = torchaudio.load(clean_path)
        noisy_wav = noisy_wav.squeeze()
        clean_wav = clean_wav.squeeze()

        # Store original for metrics (BEFORE normalization)
        noisy_original = noisy_wav.clone()
        original_length = len(noisy_wav)

        # RMS normalization (same as train.py / CMGAN style)
        c = torch.sqrt(torch.tensor(noisy_wav.size(-1)) / (torch.sum(noisy_wav ** 2.0) + 1e-8))
        noisy_wav_norm = noisy_wav * c

        # Compute noisy STFT
        noisy_stft = torch.stft(noisy_wav_norm, self.n_fft, self.hop, window=self.window,
                                onesided=True, return_complex=True)  # [F, T]

        # Power compress (same as train.py)
        noisy_stacked = torch.stack([noisy_stft.real, noisy_stft.imag], dim=-1)  # [F, T, 2]
        noisy_compressed = power_compress(noisy_stacked)  # [2, F, T]

        # Compute compressed magnitude and phase for model input
        noisy_real_comp = noisy_compressed[0]  # [F, T]
        noisy_imag_comp = noisy_compressed[1]  # [F, T]
        noisy_mag_compressed = torch.sqrt(noisy_real_comp ** 2 + noisy_imag_comp ** 2)  # [F, T]
        noisy_phase = torch.angle(noisy_stft)  # [F, T] - use original phase

        # Compute quaternion features from original STFT (same as train.py)
        features_4ch = compute_quaternion_features(noisy_stft)  # [4, T, F]

        return {
            'features': features_4ch,  # [4, T, F]
            'noisy_mag_compressed': noisy_mag_compressed,  # [F, T]
            'noisy_phase': noisy_phase,  # [F, T]
            'noisy_original': noisy_original,  # Original noisy for RMS reference
            'noisy_wav': noisy_wav,
            'clean_wav': clean_wav,
            'norm_factor': c,  # RMS normalization factor
            'original_length': original_length,
            'filename': filename,
            'sr': sr
        }


def collate_fn(batch):
    """Custom collate function for handling variable length sequences"""
    # Find max time dimension
    max_time = max([item['features'].shape[1] for item in batch])
    max_length = max([item['original_length'] for item in batch])

    # Pad features to same time dimension
    padded_features = []
    for item in batch:
        features = item['features']  # [4, T, F]
        pad_amount = max_time - features.shape[1]
        if pad_amount > 0:
            padded = torch.nn.functional.pad(features, (0, 0, 0, pad_amount), 'constant', 0)
        else:
            padded = features
        padded_features.append(padded)

    features_batch = torch.stack(padded_features)  # [B, 4, T, F]

    # Pad noisy mag compressed and phase to same dimensions
    padded_mag = []
    padded_phase = []
    for item in batch:
        mag = item['noisy_mag_compressed']  # [F, T]
        phase = item['noisy_phase']  # [F, T]
        pad_time = max_time - mag.shape[1]
        if pad_time > 0:
            mag = torch.nn.functional.pad(mag, (0, pad_time), 'constant', 0)
            phase = torch.nn.functional.pad(phase, (0, pad_time), 'constant', 0)
        padded_mag.append(mag)
        padded_phase.append(phase)

    mag_batch = torch.stack(padded_mag)  # [B, F, T]
    phase_batch = torch.stack(padded_phase)  # [B, F, T]

    # Pad audio to same length
    padded_noisy = []
    padded_noisy_orig = []
    padded_clean = []
    for item in batch:
        noisy = item['noisy_wav']
        noisy_orig = item['noisy_original']
        clean = item['clean_wav']
        pad_amount = max_length - len(noisy)
        if pad_amount > 0:
            noisy = torch.nn.functional.pad(noisy, (0, pad_amount), 'constant', 0)
            noisy_orig = torch.nn.functional.pad(noisy_orig, (0, pad_amount), 'constant', 0)
            clean = torch.nn.functional.pad(clean, (0, pad_amount), 'constant', 0)
        padded_noisy.append(noisy)
        padded_noisy_orig.append(noisy_orig)
        padded_clean.append(clean)

    noisy_batch = torch.stack(padded_noisy)
    noisy_orig_batch = torch.stack(padded_noisy_orig)
    clean_batch = torch.stack(padded_clean)

    # Collect other items
    norm_factors = torch.tensor([item['norm_factor'] for item in batch])
    original_lengths = [item['original_length'] for item in batch]
    filenames = [item['filename'] for item in batch]
    srs = [item['sr'] for item in batch]

    return {
        'features': features_batch,
        'noisy_mag_compressed': mag_batch,
        'noisy_phase': phase_batch,
        'noisy_wav': noisy_batch,
        'noisy_original': noisy_orig_batch,
        'clean_wav': clean_batch,
        'norm_factors': norm_factors,
        'original_lengths': original_lengths,
        'filenames': filenames,
        'srs': srs
    }


def calculate_sisdr(reference, estimate):
    """Calculate SI-SDR"""
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)

    alpha = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-10)
    scaled_reference = alpha * reference

    sisdr_num = np.sum(scaled_reference ** 2)
    sisdr_den = np.sum((scaled_reference - estimate) ** 2)
    sisdr = 10 * np.log10(sisdr_num / (sisdr_den + 1e-10))

    return sisdr


def calculate_ssnr(clean, enhanced, frame_len=512, hop_len=256):
    """Calculate Segmental SNR (SSNR)"""
    min_len = min(len(clean), len(enhanced))
    clean = clean[:min_len]
    enhanced = enhanced[:min_len]

    num_frames = (min_len - frame_len) // hop_len + 1
    ssnr_sum = 0.0
    valid_frames = 0

    for i in range(num_frames):
        start = i * hop_len
        end = start + frame_len
        clean_frame = clean[start:end]
        enhanced_frame = enhanced[start:end]

        clean_energy = np.sum(clean_frame ** 2)
        noise_energy = np.sum((clean_frame - enhanced_frame) ** 2)

        if clean_energy > 1e-10 and noise_energy > 1e-10:
            frame_snr = 10 * np.log10(clean_energy / noise_energy)
            # Clip to [-10, 35] dB range (standard practice)
            frame_snr = np.clip(frame_snr, -10, 35)
            ssnr_sum += frame_snr
            valid_frames += 1

    if valid_frames > 0:
        return ssnr_sum / valid_frames
    else:
        return 0.0


def evaluate_metrics(clean_wav, enhanced_wav, noisy_wav, sr=16000, use_rms_match=True):
    """
    Calculate all evaluation metrics

    Args:
        clean_wav: Clean reference signal
        enhanced_wav: Enhanced signal
        noisy_wav: Noisy signal
        sr: Sample rate
        use_rms_match: If True, match RMS to clean before PESQ
    """
    metrics = {}

    # Ensure same length
    min_len = min(len(clean_wav), len(enhanced_wav), len(noisy_wav))
    clean_wav = clean_wav[:min_len]
    enhanced_wav = enhanced_wav[:min_len]
    noisy_wav = noisy_wav[:min_len]

    if use_rms_match:
        # Match RMS to clean signal for fair evaluation
        rms_clean = np.sqrt(np.mean(clean_wav**2) + 1e-10)
        rms_enhanced = np.sqrt(np.mean(enhanced_wav**2) + 1e-10)

        # Scale to match clean RMS
        enhanced_matched = enhanced_wav * (rms_clean / rms_enhanced)

        # Clip to prevent overflow
        enhanced_matched = np.clip(enhanced_matched, -1.0, 1.0)
    else:
        enhanced_matched = enhanced_wav

    try:
        # PESQ (using pesq library)
        metrics['pesq'] = pesq(sr, clean_wav, enhanced_matched, 'wb')
    except Exception as e:
        print(f"PESQ calculation failed: {e}")
        metrics['pesq'] = None

    try:
        # STOI
        metrics['stoi'] = stoi(clean_wav, enhanced_wav, sr, extended=False)
        # ESTOI
        metrics['estoi'] = stoi(clean_wav, enhanced_wav, sr, extended=True)
    except Exception as e:
        print(f"STOI calculation failed: {e}")
        metrics['stoi'] = None
        metrics['estoi'] = None

    # SI-SDR
    metrics['sisdr'] = calculate_sisdr(clean_wav, enhanced_wav)

    # SSNR
    metrics['ssnr'] = calculate_ssnr(clean_wav, enhanced_wav)

    # Composite metrics from metrics.py (CSIG, CBAK, COVL)
    try:
        _, _, csig, cbak, covl = composite(clean_wav, enhanced_matched, sr)
        metrics['csig'] = csig
        metrics['cbak'] = cbak
        metrics['covl'] = covl
    except Exception as e:
        print(f"Composite metrics calculation failed: {e}")
        metrics['csig'] = None
        metrics['cbak'] = None
        metrics['covl'] = None

    return metrics


def load_checkpoint(model, checkpoint_path, device):
    """Load model checkpoint"""
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if 'generator_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['generator_state_dict'])
    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'generator' in checkpoint:
        model.load_state_dict(checkpoint['generator'])
    else:
        model.load_state_dict(checkpoint)

    print("Checkpoint loaded successfully!")
    return model


def load_checkpoint_from_dir(checkpoint_dir):
    """Automatically load checkpoint and config from a directory"""
    checkpoint_dir = Path(checkpoint_dir)

    # Check if directory exists
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    # Find config file - prioritize specific configs
    config_candidates = []

    # First check for rank-specific temp configs (these are model-only configs)
    temp_configs = sorted(checkpoint_dir.glob('temp_model_config_rank*.yaml'))
    config_candidates.extend(temp_configs)

    # Then check for general temp config
    if (checkpoint_dir / 'temp_model_config.yaml').exists():
        config_candidates.append(checkpoint_dir / 'temp_model_config.yaml')

    # Finally check for main config (full training config)
    if (checkpoint_dir / 'config.yaml').exists():
        config_candidates.append(checkpoint_dir / 'config.yaml')

    config_path = None
    for candidate in config_candidates:
        if candidate.exists():
            config_path = candidate
            print(f"Found config: {config_path}")
            break

    if not config_path:
        # List available files for debugging
        print(f"Files in {checkpoint_dir}:")
        for f in checkpoint_dir.iterdir():
            print(f"  - {f.name}")
        raise FileNotFoundError(f"No config file found in {checkpoint_dir}")

    # Find checkpoint file
    checkpoint_candidates = [
        checkpoint_dir / 'best_model.pt',
        checkpoint_dir / 'latest.pt'
    ]

    # Also check for epoch-specific checkpoints
    epoch_checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
    if epoch_checkpoints:
        # Sort by epoch number and get the latest
        epoch_checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
        checkpoint_candidates.append(epoch_checkpoints[-1])

    checkpoint_path = None
    for candidate in checkpoint_candidates:
        if candidate.exists():
            checkpoint_path = candidate
            break

    if not checkpoint_path:
        raise FileNotFoundError(f"No checkpoint file found in {checkpoint_dir}")

    return str(config_path), str(checkpoint_path)


def process_single_checkpoint(checkpoint_name, config_path, checkpoint_path,
                             test_dir, output_base_dir, args, device):
    """Process a single checkpoint and return metrics summary"""

    # Create structured output directories
    output_base = Path(output_base_dir) / checkpoint_name
    wave_dir = output_base / 'wave'
    csv_dir = output_base / 'csv'

    if not args.skip_audio_save:
        wave_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Processing: {checkpoint_name}")
    print(f"Output: {output_base}")
    print(f"{'='*60}")

    # Load model - check model type from config
    print("Loading model...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    model_name = config.get('model', {}).get('name', 'QuaternionGenerator')

    model = QuaternionGenerator(config_path)

    model = model.to(device)
    model = load_checkpoint(model, checkpoint_path, device)
    model.eval()

    # Setup test directories
    clean_test_dir = os.path.join(test_dir, 'clean_testset_wav')
    noisy_test_dir = os.path.join(test_dir, 'noisy_testset_wav')

    if not os.path.exists(clean_test_dir) or not os.path.exists(noisy_test_dir):
        print(f"Test directories not found for {checkpoint_name}")
        return None

    # Create dataset and dataloader
    test_dataset = TestDataset(noisy_test_dir, clean_test_dir, args.n_fft, args.hop, args.window_type)

    # Limit files if specified
    if args.max_files:
        test_dataset.files = test_dataset.files[:args.max_files]

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == 'cuda' else False
    )

    print(f"Processing {len(test_dataset)} test files...")

    # Store all metrics
    all_metrics = []

    # RTF tracking
    total_inference_time = 0
    total_audio_duration = 0

    # Create window
    if args.window_type == 'hann':
        window = torch.hann_window(args.n_fft).to(device)
    elif args.window_type == 'hamming':
        window = torch.hamming_window(args.n_fft).to(device)
    elif args.window_type == 'blackman':
        window = torch.blackman_window(args.n_fft).to(device)
    elif args.window_type == 'bartlett':
        window = torch.bartlett_window(args.n_fft).to(device)

    # Process batches
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Processing {checkpoint_name}"):
            # Move features to device
            features = batch['features'].to(device)
            noisy_mag_compressed = batch['noisy_mag_compressed'].to(device).unsqueeze(1)  # [B, 1, F, T]
            noisy_phase = batch['noisy_phase'].to(device).unsqueeze(1)  # [B, 1, F, T]
            norm_factors = batch['norm_factors'].to(device)

            # Measure inference time (including iSTFT for fair comparison with DCCRN)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.time()

            # Run model (same as train.py)
            est_real, est_imag = model(features, noisy_mag_compressed, noisy_phase)
            # est_real, est_imag: [B, 1, F, T] (compressed domain)

            # Power uncompress for ISTFT (same as train.py)
            est_real_uncomp, est_imag_uncomp = power_uncompress(
                est_real.squeeze(1), est_imag.squeeze(1)
            )  # [B, F, T] each

            # ISTFT to get estimated audio
            est_spec = torch.complex(est_real_uncomp, est_imag_uncomp)  # [B, F, T]

            # Perform iSTFT for all items in batch (included in inference time)
            enhanced_wavs_batch = []
            for i in range(est_spec.shape[0]):
                enhanced_wav_i = torch.istft(est_spec[i], args.n_fft, args.hop, window=window,
                                            onesided=True, length=batch['original_lengths'][i])
                # Denormalize (same as train.py)
                enhanced_wav_i = enhanced_wav_i / norm_factors[i]
                enhanced_wavs_batch.append(enhanced_wav_i)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            inference_time = time.time() - start_time

            # Update RTF tracking for batch
            batch_size = features.shape[0]
            for i in range(batch_size):
                audio_duration = batch['original_lengths'][i] / batch['srs'][i]
                total_audio_duration += audio_duration
            total_inference_time += inference_time

            # Process each item in batch
            for i in range(batch_size):
                # Get individual items
                original_length = batch['original_lengths'][i]
                norm_factor = batch['norm_factors'][i].item()
                filename = batch['filenames'][i]
                sr = batch['srs'][i]

                # Get waveform (already computed during inference time measurement)
                enhanced_wav = enhanced_wavs_batch[i].cpu()
                enhanced_wav_np = enhanced_wav.numpy()

                # Get original audio for metrics
                clean_wav = batch['clean_wav'][i][:original_length].numpy()
                noisy_wav = batch['noisy_wav'][i][:original_length].numpy()
                noisy_original = batch['noisy_original'][i][:original_length].numpy()

                # Optional volume adjustment
                if args.volume_restore != 'none':
                    if args.volume_restore == 'rms_clean':
                        rms_clean = np.sqrt(np.mean(clean_wav**2) + 1e-10)
                        rms_enhanced = np.sqrt(np.mean(enhanced_wav_np**2) + 1e-10)
                        enhanced_wav_np = enhanced_wav_np * (rms_clean / rms_enhanced)
                    elif args.volume_restore == 'rms_noisy':
                        rms_noisy = np.sqrt(np.mean(noisy_original**2) + 1e-10)
                        rms_enhanced = np.sqrt(np.mean(enhanced_wav_np**2) + 1e-10)
                        enhanced_wav_np = enhanced_wav_np * (rms_noisy / rms_enhanced)
                    elif args.volume_restore == 'peak':
                        peak_noisy = np.abs(noisy_original).max()
                        peak_enhanced = np.abs(enhanced_wav_np).max() + 1e-10
                        enhanced_wav_np = enhanced_wav_np * (peak_noisy / peak_enhanced)

                # Clip to prevent overflow
                enhanced_wav_np = np.clip(enhanced_wav_np, -1.0, 1.0)

                # Calculate metrics
                metrics = evaluate_metrics(clean_wav, enhanced_wav_np, noisy_original, sr, use_rms_match=True)
                metrics['filename'] = filename
                all_metrics.append(metrics)

                # Save enhanced audio
                if not args.skip_audio_save:
                    output_path = wave_dir / filename
                    sf.write(str(output_path), enhanced_wav_np, sr)

    # Calculate RTF
    rtf = total_inference_time / total_audio_duration if total_audio_duration > 0 else float('inf')

    # Convert metrics to DataFrame
    df = pd.DataFrame(all_metrics)

    # Calculate summary
    metric_names = ['pesq', 'stoi', 'estoi', 'sisdr', 'ssnr', 'csig', 'cbak', 'covl']

    summary_data = {
        'checkpoint': checkpoint_name,
        'num_files': len(all_metrics),
        'rtf': rtf,
        'total_inference_time': total_inference_time,
        'total_audio_duration': total_audio_duration
    }

    for metric_key in metric_names:
        if metric_key in df.columns:
            valid_values = df[metric_key].dropna()
            if len(valid_values) > 0:
                summary_data[f'{metric_key}_mean'] = valid_values.mean()
                summary_data[f'{metric_key}_std'] = valid_values.std()

    # Save metrics
    if args.save_metrics:
        # Save individual metrics
        individual_csv = csv_dir / 'metrics_per_file.csv'
        df.to_csv(individual_csv, index=False)

        # Save summary
        summary_df = pd.DataFrame([summary_data])
        summary_csv = csv_dir / 'summary.csv'
        summary_df.to_csv(summary_csv, index=False)

        print(f"\nResults for {checkpoint_name}:")
        print(f"  PESQ: {summary_data.get('pesq_mean', 0):.3f} ± {summary_data.get('pesq_std', 0):.3f}")
        print(f"  STOI: {summary_data.get('stoi_mean', 0):.3f} ± {summary_data.get('stoi_std', 0):.3f}")
        print(f"  ESTOI: {summary_data.get('estoi_mean', 0):.3f} ± {summary_data.get('estoi_std', 0):.3f}")
        print(f"  SI-SDR: {summary_data.get('sisdr_mean', 0):.3f} ± {summary_data.get('sisdr_std', 0):.3f}")
        print(f"  SSNR: {summary_data.get('ssnr_mean', 0):.3f} ± {summary_data.get('ssnr_std', 0):.3f}")
        print(f"  CSIG: {summary_data.get('csig_mean', 0):.3f} ± {summary_data.get('csig_std', 0):.3f}")
        print(f"  CBAK: {summary_data.get('cbak_mean', 0):.3f} ± {summary_data.get('cbak_std', 0):.3f}")
        print(f"  COVL: {summary_data.get('covl_mean', 0):.3f} ± {summary_data.get('covl_std', 0):.3f}")
        print(f"  RTF: {rtf:.4f} (Processing time: {total_inference_time:.2f}s / Audio duration: {total_audio_duration:.2f}s)")
        if rtf < 1.0:
            print(f"  -> Real-time capable ({1.0/rtf:.1f}x faster than real-time)")

    return summary_data


def process_single_wav_file(args, device):
    """Process a single WAV file for inference"""

    # Check if wav file exists
    if not os.path.exists(args.wav_file):
        print(f"Error: WAV file not found: {args.wav_file}")
        return

    # Load checkpoint
    if args.checkpoint_dir:
        config_path, checkpoint_path = load_checkpoint_from_dir(args.checkpoint_dir)
        checkpoint_name = Path(args.checkpoint_dir).name
    elif args.checkpoint and args.config:
        config_path = args.config
        checkpoint_path = args.checkpoint
        checkpoint_name = Path(checkpoint_path).stem
    else:
        print("Error: Please specify either --checkpoint-dir or both --checkpoint and --config")
        return

    print(f"\nProcessing single file: {args.wav_file}")
    print(f"Using checkpoint: {checkpoint_name}")

    # Load model - check model type from config
    print("Loading model...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    model_name = config.get('model', {}).get('name', 'QuaternionGenerator')

    model = QuaternionGenerator(config_path)

    model = model.to(device)
    model = load_checkpoint(model, checkpoint_path, device)
    model.eval()

    # Load audio
    noisy_wav, sr = torchaudio.load(args.wav_file)
    noisy_wav = noisy_wav.squeeze()

    # Store original for volume restoration
    noisy_original = noisy_wav.clone()
    original_length = len(noisy_wav)

    # RMS normalization (same as train.py / CMGAN style)
    c = torch.sqrt(torch.tensor(noisy_wav.size(-1)) / (torch.sum(noisy_wav ** 2.0) + 1e-8))
    noisy_wav_norm = noisy_wav * c

    # Create window
    if args.window_type == 'hann':
        window = torch.hann_window(args.n_fft)
    elif args.window_type == 'hamming':
        window = torch.hamming_window(args.n_fft)
    elif args.window_type == 'blackman':
        window = torch.blackman_window(args.n_fft)
    elif args.window_type == 'bartlett':
        window = torch.bartlett_window(args.n_fft)

    # Compute noisy STFT
    noisy_stft = torch.stft(noisy_wav_norm, args.n_fft, args.hop, window=window,
                            onesided=True, return_complex=True)  # [F, T]

    # Power compress (same as train.py)
    noisy_stacked = torch.stack([noisy_stft.real, noisy_stft.imag], dim=-1)  # [F, T, 2]
    noisy_compressed = power_compress(noisy_stacked)  # [2, F, T]

    # Compute compressed magnitude and phase for model input
    noisy_real_comp = noisy_compressed[0]  # [F, T]
    noisy_imag_comp = noisy_compressed[1]  # [F, T]
    noisy_mag_compressed = torch.sqrt(noisy_real_comp ** 2 + noisy_imag_comp ** 2)  # [F, T]
    noisy_phase = torch.angle(noisy_stft)  # [F, T] - use original phase

    # Compute quaternion features from original STFT (same as train.py)
    features_4ch = compute_quaternion_features(noisy_stft)  # [4, T, F]

    # Add batch dimension and move to device
    features_4ch = features_4ch.unsqueeze(0).to(device)  # [1, 4, T, F]
    noisy_mag_compressed = noisy_mag_compressed.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, F, T]
    noisy_phase = noisy_phase.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, F, T]

    # Measure inference time (including iSTFT for fair comparison with DCCRN)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()

    # Run model (same as train.py)
    with torch.no_grad():
        est_real, est_imag = model(features_4ch, noisy_mag_compressed, noisy_phase)
        # est_real, est_imag: [1, 1, F, T] (compressed domain)

    # Power uncompress for ISTFT (same as train.py)
    est_real_uncomp, est_imag_uncomp = power_uncompress(
        est_real.squeeze(1), est_imag.squeeze(1)
    )  # [1, F, T] each

    # ISTFT to get estimated audio
    est_spec = torch.complex(est_real_uncomp, est_imag_uncomp)  # [1, F, T]

    # Convert to waveform (included in inference time)
    window = window.to(device)
    enhanced_wav = torch.istft(est_spec[0], args.n_fft, args.hop, window=window,
                              onesided=True, length=original_length)

    # Denormalize (same as train.py)
    enhanced_wav = enhanced_wav / c

    if device.type == 'cuda':
        torch.cuda.synchronize()
    inference_time = time.time() - start_time

    enhanced_wav = enhanced_wav.cpu().numpy()

    # Volume restoration
    if args.volume_restore == 'rms_noisy':
        rms_noisy = np.sqrt(np.mean(noisy_original.numpy()**2) + 1e-10)
        rms_enhanced = np.sqrt(np.mean(enhanced_wav**2) + 1e-10)
        enhanced_wav = enhanced_wav * (rms_noisy / rms_enhanced)
    elif args.volume_restore == 'peak':
        peak_noisy = np.abs(noisy_original.numpy()).max()
        peak_enhanced = np.abs(enhanced_wav).max() + 1e-10
        enhanced_wav = enhanced_wav * (peak_noisy / peak_enhanced)

    # Clip to prevent overflow
    enhanced_wav = np.clip(enhanced_wav, -1.0, 1.0)

    # Save enhanced audio
    input_path = Path(args.wav_file)
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_filename = f"enhanced_{input_path.stem}_{checkpoint_name}.wav"
        output_path = output_dir / output_filename
    else:
        output_filename = f"enhanced_{input_path.stem}_{checkpoint_name}.wav"
        output_path = input_path.parent / output_filename

    sf.write(str(output_path), enhanced_wav, sr)

    # Calculate RTF
    audio_duration = original_length / sr
    rtf = inference_time / audio_duration if audio_duration > 0 else float('inf')

    print(f"\n{'='*60}")
    print(f"Results:")
    print(f"{'='*60}")
    print(f"Input file: {args.wav_file}")
    print(f"Output file: {output_path}")
    print(f"Sample rate: {sr} Hz")
    print(f"Duration: {audio_duration:.2f} seconds")
    print(f"Processing time: {inference_time:.3f} seconds")
    print(f"RTF: {rtf:.4f}")
    if rtf < 1.0:
        print(f"-> Real-time capable ({1.0/rtf:.1f}x faster than real-time)")
    print(f"Volume restoration: {args.volume_restore}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Final inference with proper metrics')
    parser.add_argument('--checkpoints-dir', type=str,
                        help='Parent directory containing multiple checkpoint directories')
    parser.add_argument('--checkpoint-dir', type=str,
                        help='Path to single checkpoint directory (auto-loads config and weights)')
    parser.add_argument('--checkpoint', type=str,
                        help='Path to model checkpoint (use with --config)')
    parser.add_argument('--config', type=str,
                        help='Path to config file (use with --checkpoint)')
    parser.add_argument('--test_dir', type=str,
                        help='Path to test dataset directory (must contain clean_testset_wav and noisy_testset_wav)')
    parser.add_argument('--process-all', action='store_true',
                        help='Process all checkpoint directories in --checkpoints-dir')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='Base directory to save results')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for inference')
    parser.add_argument('--n_fft', type=int, default=400,
                        help='FFT window size')
    parser.add_argument('--hop', type=int, default=100,
                        help='Hop length')
    parser.add_argument('--window_type', type=str, default='hann',
                        choices=['hann', 'hamming', 'blackman', 'bartlett'],
                        help='Window function type (default: hann)')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of workers for data loading')
    parser.add_argument('--save_metrics', type=bool, default=True,
                        help='Save metrics to CSV files')
    parser.add_argument('--skip_audio_save', action='store_true',
                        help='Skip saving enhanced audio files')
    parser.add_argument('--max_files', type=int, default=None,
                        help='Process only first N files')
    parser.add_argument('--volume_restore', type=str, default='none',
                        choices=['none', 'rms_clean', 'rms_noisy', 'peak'],
                        help='Volume restoration method (default: none with fixed training)')
    parser.add_argument('--phase_invert', action='store_true',
                        help='Apply phase inversion fix for single file inference')
    parser.add_argument('--wav_file', type=str, default=None,
                        help='Path to single WAV file for inference')

    args = parser.parse_args()

    # Set CPU thread count
    torch.set_num_threads(4)

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Volume restoration method: {args.volume_restore}")

    # Process single WAV file if specified
    if args.wav_file:
        process_single_wav_file(args, device)
        return

    # Validate test_dir for batch processing
    if not args.test_dir:
        print("Error: --test_dir is required for batch evaluation")
        return

    # Process multiple checkpoints if specified
    if args.checkpoints_dir and args.process_all:
        checkpoints_parent = Path(args.checkpoints_dir)
        if not checkpoints_parent.exists():
            print(f"Checkpoints directory not found: {checkpoints_parent}")
            return

        # Find all checkpoint directories
        checkpoint_dirs = []
        for d in checkpoints_parent.iterdir():
            if d.is_dir():
                try:
                    config_path, checkpoint_path = load_checkpoint_from_dir(d)
                    checkpoint_dirs.append((d.name, config_path, checkpoint_path))
                except FileNotFoundError:
                    continue

        if not checkpoint_dirs:
            print(f"No valid checkpoint directories found in {checkpoints_parent}")
            return

        print(f"\nFound {len(checkpoint_dirs)} checkpoint directories to process:")
        for name, _, _ in checkpoint_dirs:
            print(f"  - {name}")

        # Process each checkpoint
        all_summaries = []
        for checkpoint_name, config_path, checkpoint_path in checkpoint_dirs:
            summary = process_single_checkpoint(
                checkpoint_name, config_path, checkpoint_path,
                args.test_dir, args.output_dir, args, device
            )
            if summary:
                all_summaries.append(summary)

        # Save comparison CSV
        if all_summaries:
            comparison_df = pd.DataFrame(all_summaries)
            comparison_path = Path(args.output_dir) / 'checkpoint_comparison.csv'
            comparison_df.to_csv(comparison_path, index=False)

            print("\n" + "="*80)
            print("CHECKPOINT COMPARISON")
            print("="*80)
            print(comparison_df.to_string(index=False))
            print(f"\nComparison saved to: {comparison_path}")

        return

    # Single checkpoint processing
    if args.checkpoint_dir:
        # Auto-load from checkpoint directory
        config_path, checkpoint_path = load_checkpoint_from_dir(args.checkpoint_dir)
        checkpoint_name = Path(args.checkpoint_dir).name
    elif args.checkpoint and args.config:
        # Use explicitly provided paths
        config_path = args.config
        checkpoint_path = args.checkpoint
        checkpoint_name = Path(checkpoint_path).stem
    else:
        print("Error: Please specify --checkpoint-dir or both --checkpoint and --config")
        return

    # Process single checkpoint
    process_single_checkpoint(
        checkpoint_name, config_path, checkpoint_path,
        args.test_dir, args.output_dir, args, device
    )


if __name__ == "__main__":
    main()
