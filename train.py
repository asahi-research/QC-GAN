
import os
import sys
import random
import argparse
import yaml
import logging

import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from pesq import pesq
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.generator import QuaternionGenerator
from models.discriminator import Discriminator, batch_pesq
from models.loss import pesq_loss
from dataloder import VoiceBankDemandDataset, ValidationDataset
from utils import compute_quaternion_features, power_compress, power_uncompress

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEED = 48


def set_seed(seed: int, rank: int = 0):
    """Set random seeds for reproducibility."""
    seed = int(seed) + int(rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path):
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def ddp_setup(rank, world_size):
    """Initialize distributed training"""
    import datetime
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "12357")
    # NCCL settings to improve stability (use TORCH_ prefix for newer PyTorch)
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"  # More stable synchronization
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"  # Better error handling
    init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(minutes=30)  # PyTorch-level timeout
    )
    torch.cuda.set_device(rank)


class Trainer:
    def __init__(self, config, config_path, train_loader, val_loader, gpu_id: int, main_rank: int = 0, resume_path: str = None):
        self.config = config
        self.config_path = config_path
        self.gpu_id = gpu_id
        self.main_rank = main_rank  # Rank for validation, logging, and checkpointing
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.resume_path = resume_path
        self.start_epoch = 0  # Will be updated if resuming

        # Audio settings
        audio_config = config.get('audio', {})
        self.n_fft = audio_config.get('n_fft', 512)
        self.hop = audio_config.get('hop_length', 256)
        self.sample_rate = audio_config.get('sample_rate', 16000)

        # Create window
        self.window = torch.hann_window(self.n_fft).to(gpu_id)

        # Training settings
        train_config = config.get('training', {})
        self.epochs = train_config.get('num_epochs', 100)
        self.lr_g = train_config.get('generator_lr', 0.0001)
        self.lr_d = train_config.get('discriminator_lr', 0.0002)
        self.grad_clip = train_config.get('grad_clip', 1.0)
        self.batch_size = train_config.get('batch_size', 8)

        # Loss weights (CMGAN style: [ri, mag, time, gan, pesq])
        loss_config = config.get('loss', {}).get('weights', {})
        self.loss_weights = {
            'ri': loss_config.get('complex_l1', 0.1),
            'mag': loss_config.get('mag', 0.9),
            'time': loss_config.get('time_l1', 0.2),  # L1 time domain loss
            'gan': loss_config.get('gan', 0.05),
            'pesq': loss_config.get('pesq', 0.5),  # PESQ loss
        }

        # Create Generator
        self.generator = QuaternionGenerator(config_path).to(gpu_id)

        # Create Discriminator
        self.discriminator = Discriminator(ndf=16).to(gpu_id)

        # Print model info
        if gpu_id == main_rank:
            g_params = sum(p.numel() for p in self.generator.parameters())
            d_params = sum(p.numel() for p in self.discriminator.parameters())
            logger.info(f"Generator parameters: {g_params:,}")
            logger.info(f"Discriminator parameters: {d_params:,}")

        # Optimizers
        self.optimizer_g = torch.optim.AdamW(
            self.generator.parameters(),
            lr=self.lr_g,
            betas=tuple(train_config.get('betas', [0.5, 0.999]))
        )
        self.optimizer_d = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=self.lr_d,
            betas=tuple(train_config.get('betas', [0.5, 0.999]))
        )

        # Schedulers
        scheduler_config = train_config.get('scheduler', {})
        decay_epoch = scheduler_config.get('decay_epoch', 30)

        self.scheduler_g = torch.optim.lr_scheduler.StepLR(
            self.optimizer_g, step_size=decay_epoch, gamma=0.5
        )
        self.scheduler_d = torch.optim.lr_scheduler.StepLR(
            self.optimizer_d, step_size=decay_epoch, gamma=0.5
        )

        # Wrap models for DDP
        # broadcast_buffers=False: Disable buffer sync (BatchNorm running stats)
        # This prevents NCCL timeouts during buffer broadcast
        # find_unused_parameters=True: Allow parameters not used in loss calculation
        # static_graph=True: Fix for parameters marked ready twice
        self.generator = DDP(self.generator, device_ids=[gpu_id], broadcast_buffers=False, find_unused_parameters=True, static_graph=True)
        self.discriminator = DDP(self.discriminator, device_ids=[gpu_id], broadcast_buffers=False, find_unused_parameters=True, static_graph=True)

        # Logging
        self.log_interval = config.get('logging', {}).get('log_interval', 100)

        # Checkpointing - organized folder structure
        checkpoint_config = config.get('checkpoint', {})
        self.output_dir = checkpoint_config.get('output_dir', './checkpoints')
        self.save_interval = checkpoint_config.get('save_interval', 10)

        # Create subdirectories: models/, tensorboard/
        self.model_dir = os.path.join(self.output_dir, 'models')
        self.tb_dir = os.path.join(self.output_dir, 'tensorboard')

        if gpu_id == main_rank:
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(self.model_dir, exist_ok=True)
            os.makedirs(self.tb_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self.tb_dir)
            logger.info(f"Output directory: {self.output_dir}")
            logger.info(f"Model checkpoints: {self.model_dir}")
            logger.info(f"TensorBoard logs: {self.tb_dir}")
        else:
            self.writer = None

        self.best_pesq = 0.0

        # Load checkpoint if resuming
        if self.resume_path is not None:
            self.load_checkpoint(self.resume_path)

    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint to resume training"""
        if self.gpu_id == self.main_rank:
            logger.info(f"Loading checkpoint: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{self.gpu_id}')

        # Load model states
        self.generator.module.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.module.load_state_dict(checkpoint['discriminator_state_dict'])

        # Load optimizer states
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])

        # Load training state
        self.start_epoch = checkpoint['epoch'] + 1  # Start from next epoch
        self.best_pesq = checkpoint.get('pesq', 0.0)

        if self.gpu_id == self.main_rank:
            logger.info(f"Resumed from epoch {checkpoint['epoch']+1}, best PESQ: {self.best_pesq:.4f}")

    def forward_generator_step(self, clean, noisy, generator=None):
        """Forward pass through generator with power compression (CMGAN style)

        Args:
            generator: Optional generator model. If None, uses self.generator.
                       Pass generator.module for validation to avoid DDP sync issues.
        """
        if generator is None:
            generator = self.generator

        # Normalization (same as CMGAN)
        c = torch.sqrt(noisy.size(-1) / torch.sum((noisy ** 2.0), dim=-1))
        noisy = noisy * c.unsqueeze(-1)
        clean = clean * c.unsqueeze(-1)

        # STFT
        noisy_spec = torch.stft(
            noisy, self.n_fft, self.hop,
            window=self.window,
            return_complex=True
        )  # [B, F, T]

        clean_spec = torch.stft(
            clean, self.n_fft, self.hop,
            window=self.window,
            return_complex=True
        )  # [B, F, T]

        # Power compress noisy spectrogram (CMGAN style)
        noisy_stacked = torch.stack([noisy_spec.real, noisy_spec.imag], dim=-1)  # [B, F, T, 2]
        noisy_compressed = power_compress(noisy_stacked)  # [2, B, F, T]
        noisy_compressed = noisy_compressed.permute(1, 0, 2, 3)  # [B, 2, F, T]

        # Power compress clean spectrogram for loss calculation
        clean_stacked = torch.stack([clean_spec.real, clean_spec.imag], dim=-1)  # [B, F, T, 2]
        clean_compressed = power_compress(clean_stacked)  # [2, B, F, T]
        clean_compressed = clean_compressed.permute(1, 0, 2, 3)  # [B, 2, F, T]

        # Extract compressed real/imag for loss
        clean_real = clean_compressed[:, 0:1, :, :]  # [B, 1, F, T]
        clean_imag = clean_compressed[:, 1:2, :, :]  # [B, 1, F, T]

        # Compute compressed magnitude and phase for generator input
        noisy_mag_compressed = torch.sqrt(
            noisy_compressed[:, 0:1, :, :] ** 2 + noisy_compressed[:, 1:2, :, :] ** 2
        )  # [B, 1, F, T]
        noisy_phase = torch.angle(noisy_spec).unsqueeze(1)  # [B, 1, F, T] (use original phase)

        # Clean magnitude (compressed) for discriminator
        clean_mag = torch.sqrt(clean_real ** 2 + clean_imag ** 2)  # [B, 1, F, T]

        # Compute quaternion features [B, 4, T, F]
        quat_features = compute_quaternion_features(noisy_spec)

        # Forward through generator (outputs compressed real/imag)
        est_real, est_imag = generator(quat_features, noisy_mag_compressed, noisy_phase)
        # est_real, est_imag: [B, 1, F, T] (compressed domain)

        est_mag = torch.sqrt(est_real ** 2 + est_imag ** 2)

        # Power uncompress for ISTFT
        est_real_uncomp, est_imag_uncomp = power_uncompress(
            est_real.squeeze(1), est_imag.squeeze(1)
        )  # [B, F, T] each

        # ISTFT to get estimated audio
        est_spec = torch.complex(est_real_uncomp, est_imag_uncomp)  # [B, F, T]
        est_audio = torch.istft(
            est_spec, self.n_fft, self.hop,
            window=self.window,
            length=noisy.size(-1)
        )

        # Denormalize
        est_audio = est_audio / c.unsqueeze(-1)
        clean_denorm = clean / c.unsqueeze(-1)

        return {
            'est_real': est_real,       # compressed domain (for loss)
            'est_imag': est_imag,       # compressed domain (for loss)
            'est_mag': est_mag,         # compressed domain (for discriminator)
            'clean_real': clean_real,   # compressed domain (for loss)
            'clean_imag': clean_imag,   # compressed domain (for loss)
            'clean_mag': clean_mag,     # compressed domain (for discriminator)
            'est_audio': est_audio,
            'clean_audio': clean_denorm,
            'c': c,
        }

    def calculate_generator_loss(self, outputs, discriminator=None):
        """Calculate generator loss including GAN loss

        Args:
            discriminator: Optional discriminator model. If None, uses self.discriminator.
                           Pass discriminator.module for validation to avoid DDP sync issues.
        """
        if discriminator is None:
            discriminator = self.discriminator

        # Real/Imag loss (complex L1)
        loss_ri = F.mse_loss(outputs['est_real'], outputs['clean_real']) + \
                  F.mse_loss(outputs['est_imag'], outputs['clean_imag'])

        # Magnitude loss
        loss_mag = F.mse_loss(outputs['est_mag'], outputs['clean_mag'])

        # Time domain loss (L1)
        loss_time = F.l1_loss(outputs['est_audio'], outputs['clean_audio'])

        # PESQ loss (perceptual quality)
        loss_pesq = pesq_loss(outputs['clean_audio'], outputs['est_audio'], sample_rate=self.sample_rate)

        # GAN loss (generator wants discriminator to output 1)
        predict_fake = discriminator(outputs['clean_mag'], outputs['est_mag'])
        one_labels = torch.ones(predict_fake.size(0)).to(self.gpu_id)
        loss_gan = F.mse_loss(predict_fake.flatten(), one_labels)

        # Total loss
        loss = (
            self.loss_weights['ri'] * loss_ri +
            self.loss_weights['mag'] * loss_mag +
            self.loss_weights['time'] * loss_time +
            self.loss_weights['pesq'] * loss_pesq +
            self.loss_weights['gan'] * loss_gan
        )

        return loss, {
            'loss_ri': loss_ri.item(),
            'loss_mag': loss_mag.item(),
            'loss_time': loss_time.item(),
            'loss_pesq': loss_pesq.item(),
            'loss_gan': loss_gan.item(),
        }

    def calculate_discriminator_loss(self, outputs):
        """Calculate discriminator loss using PESQ as target"""

        # Get audio for PESQ calculation
        est_audio = outputs['est_audio'].detach().cpu().numpy()
        clean_audio = outputs['clean_audio'].cpu().numpy()

        # Calculate batch PESQ scores
        pesq_score = batch_pesq(clean_audio, est_audio, device=self.gpu_id)

        if pesq_score is not None:
            # Discriminator predictions
            predict_enhance = self.discriminator(
                outputs['clean_mag'], outputs['est_mag'].detach()
            )
            predict_max = self.discriminator(
                outputs['clean_mag'], outputs['clean_mag']
            )

            # Loss: predict_max should be 1, predict_enhance should match PESQ
            one_labels = torch.ones(predict_max.size(0)).to(self.gpu_id)
            loss_d = F.mse_loss(predict_max.flatten(), one_labels) + \
                     F.mse_loss(predict_enhance.flatten(), pesq_score)

            return loss_d
        else:
            return None

    def train_step(self, batch):
        """Single training step"""
        clean, noisy = batch
        clean = clean.to(self.gpu_id)
        noisy = noisy.to(self.gpu_id)

        # ================== Train Generator ==================
        # Freeze discriminator to avoid unnecessary gradients during generator update
        for p in self.discriminator.parameters():
            p.requires_grad_(False)

        self.optimizer_g.zero_grad(set_to_none=True)

        outputs = self.forward_generator_step(clean, noisy)
        loss_g, loss_dict = self.calculate_generator_loss(outputs)

        loss_g.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.grad_clip)
        self.optimizer_g.step()

        # Unfreeze discriminator for its own update
        for p in self.discriminator.parameters():
            p.requires_grad_(True)

        # ================== Train Discriminator ==================
        self.optimizer_d.zero_grad(set_to_none=True)

        loss_d = self.calculate_discriminator_loss(outputs)

        if loss_d is None:
            loss_d = 0.0 * sum(p.sum() for p in self.discriminator.parameters())

        loss_d.backward()
        self.optimizer_d.step()
        loss_dict['loss_d'] = float(loss_d.detach().item()) if hasattr(loss_d, 'item') else 0.0

        return loss_g.item(), loss_dict

    @torch.no_grad()
    def validate(self, epoch, max_pesq_samples=824):
        """Validation loop with PESQ calculation and TensorBoard logging

        Args:
            epoch: Current epoch number
            max_pesq_samples: Maximum number of samples for PESQ calculation (for speed)
        """
        self.generator.eval()
        self.discriminator.eval()

        generator_module = self.generator.module
        discriminator_module = self.discriminator.module

        total_loss = 0.0
        pesq_scores = []
        logged_samples = False

        for idx, batch in enumerate(tqdm(self.val_loader, desc="Validation", disable=(self.gpu_id != self.main_rank))):
            clean, noisy, filename = batch
            clean = clean.to(self.gpu_id)
            noisy = noisy.to(self.gpu_id)

            # Use underlying modules to avoid DDP sync issues
            outputs = self.forward_generator_step(clean, noisy, generator=generator_module)
            loss, _ = self.calculate_generator_loss(outputs, discriminator=discriminator_module)
            total_loss += loss.item()

            # Calculate PESQ only for first N samples (for speed)
            if idx < max_pesq_samples:
                est_audio = outputs['est_audio'].cpu().numpy()
                clean_audio = outputs['clean_audio'].cpu().numpy()
                # noisy is already in original scale (before normalization in forward_generator_step)
                noisy_audio = noisy.cpu().numpy()

                for i in range(est_audio.shape[0]):
                    try:
                        score = pesq(self.sample_rate, clean_audio[i], est_audio[i], 'wb')
                        pesq_scores.append(score)
                    except:
                        pass

                # Log first few samples to TensorBoard
                if self.writer and not logged_samples and idx < 3:
                    self._log_audio_and_spectrogram(
                        epoch, idx,
                        clean_audio[0], noisy_audio[0], est_audio[0],
                        filename[0] if isinstance(filename, (list, tuple)) else filename
                    )
                    if idx == 2:
                        logged_samples = True

        avg_loss = total_loss / len(self.val_loader)
        avg_pesq = np.mean(pesq_scores) if pesq_scores else 0.0

        self.generator.train()
        self.discriminator.train()
        return avg_loss, avg_pesq

    def _log_audio_and_spectrogram(self, epoch, sample_idx, clean, noisy, enhanced, filename):
        """Log audio and spectrogram to TensorBoard"""
        # Ensure numpy arrays
        clean = np.array(clean).flatten()
        noisy = np.array(noisy).flatten()
        enhanced = np.array(enhanced).flatten()

        # Clip to prevent issues
        clean = np.clip(clean, -1.0, 1.0)
        noisy = np.clip(noisy, -1.0, 1.0)
        enhanced = np.nan_to_num(enhanced, nan=0.0, posinf=1.0, neginf=-1.0)
        enhanced = np.clip(enhanced, -1.0, 1.0)

        # Log audio
        self.writer.add_audio(f'Audio/{sample_idx}/clean', clean, epoch, sample_rate=self.sample_rate)
        self.writer.add_audio(f'Audio/{sample_idx}/noisy', noisy, epoch, sample_rate=self.sample_rate)
        self.writer.add_audio(f'Audio/{sample_idx}/enhanced', enhanced, epoch, sample_rate=self.sample_rate)

        # Create spectrogram figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        for ax, audio, title in zip(axes, [noisy, clean, enhanced], ['Noisy', 'Clean', 'Enhanced']):
            D = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop)
            D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
            img = librosa.display.specshow(D_db, sr=self.sample_rate, hop_length=self.hop,
                                           x_axis='time', y_axis='hz', ax=ax)
            ax.set_title(title)
            fig.colorbar(img, ax=ax, format='%+2.0f dB')

        plt.suptitle(f'Sample {sample_idx}: {filename} - Epoch {epoch}')
        plt.tight_layout()

        self.writer.add_figure(f'Spectrogram/{sample_idx}', fig, epoch)
        plt.close(fig)

    def train(self):
        """Main training loop"""
        if self.gpu_id == self.main_rank:
            if self.start_epoch > 0:
                logger.info(f"GPU {self.gpu_id}: Resuming training from epoch {self.start_epoch+1} to {self.epochs}")
            else:
                logger.info(f"GPU {self.gpu_id}: Starting training for {self.epochs} epochs")

        global_step = self.start_epoch * len(self.train_loader)

        for epoch in range(self.start_epoch, self.epochs):
            self.generator.train()
            self.discriminator.train()
            self.train_loader.sampler.set_epoch(epoch)

            epoch_loss_g = 0.0
            epoch_loss_d = 0.0

            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs}",
                       disable=(self.gpu_id != self.main_rank))

            for step, batch in enumerate(pbar):
                loss_g, loss_dict = self.train_step(batch)
                epoch_loss_g += loss_g
                epoch_loss_d += loss_dict['loss_d']
                global_step += 1

                # Logging
                if self.gpu_id == self.main_rank and step % self.log_interval == 0:
                    pbar.set_postfix({
                        'G': f'{loss_g:.2f}',
                        'D': f'{loss_dict["loss_d"]:.2f}',
                        'M': f'{loss_dict["loss_mag"]:.2f}',
                    })

                    if self.writer:
                        self.writer.add_scalar('Train/loss_g', loss_g, global_step)
                        self.writer.add_scalar('Train/loss_d', loss_dict['loss_d'], global_step)
                        for k, v in loss_dict.items():
                            self.writer.add_scalar(f'Train/{k}', v, global_step)

            # Scheduler step
            self.scheduler_g.step()
            self.scheduler_d.step()

            # Validation (only on main_rank, others wait)
            if self.gpu_id == self.main_rank:
                val_loss, val_pesq = self.validate(epoch, max_pesq_samples=824)
            else:
                val_loss, val_pesq = 0.0, 0.0

            # First barrier: wait for validation to complete
            torch.distributed.barrier()

            if self.gpu_id == self.main_rank:
                avg_g = epoch_loss_g / len(self.train_loader)
                avg_d = epoch_loss_d / len(self.train_loader)
                logger.info(f"Epoch {epoch+1}: G_loss={avg_g:.4f}, D_loss={avg_d:.4f}, "
                           f"Val_loss={val_loss:.4f}, PESQ={val_pesq:.4f}")

                if self.writer:
                    # Epoch-level training metrics
                    self.writer.add_scalar('Epoch/G_loss', avg_g, epoch)
                    self.writer.add_scalar('Epoch/D_loss', avg_d, epoch)

                    # Validation metrics
                    self.writer.add_scalar('Val/G_loss', val_loss, epoch)
                    self.writer.add_scalar('Val/PESQ', val_pesq, epoch)

                    # Learning rate
                    self.writer.add_scalar('LR/generator', self.scheduler_g.get_last_lr()[0], epoch)
                    self.writer.add_scalar('LR/discriminator', self.scheduler_d.get_last_lr()[0], epoch)

                    # Flush to ensure writes complete
                    self.writer.flush()

                # Save checkpoint
                if (epoch + 1) % self.save_interval == 0:
                    self.save_checkpoint(epoch, val_pesq)

                # Save best model
                if val_pesq > self.best_pesq:
                    self.best_pesq = val_pesq
                    self.save_checkpoint(epoch, val_pesq, is_best=True)

            # Second barrier: wait for main_rank's logging/checkpoint to complete
            # This prevents other ranks from starting next epoch while main_rank is still saving
            torch.distributed.barrier()

        if self.gpu_id == self.main_rank:
            logger.info(f"Training complete. Best PESQ: {self.best_pesq:.4f}")
            if self.writer:
                self.writer.close()

    def save_checkpoint(self, epoch, pesq_score, is_best=False):
        """Save model checkpoint"""
        state = {
            'epoch': epoch,
            'generator_state_dict': self.generator.module.state_dict(),
            'discriminator_state_dict': self.discriminator.module.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'pesq': pesq_score,
            'config': self.config,
        }

        if is_best:
            # Save best.pt in output_dir root
            path = os.path.join(self.output_dir, 'best.pt')
        else:
            # Save epoch checkpoints in models/
            path = os.path.join(self.model_dir, f'checkpoint_epoch_{epoch+1}.pt')

        torch.save(state, path)
        logger.info(f"Saved checkpoint: {path}")


def main(rank: int, world_size: int, args):
    """Main function for each process"""
    set_seed(SEED, rank)
    ddp_setup(rank, world_size)

    config = load_config(args.config)
    main_rank = args.main_rank

    if rank == main_rank:
        logger.info(f"Config: {args.config}")
        logger.info(f"GPUs: {world_size}")
        logger.info(f"Main rank (validation/logging/checkpoint): {main_rank}")

    # Data settings
    data_config = config.get('data', {})
    audio_config = config.get('audio', {})
    train_config = config.get('training', {})

    cut_len = audio_config.get('segment_length', 32000)
    batch_size = train_config.get('batch_size', 8)
    num_workers = config.get('system', {}).get('num_workers', 4)

    # Create datasets
    train_dataset = VoiceBankDemandDataset(
        clean_dir=data_config['train']['clean_dir'],
        noisy_dir=data_config['train']['noisy_dir'],
        cut_len=cut_len
    )

    val_dataset = ValidationDataset(
        clean_dir=data_config['val']['clean_dir'],
        noisy_dir=data_config['val']['noisy_dir']
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=DistributedSampler(train_dataset),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    if rank == main_rank:
        logger.info(f"Train samples: {len(train_dataset)}")
        logger.info(f"Val samples: {len(val_dataset)}")

    # Create trainer
    trainer = Trainer(config, args.config, train_loader, val_loader, rank, main_rank=main_rank, resume_path=args.resume)

    # Train
    trainer.train()

    destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train QuaternionGenerator with Discriminator")
    parser.add_argument("--config", type=str, default="configs/QC-GAN-800k.yaml",
                       help="Path to config file")
    parser.add_argument("--gpus", type=str, default=None,
                       help="Comma-separated GPU IDs to use (e.g., '0,1,2'). If not specified, uses all available GPUs.")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume training from (e.g., './checkpoints/quaternion_comformer/best.pt')")
    parser.add_argument("--main-rank", type=int, default=0,
                       help="Rank to use for validation, logging, and checkpointing (default: 0)")
    args = parser.parse_args()

    # Set CUDA_VISIBLE_DEVICES if gpus specified
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        gpu_list = args.gpus.split(',')
        world_size = len(gpu_list)
    else:
        world_size = torch.cuda.device_count()

    if world_size == 0:
        raise RuntimeError("No CUDA devices available")

    # Validate main_rank
    if args.main_rank < 0 or args.main_rank >= world_size:
        raise ValueError(f"--main-rank must be in range [0, {world_size-1}], got {args.main_rank}")

    logger.info(f"Starting training with {world_size} GPUs")
    mp.spawn(main, args=(world_size, args), nprocs=world_size)


# nohup python train.py --config configs/QC-GAN-800k.yaml --gpus "1,2,3,4" > train.log 2>&1 &
# nohup python train.py --config configs/QC-GAN-800k.yaml --gpus "1,2,3,4" --main-rank 2 > train.log 2>&1 &
