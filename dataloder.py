import torch
import torch.utils.data
import torchaudio
import random
import os
from torch.utils.data.distributed import DistributedSampler


# Path to the VoiceBank+DEMAND dataset, relative to the repository root.
# See the README for the expected directory layout.
DATA_ROOT = "./data/VoiceBank-DEMAND-16k"


class VoiceBankDemandDataset(torch.utils.data.Dataset):
    """Dataset for VoiceBank+Demand"""

    def __init__(self, clean_dir, noisy_dir, cut_len=16000*2):
        """
        Args:
            clean_dir: Path to clean directory
            noisy_dir: Path to noisy directory
            cut_len: Length of audio segment (default: 2 seconds at 16kHz)
        """
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.cut_len = cut_len

        # Get file list (VoiceBank has same filenames for clean and noisy)
        self.file_list = sorted([f for f in os.listdir(clean_dir) if f.endswith('.wav')])

        if len(self.file_list) == 0:
            raise ValueError(f"No wav files found in {clean_dir}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        clean_file = os.path.join(self.clean_dir, filename)
        noisy_file = os.path.join(self.noisy_dir, filename)

        clean_ds, _ = torchaudio.load(clean_file)
        noisy_ds, _ = torchaudio.load(noisy_file)
        clean_ds = clean_ds.squeeze()
        noisy_ds = noisy_ds.squeeze()

        length = len(clean_ds)

        # Handle audio length
        if self.cut_len is False or self.cut_len is None:
            pass
        elif length < self.cut_len:
            # Padding for short audio
            units = self.cut_len // length
            clean_ds_final = []
            noisy_ds_final = []
            for _ in range(units):
                clean_ds_final.append(clean_ds)
                noisy_ds_final.append(noisy_ds)
            clean_ds_final.append(clean_ds[: self.cut_len % length])
            noisy_ds_final.append(noisy_ds[: self.cut_len % length])
            clean_ds = torch.cat(clean_ds_final, dim=-1)
            noisy_ds = torch.cat(noisy_ds_final, dim=-1)
        else:
            # randomly cut segment for training
            wav_start = random.randint(0, length - self.cut_len)
            noisy_ds = noisy_ds[wav_start : wav_start + self.cut_len]
            clean_ds = clean_ds[wav_start : wav_start + self.cut_len]

        return clean_ds, noisy_ds


class ValidationDataset(torch.utils.data.Dataset):
    """Dataset for validation (full-length audio, no segmentation)"""

    def __init__(self, clean_dir, noisy_dir):
        """
        Args:
            clean_dir: Path to clean directory
            noisy_dir: Path to noisy directory
        """
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.file_list = sorted([f for f in os.listdir(clean_dir) if f.endswith('.wav')])

        if len(self.file_list) == 0:
            raise ValueError(f"No wav files found in {clean_dir}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        clean_file = os.path.join(self.clean_dir, filename)
        noisy_file = os.path.join(self.noisy_dir, filename)

        clean_ds, _ = torchaudio.load(clean_file)
        noisy_ds, _ = torchaudio.load(noisy_file)
        clean_ds = clean_ds.squeeze()
        noisy_ds = noisy_ds.squeeze()

        return clean_ds, noisy_ds, filename


def load_dataloader(batch_size=4, n_cpu=4, cut_len=16000*2):
    """
    Load VoiceBank+Demand dataset

    Args:
        batch_size: Batch size for training
        n_cpu: Number of CPU workers
        cut_len: Audio segment length in samples

    Returns:
        train_loader, test_loader
    """
    # `set_audio_backend` was removed in torchaudio >= 2.1 (the backend is now
    # selected automatically), so only call it when it is still available.
    if hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend("sox_io")

    clean_train_dir = os.path.join(DATA_ROOT, "clean_trainset_28spk_wav")
    noisy_train_dir = os.path.join(DATA_ROOT, "noisy_trainset_28spk_wav")
    clean_test_dir = os.path.join(DATA_ROOT, "clean_testset_wav")
    noisy_test_dir = os.path.join(DATA_ROOT, "noisy_testset_wav")

    train_ds = VoiceBankDemandDataset(clean_train_dir, noisy_train_dir, cut_len=cut_len)
    test_ds = VoiceBankDemandDataset(clean_test_dir, noisy_test_dir, cut_len=cut_len)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_ds,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False,
        sampler=DistributedSampler(train_ds),
        drop_last=True,
        num_workers=n_cpu,
    )

    test_loader = torch.utils.data.DataLoader(
        dataset=test_ds,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False,
        sampler=DistributedSampler(test_ds),
        drop_last=False,
        num_workers=n_cpu,
    )

    return train_loader, test_loader


if __name__ == '__main__':
    print("=" * 60)
    print("Testing VoiceBank+Demand DataLoader")
    print("=" * 60)

    clean_train_dir = os.path.join(DATA_ROOT, "clean_trainset_28spk_wav")
    noisy_train_dir = os.path.join(DATA_ROOT, "noisy_trainset_28spk_wav")
    clean_test_dir = os.path.join(DATA_ROOT, "clean_testset_wav")
    noisy_test_dir = os.path.join(DATA_ROOT, "noisy_testset_wav")

    # Check directories
    for name, path in [("Train Clean", clean_train_dir), ("Train Noisy", noisy_train_dir),
                       ("Test Clean", clean_test_dir), ("Test Noisy", noisy_test_dir)]:
        if os.path.exists(path):
            count = len([f for f in os.listdir(path) if f.endswith('.wav')])
            print(f"{name:12s}: {count} files")
        else:
            print(f"{name:12s}: NOT FOUND")

    print("\n" + "=" * 60)
    print("Testing VoiceBankDemandDataset")
    print("=" * 60)

    train_ds = VoiceBankDemandDataset(clean_train_dir, noisy_train_dir, cut_len=16000*2)
    print(f"Train dataset: {len(train_ds)} samples")

    clean, noisy = train_ds[0]
    print(f"  clean shape: {clean.shape}")
    print(f"  noisy shape: {noisy.shape}")

    print("\n" + "=" * 60)
    print("Testing ValidationDataset")
    print("=" * 60)

    val_ds = ValidationDataset(clean_test_dir, noisy_test_dir)
    print(f"Val dataset: {len(val_ds)} samples")

    clean, noisy, filename = val_ds[0]
    print(f"  clean shape: {clean.shape}")
    print(f"  noisy shape: {noisy.shape}")
    print(f"  filename: {filename}")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)
