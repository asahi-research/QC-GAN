"""
Quaternion Generator with Dilated Convolutions for Speech Enhancement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
import yaml
from typing import Dict, List, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_qnn.quaternion_layers import QuaternionConv, QuaternionTransposeConv, QuaternionBatchNorm2d

try:
    from .conformer import QuaternionConformer
except ImportError:
    from conformer import QuaternionConformer


class QuaternionDilatedBlock(nn.Module):
    """DenseNet-style Dilated Convolution Block for Quaternion Networks"""
    def __init__(self, in_channels, out_channels=16, kernel_size=(3, 3),
                 dilation=(1, 1), use_gate=True):
        super().__init__()

        # Fixed growth rate of 16
        self.growth_rate = out_channels
        out_channels = self.growth_rate

        # Calculate padding for 'same' convolution with dilation
        padding = (
            (kernel_size[0] - 1) * dilation[0] // 2,
            (kernel_size[1] - 1) * dilation[1] // 2
        )

        # Bottleneck layer (1x1 conv) for dimension reduction
        self.bottleneck = QuaternionConv(
            in_channels, out_channels * 4,  # 4*growth_rate intermediate channels
            (1, 1), (1, 1),
            operation='convolution2d',
            padding=0,
            bias=False
        )
        self.bottleneck_norm = QuaternionBatchNorm2d(out_channels * 4)
        self.bottleneck_activation = nn.PReLU()

        # Main convolution - always stride (1,1) for DenseNet
        self.conv = QuaternionConv(
            out_channels * 4, out_channels,
            kernel_size, (1, 1),  # Always stride (1,1)
            operation='convolution2d',
            padding=padding,
            dilation=dilation,
            bias=False
        )

        # Gated activation (optional)
        self.use_gate = use_gate
        if use_gate:
            self.gate_conv = QuaternionConv(
                out_channels * 4, out_channels,
                kernel_size, (1, 1),  # Always stride (1,1)
                operation='convolution2d',
                padding=padding,
                dilation=dilation,
                bias=False
            )

        self.norm = QuaternionBatchNorm2d(out_channels)
        self.activation = nn.PReLU()
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x):
        # Bottleneck
        out = self.bottleneck(x)
        out = self.bottleneck_norm(out)
        out = self.bottleneck_activation(out)

        if self.use_gate:
            # Gated activation unit (like WaveNet)
            conv_out = self.conv(out)
            gate_out = torch.sigmoid(self.gate_conv(out))
            out = conv_out * gate_out
        else:
            out = self.conv(out)

        out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)

        # DenseNet concatenation
        return torch.cat([x, out], dim=1)


class QuaternionDilatedEncoder(nn.Module):
    """DenseNet-style Encoder with Dilated Quaternion Convolutions"""
    def __init__(self, config: Optional[Dict] = None):
        super().__init__()

        # Default values
        default_config = {
            'in_channels': 4,
            'num_blocks': 4,  # Number of dense blocks
            'growth_rate': 16,  # Fixed growth rate
            'dilations': [1, 2, 4, 8],
            'kernel_size': [3, 3],
            'downsample_freq': True,
            'use_gate': True,
            'compression': 0.5  # Transition layer compression factor
        }

        # Merge with provided config
        if config is not None:
            default_config.update(config)
        config = default_config

        self.growth_rate = config.get("growth_rate", 16)  # Use config value
        self.encoders = nn.ModuleList()
        self.transitions = nn.ModuleList()
        kernel_size = tuple(config['kernel_size'])

        # Track accumulated channels due to DenseNet concatenation
        current_channels = config['in_channels']

        num_blocks = min(config.get('num_blocks', 4), len(config['dilations']))

        for i, dilation in enumerate(config['dilations'][:num_blocks]):
            # Dense block (always outputs 16 channels, but concatenates with input)
            self.encoders.append(
                QuaternionDilatedBlock(
                    in_channels=current_channels,
                    out_channels=self.growth_rate,  # Always 16
                    kernel_size=kernel_size,
                    dilation=(dilation, 1),  # Dilate only time dimension
                    use_gate=config['use_gate']
                ))

            # Update channel count (concatenation adds growth_rate channels)
            current_channels += self.growth_rate

            # Add transition layer to reduce channels (except for last block)
            # Order: Conv → BN → PReLU (standard)
            if i < num_blocks - 1:
                out_channels = int(current_channels * config.get('compression', 0.5))
                # Ensure output channels is divisible by 4 for quaternion operations
                out_channels = (out_channels // 4) * 4
                if out_channels == 0:
                    out_channels = 4
                self.transitions.append(
                    nn.Sequential(
                        QuaternionConv(current_channels, out_channels, (1, 1), (1, 1),
                                     operation='convolution2d', bias=False),
                        QuaternionBatchNorm2d(out_channels),
                        nn.PReLU()
                    ))
                current_channels = out_channels
            else:
                # For the last block, ensure final channels is divisible by 4
                if current_channels % 4 != 0:
                    # Add a transition to make it divisible by 4
                    out_channels = (current_channels // 4) * 4
                    if out_channels == 0:
                        out_channels = 4
                    self.transitions.append(
                        nn.Sequential(
                            QuaternionConv(current_channels, out_channels, (1, 1), (1, 1),
                                         operation='convolution2d', bias=False),
                            QuaternionBatchNorm2d(out_channels),
                            nn.PReLU()
                        ))
                    current_channels = out_channels
                else:
                    self.transitions.append(None)

        # Add downsampling layer at the end (after all DenseNet blocks)
        self.downsample_freq = config['downsample_freq']
        if self.downsample_freq:
            # Use stride convolution for downsampling in frequency
            self.downsample = QuaternionConv(
                current_channels, current_channels,
                (3, 3), (1, 2),  # Downsample frequency by 2
                operation='convolution2d',
                padding=(1, 1),
                bias=False
            )
            self.downsample_norm = QuaternionBatchNorm2d(current_channels)

        # Output projection to adjust channels if specified
        self.output_channels = config.get('output_channels', None)
        if self.output_channels is not None and self.output_channels != current_channels:
            # Ensure output channels is divisible by 4 for quaternion
            assert self.output_channels % 4 == 0, "output_channels must be divisible by 4"
            self.output_proj = nn.Sequential(
                QuaternionConv(
                    current_channels, self.output_channels,
                    (1, 1), (1, 1),  # 1x1 conv for channel adjustment
                    operation='convolution2d',
                    bias=False
                ),
                QuaternionBatchNorm2d(self.output_channels),
                nn.PReLU()
            )
            self.final_channels = self.output_channels
        else:
            self.output_proj = None
            self.final_channels = current_channels

        # Add PReLU after downsample (BN → PReLU)
        if self.downsample_freq:
            self.downsample_activation = nn.PReLU()

    def forward(self, x):
        encoder_outputs = []

        # Process DenseNet blocks
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)  # This already concatenates internally
            encoder_outputs.append(x)

            # Apply transition layer if exists
            if i < len(self.transitions) and self.transitions[i] is not None:
                x = self.transitions[i](x)

        # Apply downsampling at the end (Conv → BN → PReLU)
        if self.downsample_freq:
            x = self.downsample(x)
            x = self.downsample_norm(x)

        # Apply output projection if specified (Conv → BN → PReLU)
        if self.output_proj is not None:
            x = self.output_proj(x)

        return x, encoder_outputs


class QuaternionSubPixelConv(nn.Module):
    """Sub-Pixel Convolution for Quaternion Networks (upsampling)"""
    def __init__(self, in_channels, out_channels, kernel_size=(1, 3), r=2):
        super().__init__()
        self.r = r
        self.out_channels = out_channels

        # Padding for same convolution
        self.pad = nn.ConstantPad2d((1, 1, 0, 0), value=0.0)

        # Quaternion conv outputs r times more channels
        self.conv = QuaternionConv(
            in_channels, out_channels * r,
            kernel_size, (1, 1),
            operation='convolution2d',
            padding=0,
            bias=False
        )

    def forward(self, x):
        x = self.pad(x)
        out = self.conv(x)
        batch_size, nchannels, H, W = out.shape
        out = out.view((batch_size, self.r, nchannels // self.r, H, W))
        out = out.permute(0, 2, 3, 4, 1)
        out = out.contiguous().view((batch_size, nchannels // self.r, H, -1))
        return out


class QuaternionMaskDecoder(nn.Module):
    """Quaternion Mask Decoder for magnitude mask estimation (like CMGAN MaskDecoder)"""
    def __init__(self, in_channels, num_features=201, config: Optional[Dict] = None):
        super().__init__()

        # Default configuration
        default_config = {
            'num_channel': 64,
            'kernel_size': [3, 3],
            'dilations': [1, 2, 4, 8],
            'dropout': 0.0,
            'sub_pixel_kernel': [1, 3],
            'sub_pixel_r': 2,
        }

        # Merge with provided config
        if config is not None:
            default_config.update(config)
        config = default_config

        num_channel = config['num_channel']
        kernel_size = tuple(config['kernel_size'])
        dilations = config['dilations']
        dropout = config.get('dropout', 0.0)

        # Build dense block dynamically based on dilations
        layers = []
        # First layer (no dilation)
        first_dilation = dilations[0] if dilations else 1
        padding_first = ((kernel_size[0] - 1) * first_dilation // 2, (kernel_size[1] - 1) // 2)
        layers.extend([
            QuaternionConv(in_channels, num_channel, kernel_size, (1, 1),
                          operation='convolution2d', padding=padding_first,
                          dilation=(first_dilation, 1), bias=False),
            QuaternionBatchNorm2d(num_channel),
            nn.PReLU(),
        ])
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))

        # Remaining layers with dilations
        for dilation in dilations[1:]:
            padding = ((kernel_size[0] - 1) * dilation // 2, (kernel_size[1] - 1) // 2)
            layers.extend([
                QuaternionConv(num_channel, num_channel, kernel_size, (1, 1),
                              operation='convolution2d', padding=(padding[0], 1),
                              dilation=(dilation, 1), bias=False),
                QuaternionBatchNorm2d(num_channel),
                nn.PReLU(),
            ])
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))

        self.dense_block = nn.Sequential(*layers)

        # Sub-pixel upsampling
        sub_pixel_kernel = tuple(config.get('sub_pixel_kernel', [1, 3]))
        sub_pixel_r = config.get('sub_pixel_r', 2)
        self.sub_pixel = QuaternionSubPixelConv(num_channel, num_channel, sub_pixel_kernel, r=sub_pixel_r)

        # Output projection: quaternion → real (1 channel for mask)
        self.conv_1 = nn.Conv2d(num_channel, 1, (1, 2))
        self.norm = nn.InstanceNorm2d(1, affine=True)
        self.prelu = nn.PReLU(1)
        self.final_conv = nn.Conv2d(1, 1, (1, 1))

        # Learnable PReLU per frequency bin
        self.prelu_out = nn.PReLU(num_features, init=-0.25)

    def forward(self, x):
        """
        Args:
            x: [B, C, T, F] quaternion features
        Returns:
            mask: [B, 1, F, T] magnitude mask
        """
        x = self.dense_block(x)
        x = self.sub_pixel(x)
        x = self.conv_1(x)
        x = self.prelu(self.norm(x))
        x = self.final_conv(x)  # [B, 1, T, F]

        # Apply per-frequency PReLU
        x = x.permute(0, 3, 2, 1).squeeze(-1)  # [B, F, T]
        x = self.prelu_out(x)  # [B, F, T]
        x = x.permute(0, 2, 1).unsqueeze(1)  # [B, 1, T, F]

        # Permute to [B, 1, F, T]
        x = x.permute(0, 1, 3, 2)

        return x


class QuaternionComplexDecoder(nn.Module):
    """Quaternion Complex Decoder for complex residual estimation (like CMGAN ComplexDecoder)"""
    def __init__(self, in_channels, config: Optional[Dict] = None):
        super().__init__()

        # Default configuration
        default_config = {
            'num_channel': 64,
            'kernel_size': [3, 3],
            'dilations': [1, 2, 4, 8],
            'dropout': 0.0,
            'sub_pixel_kernel': [1, 3],
            'sub_pixel_r': 2,
        }

        # Merge with provided config
        if config is not None:
            default_config.update(config)
        config = default_config

        num_channel = config['num_channel']
        kernel_size = tuple(config['kernel_size'])
        dilations = config['dilations']
        dropout = config.get('dropout', 0.0)

        # Build dense block dynamically based on dilations
        layers = []
        # First layer
        first_dilation = dilations[0] if dilations else 1
        padding_first = ((kernel_size[0] - 1) * first_dilation // 2, (kernel_size[1] - 1) // 2)
        layers.extend([
            QuaternionConv(in_channels, num_channel, kernel_size, (1, 1),
                          operation='convolution2d', padding=padding_first,
                          dilation=(first_dilation, 1), bias=False),
            QuaternionBatchNorm2d(num_channel),
            nn.PReLU(),
        ])
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))

        # Remaining layers with dilations
        for dilation in dilations[1:]:
            padding = ((kernel_size[0] - 1) * dilation // 2, (kernel_size[1] - 1) // 2)
            layers.extend([
                QuaternionConv(num_channel, num_channel, kernel_size, (1, 1),
                              operation='convolution2d', padding=(padding[0], 1),
                              dilation=(dilation, 1), bias=False),
                QuaternionBatchNorm2d(num_channel),
                nn.PReLU(),
            ])
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))

        self.dense_block = nn.Sequential(*layers)

        # Sub-pixel upsampling
        sub_pixel_kernel = tuple(config.get('sub_pixel_kernel', [1, 3]))
        sub_pixel_r = config.get('sub_pixel_r', 2)
        self.sub_pixel = QuaternionSubPixelConv(num_channel, num_channel, sub_pixel_kernel, r=sub_pixel_r)

        # Output projection: quaternion → real (2 channels for complex)
        self.prelu = nn.PReLU(num_channel)
        self.norm = nn.InstanceNorm2d(num_channel, affine=True)
        self.conv = nn.Conv2d(num_channel, 2, (1, 2))

    def forward(self, x):
        """
        Args:
            x: [B, C, T, F] quaternion features
        Returns:
            complex_out: [B, 2, F, T] complex residual (real, imag)
        """
        x = self.dense_block(x)
        x = self.sub_pixel(x)
        x = self.prelu(self.norm(x))
        x = self.conv(x)  # [B, 2, T, F]

        # Permute to [B, 2, F, T]
        x = x.permute(0, 1, 3, 2)

        return x


class QuaternionGenerator(nn.Module):
    """
    Quaternion Generator with CMGAN-style dual decoder (MaskDecoder + ComplexDecoder)

    Architecture:
        Input [B, 4, T, F] → Encoder → Bottleneck (Conformer) →
        ├── MaskDecoder → magnitude mask [B, 1, F, T]
        └── ComplexDecoder → complex residual [B, 2, F, T]
        → Final output: mask * mag + residual
    """
    def __init__(self, config_path: Optional[str] = None):
        super().__init__()

        # Load configuration
        if not config_path:
            raise ValueError("Configuration file path must be provided")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        if self.config is None:
            raise ValueError(f"Failed to load configuration from {config_path}")
        if 'model' not in self.config:
            raise KeyError(f"'model' key not found in configuration. Available keys: {list(self.config.keys())}")

        model_config = self.config['model']

        # Get num_features from config (n_fft // 2 + 1)
        self.n_fft = self.config.get('audio', {}).get('n_fft', 400)
        self.num_features = self.n_fft // 2 + 1

        # Encoder pathway
        self.encoder = QuaternionDilatedEncoder(model_config['encoder'])
        encoder_out_channels = self.encoder.final_channels

        # Bottleneck Conformer (optional)
        self.use_bottleneck = model_config['bottleneck']['enabled']
        if self.use_bottleneck:
            bottleneck_config = model_config['bottleneck']
            d_model = encoder_out_channels

            self.bottleneck = QuaternionConformer(
                d_model=d_model,
                n_heads=bottleneck_config['n_heads'],
                n_layers=bottleneck_config['n_layers'],
                conv_kernel_size=bottleneck_config['conv_kernel_size'],
                dropout=bottleneck_config['dropout']
            )

        # CMGAN-style dual decoders
        # Get individual decoder configs (fallback to shared decoder config)
        decoder_config = model_config.get('decoder', {})
        mask_decoder_config = model_config.get('mask_decoder', decoder_config.copy())
        complex_decoder_config = model_config.get('complex_decoder', decoder_config.copy())

        # MaskDecoder: estimates magnitude mask
        self.mask_decoder = QuaternionMaskDecoder(
            in_channels=encoder_out_channels,
            num_features=self.num_features,
            config=mask_decoder_config
        )

        # ComplexDecoder: estimates complex residual
        self.complex_decoder = QuaternionComplexDecoder(
            in_channels=encoder_out_channels,
            config=complex_decoder_config
        )

    def forward(self, x, mag, noisy_phase):
        """
        Args:
            x: Input quaternion features [B, 4, T, F]
                - x[:, 0]: Δlog|X| (delta log magnitude)
                - x[:, 1]: log|X| (log magnitude)
                - x[:, 2]: cos(phase) = Re/|X|
                - x[:, 3]: sin(phase) = Im/|X|
            mag: Noisy magnitude [B, 1, F, T]
            noisy_phase: Noisy phase [B, 1, F, T]

        Returns:
            final_real: [B, 1, F, T] estimated real part
            final_imag: [B, 1, F, T] estimated imaginary part
        """
        # Encode
        bottleneck_input, _ = self.encoder(x)

        # Bottleneck (Conformer) with residual connection
        if self.use_bottleneck:
            bottleneck_output = self.bottleneck(bottleneck_input)
            decoder_input = bottleneck_output + bottleneck_input  # Residual connection
        else:
            decoder_input = bottleneck_input

        # Dual decoder (CMGAN-style)
        mask = self.mask_decoder(decoder_input)  # [B, 1, F, T]
        out_mag = mask * mag  # Apply mask to magnitude

        complex_out = self.complex_decoder(decoder_input)  # [B, 2, F, T]
        mag_real = out_mag * torch.cos(noisy_phase)
        mag_imag = out_mag * torch.sin(noisy_phase)
        final_real = mag_real + complex_out[:, 0, :, :].unsqueeze(1)
        final_imag = mag_imag + complex_out[:, 1, :, :].unsqueeze(1)

        return final_real, final_imag


def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_params(num):
    """Format parameter count with K/M suffix"""
    if num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)


if __name__ == "__main__":
    print("=" * 60)


    # Config path
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs/QC-GAN-800k.yaml")
    print(f"Config: {config_path}")

    # Create model
    model = QuaternionGenerator(config_path)
    print("Model created successfully!")

    # Count parameters
    print("\n" + "=" * 60)
    print("Model Parameters")
    print("=" * 60)

    total, trainable = count_parameters(model)
    print(f"Total:     {format_params(total)} ({total:,})")
    print(f"Trainable: {format_params(trainable)} ({trainable:,})")

    # Component-wise parameters
    print("\nComponent breakdown:")
    components = {
        "Encoder": model.encoder,
        "Bottleneck": model.bottleneck if model.use_bottleneck else None,
        "MaskDecoder": model.mask_decoder,
        "ComplexDecoder": model.complex_decoder,
    }

    for name, component in components.items():
        if component is not None:
            comp_total, comp_train = count_parameters(component)
            print(f"  {name:20s}: {format_params(comp_train):>10s}")

    # Test forward pass
    print("\n" + "=" * 60)
    print("Forward Pass Test")
    print("=" * 60)

    # Dummy input
    batch_size = 2
    n_fft = model.n_fft
    hop = 256
    audio_len = 16000 * 2  # 2 seconds
    T = audio_len // hop + 1  # time frames
    F = n_fft // 2 + 1  # frequency bins

    # Quaternion features [B, 4, T, F]
    x = torch.randn(batch_size, 4, T, F)
    print(f"Input x shape:     {x.shape}")

    # Noisy magnitude and phase [B, 1, F, T]
    mag = torch.randn(batch_size, 1, F, T).abs()
    noisy_phase = torch.randn(batch_size, 1, F, T)
    print(f"Mag shape:         {mag.shape}")
    print(f"Noisy phase shape: {noisy_phase.shape}")

    # Test forward pass
    model.eval()
    with torch.no_grad():
        final_real, final_imag = model(x, mag, noisy_phase)
    print(f"Final real shape:  {final_real.shape}")
    print(f"Final imag shape:  {final_imag.shape}")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)
