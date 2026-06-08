# Quaternion Neural Network (QNN) for PyTorch

## Overview
A collection of quaternion neural-network layers implemented in PyTorch
(Quaternion Linear, Quaternion Convolution, and Quaternion Self-Attention).
These layers are the building blocks of QC-GAN.

## Available modules

### quaternion_layers.py
- `QuaternionLinear`: Quaternion fully-connected layer
- `QuaternionLinearAutograd`: Quaternion fully-connected layer with autograd support
- `QuaternionConv`: Quaternion convolution layer (1D / 2D / 3D)
- `QuaternionConv2d`: 2D quaternion convolution layer
- `QuaternionConv2dUni`: 2D quaternion convolution layer with a unitary constraint
- `QuaternionTransposeConv`: Quaternion transposed-convolution layer
- `QuaternionTransposeConv2D`: 2D quaternion transposed-convolution layer
- `QuaternionBatchNorm2d`: Quaternion batch-normalization layer
- `QSpectralNorm`: Quaternion spectral normalization
- `QWeightNorm`: Quaternion weight normalization

### quaternion_attention.py
- `QuaternionSelfAttention`: Single-head quaternion self-attention
- `QuaternionMultiHeadAttention`: Multi-head quaternion attention

### quaternion_ops.py
- `QuaternionLinearFunction`: Autograd function for the quaternion linear operation
- `get_r`, `get_i`, `get_j`, `get_k`: Extract quaternion components
- `quaternion_init`: Quaternion parameter initialization
- `unitary_init`: Unitary initialization
- `random_init`: Random initialization
- `affect_init`: Weight-initialization helper
- `quaternion_conv`: Quaternion convolution operation
- `quaternion_transpose_conv`: Quaternion transposed-convolution operation
- `quaternion_linear`: Quaternion linear operation
- `quaternion_linear_rotation`: Rotation-aware quaternion linear operation

## Tensor-format requirements

### Basic rule
**The last dimension of every tensor must be divisible by 4** (to represent the
four quaternion components r, i, j, and k).

```python
# Correct shapes
tensor_2d = torch.randn(32, 256)      # 256 = 64 * 4 ✓
tensor_3d = torch.randn(32, 100, 512) # 512 = 128 * 4 ✓

# Incorrect shape
tensor_bad = torch.randn(32, 100)     # 100 is not divisible by 4 ✗
```

### Layout of the quaternion components
The last dimension is split internally into four equal parts:
```python
# Input: [batch, seq, 256]
# Internal split:
# r component: [..., 0:64]
# i component: [..., 64:128]
# j component: [..., 128:192]
# k component: [..., 192:256]
```

## Usage examples

### 1. QuaternionLinear layer
```python
from quaternion_layers import QuaternionLinear

# Create the layer
qlinear = QuaternionLinear(
    in_features=256,   # must be divisible by 4
    out_features=512,  # must be divisible by 4
    bias=True
)

# Forward pass
input = torch.randn(32, 256)  # [batch, features*4]
output = qlinear(input)        # [batch, 512]
```

### 2. Quaternion Self-Attention
```python
from quaternion_attention import QuaternionSelfAttention, QuaternionMultiHeadAttention

# Single-head attention
attention = QuaternionSelfAttention(
    embed_dim=256,  # must be divisible by 4
    dropout=0.1
)

# Multi-head attention
mha = QuaternionMultiHeadAttention(
    embed_dim=256,  # must be divisible by 4
    num_heads=8,    # embed_dim / num_heads must be divisible by 4
    dropout=0.1
)

# Forward pass
x = torch.randn(2, 10, 256)   # [batch, seq_len, embed_dim]
output = attention(x)          # [batch, seq_len, embed_dim]
output, attn_weights = mha(x)  # output:       [batch, seq_len, embed_dim]
                               # attn_weights: [batch, num_heads, seq_len, seq_len]
```

## Working with [B, C, H, W] tensors (images / feature maps)

### Use in convolution layers
```python
from quaternion_layers import QuaternionConv2d

# Input: [batch, channels, height, width]
# channels must be divisible by 4
input = torch.randn(16, 64, 32, 32)  # 64 = 16 * 4 ✓

# Quaternion convolution layer
qconv = QuaternionConv2d(
    in_channels=64,   # divisible by 4
    out_channels=128, # divisible by 4
    kernel_size=3,
    stride=1,
    padding=1
)

output = qconv(input)  # [16, 128, 32, 32]
```

### Processing RGB images
```python
# Convert an RGB image (3 channels) into the quaternion format
rgb_image = torch.randn(batch, 3, 224, 224)

# Option 1: zero padding
quaternion_image = torch.cat([
    rgb_image,
    torch.zeros(batch, 1, 224, 224)
], dim=1)  # [batch, 4, 224, 224]

# Option 2: add a grayscale channel
gray = rgb_image.mean(dim=1, keepdim=True)
quaternion_image = torch.cat([
    rgb_image,  # R, G, B
    gray        # grayscale
], dim=1)  # [batch, 4, 224, 224]
```

### Combining a CNN with attention
```python
# Feed a CNN feature map into the attention module
feature_map = torch.randn(batch, 256, 14, 14)  # 256 = 64 * 4

# Flatten the spatial dimensions and treat them as a sequence
batch, channels, h, w = feature_map.shape
feature_seq = feature_map.view(batch, channels, h*w).transpose(1, 2)
# [batch, 196, 256] (196 = 14*14)

# Apply quaternion attention
from quaternion_attention import QuaternionSelfAttention
attention = QuaternionSelfAttention(256)
output_seq = attention(feature_seq)

# Reshape back to the original layout
output = output_seq.transpose(1, 2).view(batch, channels, h, w)
```

## Usage examples for audio processing

### 1. Processing a complex spectrogram
```python
import torch
from quaternion_attention import QuaternionMultiHeadAttention

# STFT output (complex spectrogram)
batch, time, freq_bins = 16, 100, 128
real_spec = torch.randn(batch, time, freq_bins)
imag_spec = torch.randn(batch, time, freq_bins)

# Convert to the quaternion format
# Put the real / imaginary parts in r and i, and set j and k to zero
quaternion_spec = torch.cat([
    real_spec,                      # r component
    imag_spec,                      # i component
    torch.zeros_like(real_spec),    # j component
    torch.zeros_like(real_spec)     # k component
], dim=-1)  # shape: [16, 100, 512]

# Process with quaternion attention
qnn_attention = QuaternionMultiHeadAttention(
    embed_dim=512,  # freq_bins * 4
    num_heads=8
)
enhanced_spec, _ = qnn_attention(quaternion_spec)

# Extract the enhanced real and imaginary parts
enhanced_real = enhanced_spec[..., :freq_bins]
enhanced_imag = enhanced_spec[..., freq_bins:2*freq_bins]
```

### 2. Feature processing with padding
```python
# Original feature (not divisible by 4)
features = torch.randn(batch, time, 80)  # e.g. an 80-dim mel filter bank

# Pad so the last dimension is divisible by 4
pad_size = (4 - features.size(-1) % 4) % 4
if pad_size > 0:
    features = torch.nn.functional.pad(features, (0, pad_size))

# Convert to the quaternion format (simple padding scheme)
quaternion_features = torch.cat([
    features,
    torch.zeros(batch, time, features.size(-1) * 3)
], dim=-1)

# Or spread the features across the components
feat_per_component = features.size(-1)
quaternion_features = torch.cat([
    features,                                 # r
    torch.roll(features, shifts=1, dims=-1),  # i
    torch.roll(features, shifts=2, dims=-1),  # j
    torch.roll(features, shifts=3, dims=-1)   # k
], dim=-1)
```

### 3. Speech-enhancement pipeline
```python
from quaternion_layers import QuaternionLinear
from quaternion_attention import QuaternionSelfAttention

class QuaternionSpeechEnhancer(nn.Module):
    def __init__(self, freq_bins=257):
        super().__init__()
        # Round the frequency dimension up to a multiple of 4
        self.freq_dim = ((freq_bins + 3) // 4) * 4
        self.pad_size = self.freq_dim - freq_bins

        # Quaternion layers
        self.encoder = QuaternionLinear(self.freq_dim * 4, 512)
        self.attention = QuaternionSelfAttention(512, dropout=0.1)
        self.decoder = QuaternionLinear(512, self.freq_dim * 4)

    def forward(self, real_spec, imag_spec):
        # Pad if necessary
        if self.pad_size > 0:
            real_spec = F.pad(real_spec, (0, self.pad_size))
            imag_spec = F.pad(imag_spec, (0, self.pad_size))

        # Build the quaternion input
        batch, time, freq = real_spec.shape
        quaternion_input = torch.cat([
            real_spec,
            imag_spec,
            torch.zeros_like(real_spec),
            torch.zeros_like(real_spec)
        ], dim=-1)  # [batch, time, freq*4]

        # Process
        x = quaternion_input.view(batch * time, -1)
        x = self.encoder(x)
        x = x.view(batch, time, -1)
        x = self.attention(x)
        x = x.view(batch * time, -1)
        x = self.decoder(x)
        x = x.view(batch, time, -1)

        # Extract the enhanced components
        enhanced_real = x[..., :self.freq_dim]
        enhanced_imag = x[..., self.freq_dim:2*self.freq_dim]

        # Remove the padding
        if self.pad_size > 0:
            enhanced_real = enhanced_real[..., :-self.pad_size]
            enhanced_imag = enhanced_imag[..., :-self.pad_size]

        return enhanced_real, enhanced_imag
```

## Important notes

1. **Dimension requirement**: tensor dimensions must always be divisible by 4.
2. **Component order**: the last dimension is always laid out as [r, i, j, k].
3. **Initialization**: the quaternion layers support `'quaternion'` and `'unitary'` initialization.
4. **Memory efficiency**: a quaternion network uses roughly 1/4 of the parameters of an equivalent real-valued network.

## Common errors and how to fix them

### Error: "Quaternion Tensors must be divisible by 4"
```python
# Problem
input = torch.randn(32, 100)  # 100 is not divisible by 4

# Fix
pad_size = (4 - 100 % 4) % 4  # 0 if already divisible, otherwise the padding needed
input = F.pad(input, (0, pad_size * 3))  # pad with zeros
```

### Error: "Head dimension must be divisible by 4"
```python
# Problem
QuaternionMultiHeadAttention(embed_dim=256, num_heads=10)
# 256 / 10 = 25.6, which is not divisible by 4

# Fix
QuaternionMultiHeadAttention(embed_dim=256, num_heads=8)
# 256 / 8 = 32, which is divisible by 4 ✓
```

## References
- Original quaternion network paper: "Quaternion Recurrent Neural Networks" (Parcollet et al., 2018)
- Quaternion Transformer: "Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks" (Tay et al., 2019)
