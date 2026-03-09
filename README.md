# LiDAR Point Cloud Compression with Sparse Autoencoders

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/spconv-2.x-blue" alt="spconv">
  <img src="https://img.shields.io/badge/CUDA-11.x+-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

A learned compression system for LiDAR point clouds using **sparse 3D convolutional autoencoders** and **arithmetic coding**. This project demonstrates end-to-end neural compression achieving significant bitrate savings while preserving geometric fidelity.

## Key Features

- **Sparse Convolutions**: Efficient 3D convolutions that only compute on occupied voxels using [spconv](https://github.com/traveller59/spconv)
- **Rate-Distortion Optimization**: Joint optimization of compression ratio and reconstruction quality
- **Arithmetic Coding**: Entropy coding of latent representations using [torchac](https://github.com/fab-jul/torchac)
- **Chamfer Distance Loss**: Point cloud-native loss function for geometry preservation
- **Memory Efficient**: Subsampled loss computation to handle large-scale LiDAR scans

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     LidarFlowAE Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input Point Cloud    Sparse Encoder    Latent Space           │
│  ┌───────────────┐   ┌─────────────┐   ┌─────────────┐         │
│  │ N × 3 points  │──▶│ SubMConv3d  │──▶│ 16-channel  │         │
│  │ (voxelized)   │   │ stride-2 ×2 │   │ features    │         │
│  └───────────────┘   └─────────────┘   └──────┬──────┘         │
│                                               │                 │
│                                               ▼                 │
│                                        ┌─────────────┐         │
│                                        │  Quantize   │         │
│                                        │  + Entropy  │         │
│                                        │   Coding    │         │
│                                        └──────┬──────┘         │
│                                               │                 │
│                                               ▼                 │
│  Output Point Cloud   Sparse Decoder   Compressed File         │
│  ┌───────────────┐   ┌─────────────┐   ┌─────────────┐         │
│  │ M × 3 points  │◀──│ DeConv3d    │◀──│  .pcc file  │         │
│  │ reconstructed │   │ stride-2 ×2 │   │  (binary)   │         │
│  └───────────────┘   └─────────────┘   └─────────────┘         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Model Components

| Component | Description |
|-----------|-------------|
| `SparseEncoder` | 3-layer sparse CNN with stride-2 downsampling (4× spatial reduction) |
| `SparseDecoder` | Transposed convolutions for upsampling back to original resolution |
| `RateDistortionLoss` | Chamfer distance (geometry) + L1 latent penalty (bitrate) |

## Project Structure

```
lidar_autoencoder/
├── models/
│   ├── svae.py          # Sparse Variational Autoencoder architecture
│   └── bottleneck.py    # Quantization layers
├── data/
│   └── dataset.py       # KITTI dataset loader with voxelization
├── train/
│   └── loss.py          # Rate-Distortion loss with Chamfer distance
├── train.py             # Training script
├── compress.py          # Compression/decompression pipeline
├── visualize.py         # Open3D visualization tools
├── checkpoints/         # Saved model weights
└── compressed/          # Output .pcc files
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/lidar_autoencoder.git
cd lidar_autoencoder

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Train on KITTI-format LiDAR data
python train.py

# Training will save checkpoints every 5 epochs to ./checkpoints/
```

### Compression

```bash
# Compress a point cloud
python compress.py

# Output: ./compressed/frame_0.pcc
```

### Visualization

```bash
# Compare original vs reconstructed
python visualize.py --mode compare --frame 0

# View original point cloud
python visualize.py --mode original --frame 5

# Visualize decompressed .pcc file
python visualize.py --mode decompress --pcc ./compressed/frame_0.pcc
```

## Training Details

### Loss Function

The model optimizes a **Rate-Distortion** objective:

$$\mathcal{L} = D + \lambda \cdot R$$

Where:
- **Distortion (D)**: Chamfer distance between input and reconstructed point clouds
- **Rate (R)**: L1 norm of latent features (entropy proxy)
- **λ**: Trade-off parameter (default: 0.01)

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Epochs | 50 | Training iterations |
| Batch Size | 4 | Point clouds per batch |
| Learning Rate | 1e-4 | AdamW optimizer |
| Voxel Size | 0.1m | Spatial resolution |
| Latent Channels | 16 | Bottleneck dimensionality |
| λ (lambda) | 0.01 | Rate-distortion trade-off |

## Compressed File Format (.pcc)

The custom binary format stores:

```
┌────────────────────────────────────┐
│ Header (16 bytes)                  │
├────────────────────────────────────┤
│ • min_val (int32)     - 4 bytes    │
│ • num_points (uint32) - 4 bytes    │
│ • latent_channels     - 4 bytes    │
│ • cdf_length          - 4 bytes    │
├────────────────────────────────────┤
│ CDF (float32 array)                │
├────────────────────────────────────┤
│ Bitstream Length (4 bytes)         │
├────────────────────────────────────┤
│ Arithmetic Coded Features          │
├────────────────────────────────────┤
│ Voxel Coordinates (int16 × 3)      │
└────────────────────────────────────┘
```

## Technical Notes

### Memory Optimization

LiDAR scans contain ~100K+ points. Key optimizations include:

1. **Sparse Convolutions**: Only compute on occupied voxels (not the full 3D grid)
2. **Subsampled Chamfer Loss**: Random sampling to 4096 points per batch item
3. **No Dense Conversion**: Loss computed directly on sparse tensors

### GPU Requirements

- Minimum: 6GB VRAM
- Recommended: 8GB+ VRAM for batch_size=4

## Results

| Metric | Value |
|--------|-------|
| Latent Compression | ~4× spatial reduction |
| Chamfer Distance | < 0.5 (voxel units) |
| Compression Ratio | ~2-5× (vs raw coordinates) |

*Note: Results depend on training epochs and λ parameter*

## Dependencies

- Python 3.8+
- PyTorch 2.0+
- spconv 2.x (CUDA required)
- torchac
- Open3D
- NumPy < 2.0

See [requirements.txt](requirements.txt) for full list.

## References

- [Learned Point Cloud Compression](https://arxiv.org/abs/1909.12037) - Wang et al.
- [spconv: Spatially Sparse Convolution Library](https://github.com/traveller59/spconv)
- [torchac: Arithmetic Coding in PyTorch](https://github.com/fab-jul/torchac)
- [KITTI Vision Benchmark](http://www.cvlibs.net/datasets/kitti/)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

<p align="center">
  <i>Built for autonomous vehicle perception and 3D data compression research</i>
</p>
