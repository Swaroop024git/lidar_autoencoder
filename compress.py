import torch
import torchac
import numpy as np
import os
import struct
import spconv.pytorch as spconv

from models.svae import LidarFlowAE
from data.dataset import KittiPointCloudDataset, sparse_collate_fn


def compress_frame(model, sparse_tensor, output_path):
    """
    Compress a single LiDAR frame using the trained autoencoder.
    
    Args:
        model: Trained LidarFlowAE model
        sparse_tensor: spconv.SparseConvTensor with the point cloud
        output_path: Path to save the compressed .pcc file
    """
    model.eval()
    with torch.no_grad():
        # 1. RUN ENCODER
        latent = model.encoder(sparse_tensor)
        
        # 2. QUANTIZE
        # We convert the latent features to integers (symbols)
        # Arithmetic coding only works on positive integers, so we shift them.
        # Flatten all channels: (N, C) -> (N * C,)
        features_flat = latent.features.flatten()
        symbols = torch.round(features_flat).int()
        min_val = symbols.min().item()
        symbols = (symbols - min_val).to(torch.int16)  # Shifted to 0, 1, 2...
        
        # 3. GET PROBABILITIES (CDF)
        # For this version, we'll calculate an empirical CDF from the current frame.
        max_symbol = max(symbols.max().item(), 1)  # At least 1 to avoid empty histogram
        counts = torch.histc(symbols.float(), bins=max_symbol + 1, min=0, max=max_symbol)
        probs = counts / counts.sum()
        cdf = torch.cumsum(probs, dim=0)
        cdf = torch.cat([torch.tensor([0.0]).to(cdf.device), cdf])  # Must start with 0
        
        # Broadcast CDF to match symbol shape: (N_total, Max_Symbol + 2)
        cdf_expanded = cdf.unsqueeze(0).repeat(symbols.shape[0], 1)
        
        # 4. ARITHMETIC CODING
        # torchac expects: cdf shape (N, num_symbols+1), sym shape (N,)
        byte_stream = torchac.encode_float_cdf(cdf_expanded.cpu(), symbols.cpu())

        # 5. SAVE .PCC FILE (Custom Binary Format)
        with open(output_path, 'wb') as f:
            # Coordinates are currently saved as raw int16 to keep this example simple.
            coords = latent.indices[:, 1:].cpu().short().numpy()  # [x, y, z]
            num_points = len(coords)
            latent_channels = latent.features.shape[1]
            
            # Write Header
            f.write(struct.pack('i', min_val))  # 4 bytes: min latent value
            f.write(struct.pack('I', num_points))  # 4 bytes: number of points
            f.write(struct.pack('I', latent_channels))  # 4 bytes: latent channels
            
            # Write CDF for decompression
            cdf_np = cdf.cpu().numpy().astype(np.float32)
            f.write(struct.pack('I', len(cdf_np)))  # 4 bytes: CDF length
            f.write(cdf_np.tobytes())
            
            # Write Compressed Features (The bitstream)
            f.write(struct.pack('I', len(byte_stream)))  # 4 bytes: bitstream length
            f.write(byte_stream)
            
            # Write Coordinates (Locations where the features belong)
            f.write(coords.tobytes())

    original_size = sparse_tensor.features.shape[0] * 4 * 3  # Approx: N points * 4 bytes * 3 coords
    compressed_size = os.path.getsize(output_path)
    ratio = original_size / compressed_size
    print(f"Compressed! Size: {compressed_size/1024:.2f} KB, Ratio: {ratio:.2f}x")
    return compressed_size


def decompress_frame(model, input_path, device='cuda'):
    """
    Decompress a .pcc file back to a point cloud.
    
    Args:
        model: Trained LidarFlowAE model
        input_path: Path to the compressed .pcc file
        device: Device to run decompression on
        
    Returns:
        Reconstructed sparse tensor
    """
    model.eval()
    with torch.no_grad():
        with open(input_path, 'rb') as f:
            # Read Header
            min_val = struct.unpack('i', f.read(4))[0]
            num_points = struct.unpack('I', f.read(4))[0]
            latent_channels = struct.unpack('I', f.read(4))[0]
            
            # Read CDF
            cdf_len = struct.unpack('I', f.read(4))[0]
            cdf_np = np.frombuffer(f.read(cdf_len * 4), dtype=np.float32)
            cdf = torch.from_numpy(cdf_np.copy())
            
            # Read Compressed Features
            bitstream_len = struct.unpack('I', f.read(4))[0]
            byte_stream = f.read(bitstream_len)
            
            # Read Coordinates
            coords_bytes = f.read(num_points * 3 * 2)  # int16 = 2 bytes
            coords = np.frombuffer(coords_bytes, dtype=np.int16).reshape(-1, 3)
        
        # Arithmetic Decoding
        total_symbols = num_points * latent_channels
        cdf_expanded = cdf.unsqueeze(0).repeat(total_symbols, 1)
        symbols = torchac.decode_float_cdf(cdf_expanded, byte_stream)
        
        # Dequantize and reshape to (N, C)
        features = (symbols.float() + min_val).reshape(num_points, latent_channels).to(device)
        
        # Reconstruct sparse tensor for decoder
        batch_idx = torch.zeros((num_points, 1), dtype=torch.int32)
        indices = torch.cat([batch_idx, torch.from_numpy(coords.astype(np.int32).copy())], dim=1).to(device)
        
        latent_tensor = spconv.SparseConvTensor(
            features=features,
            indices=indices,
            spatial_shape=[500, 500, 64],  # Downsampled by 4x from original
            batch_size=1
        )
        
        # Run decoder
        reconstructed = model.decoder(latent_tensor)
        
    return reconstructed


def main():
    """Main function to compress point cloud files."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")
    
    # Load trained model
    model = LidarFlowAE().to(device)
    checkpoint_path = './checkpoints/model_epoch_50.pth'
    
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print(f"Warning: No checkpoint found at {checkpoint_path}")
        print("Using untrained model - results will be poor!")
    
    # Load dataset
    dataset = KittiPointCloudDataset(data_dir='./data/data/', voxel_size=0.1)
    print(f"Found {len(dataset)} point cloud files")
    
    # Create output directory
    os.makedirs('./compressed/', exist_ok=True)
    
    # Compress first frame as example
    coords, features = dataset[0]
    
    # Create sparse tensor (batch of 1)
    batch_idx = torch.zeros((coords.shape[0], 1), dtype=torch.int32)
    batched_coords = torch.cat([batch_idx, coords], dim=1)
    
    sparse_tensor = spconv.SparseConvTensor(
        features=features.to(device),
        indices=batched_coords.to(device),
        spatial_shape=[2000, 2000, 256],
        batch_size=1
    )
    
    # Compress
    output_path = './compressed/frame_0.pcc'
    compress_frame(model, sparse_tensor, output_path)
    
    print(f"Saved compressed file to: {output_path}")


if __name__ == '__main__':
    main()