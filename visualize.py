import torch
import numpy as np
import open3d as o3d
import os
import spconv.pytorch as spconv
from models.svae import LidarFlowAE
from data.dataset import KittiPointCloudDataset
from compress import compress_frame, decompress_frame


def visualize_original(data_bin_path, voxel_size=0.1):
    """Visualize a single original point cloud."""
    points = np.fromfile(data_bin_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.2, 0.6, 1.0])  # Blue
    
    print(f"Original point cloud: {len(points)} points")
    o3d.visualization.draw_geometries([pcd], window_name="Original LiDAR", width=1280, height=720)


def visualize_comparison(model_path, data_bin_path, voxel_size=0.1, threshold=0.5):
    """
    Visualize original vs reconstructed point cloud side by side.
    
    Args:
        model_path: Path to trained model checkpoint
        data_bin_path: Path to .bin point cloud file
        voxel_size: Voxel size used for discretization
        threshold: Probability threshold for reconstruction
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    # 1. Load the trained model
    model = LidarFlowAE().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model: {model_path}")
    else:
        print(f"Warning: No checkpoint at {model_path}, using untrained model")
    model.eval()

    # 2. Load and voxelize the input point cloud
    points = np.fromfile(data_bin_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    discrete_coords = np.floor(points / voxel_size).astype(np.int32)
    unique_coords, unique_idx = np.unique(discrete_coords, axis=0, return_index=True)
    
    # Create the sparse tensor (Batch size 1)
    features = torch.ones((len(unique_coords), 1), dtype=torch.float32)
    indices = torch.cat([
        torch.zeros((len(unique_coords), 1), dtype=torch.int32), 
        torch.from_numpy(unique_coords)
    ], dim=1)
    
    inputs = spconv.SparseConvTensor(
        features.to(device), 
        indices.to(device), 
        spatial_shape=[2000, 2000, 256], 
        batch_size=1
    )

    # 3. Run model inference
    with torch.no_grad():
        reconstruction, latent = model(inputs)
        
        # Get reconstruction coordinates (the sparsity pattern from decoder)
        recon_coords = reconstruction.indices[:, 1:].cpu().numpy()
        
        # Optional: filter by feature activation if using sigmoid output
        if threshold > 0:
            probs = torch.sigmoid(reconstruction.features).cpu().numpy()
            keep_idx = probs.flatten() > threshold
            recon_coords = recon_coords[keep_idx]

    # 4. Convert grid indices back to real-world meters
    recon_points = recon_coords.astype(np.float32) * voxel_size
    orig_voxel_points = unique_coords.astype(np.float32) * voxel_size

    # 5. Calculate metrics
    print(f"\n=== Compression Stats ===")
    print(f"Original voxels:      {len(unique_coords)}")
    print(f"Latent voxels:        {latent.indices.shape[0]}")
    print(f"Reconstructed voxels: {len(recon_coords)}")
    print(f"Latent compression:   {len(unique_coords) / latent.indices.shape[0]:.2f}x")

    # 6. Setup Open3D Visualization
    # Original (Blue) - voxelized
    pcd_orig = o3d.geometry.PointCloud()
    pcd_orig.points = o3d.utility.Vector3dVector(orig_voxel_points)
    pcd_orig.paint_uniform_color([0.2, 0.6, 1.0])  # Blue

    # Reconstructed (Green)
    pcd_recon = o3d.geometry.PointCloud()
    pcd_recon.points = o3d.utility.Vector3dVector(recon_points)
    pcd_recon.paint_uniform_color([0.2, 1.0, 0.4])  # Green

    # Translate the reconstructed cloud to the right for side-by-side view
    pcd_recon.translate([100, 0, 0]) 

    print("\nVisualization: Original (Left/Blue) vs Reconstructed (Right/Green)")
    print("Press Q to close the window")
    
    o3d.visualization.draw_geometries(
        [pcd_orig, pcd_recon], 
        window_name="LiDAR Autoencoder: Original vs Reconstructed",
        width=1600, height=900
    )


def visualize_compressed(model_path, pcc_path, voxel_size=0.1):
    """
    Decompress and visualize a .pcc compressed file.
    
    Args:
        model_path: Path to trained model checkpoint
        pcc_path: Path to compressed .pcc file
        voxel_size: Voxel size for converting back to meters
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = LidarFlowAE().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Decompress
    print(f"Decompressing: {pcc_path}")
    reconstructed = decompress_frame(model, pcc_path, device)
    
    # Get coordinates
    recon_coords = reconstructed.indices[:, 1:].cpu().numpy()
    recon_points = recon_coords.astype(np.float32) * voxel_size
    
    print(f"Decompressed {len(recon_coords)} voxels")
    
    # Visualize
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(recon_points)
    pcd.paint_uniform_color([0.2, 1.0, 0.4])  # Green
    
    o3d.visualization.draw_geometries(
        [pcd], 
        window_name="Decompressed Point Cloud",
        width=1280, height=720
    )


def main():
    """Main visualization function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize LiDAR compression results')
    parser.add_argument('--mode', type=str, default='compare', 
                        choices=['original', 'compare', 'decompress'],
                        help='Visualization mode')
    parser.add_argument('--model', type=str, default='./checkpoints/model_epoch_50.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='./data/data/',
                        help='Path to data directory or specific .bin file')
    parser.add_argument('--pcc', type=str, default='./compressed/frame_0.pcc',
                        help='Path to compressed .pcc file (for decompress mode)')
    parser.add_argument('--frame', type=int, default=0,
                        help='Frame index to visualize')
    parser.add_argument('--voxel-size', type=float, default=0.1,
                        help='Voxel size in meters')
    parser.add_argument('--threshold', type=float, default=0.0,
                        help='Probability threshold for reconstruction')
    
    args = parser.parse_args()
    
    # Get data path
    if os.path.isdir(args.data):
        dataset = KittiPointCloudDataset(data_dir=args.data, voxel_size=args.voxel_size)
        if args.frame >= len(dataset):
            print(f"Error: Frame {args.frame} not found. Dataset has {len(dataset)} frames.")
            return
        bin_files = sorted([f for f in os.listdir(args.data) if f.endswith('.bin')])
        data_path = os.path.join(args.data, bin_files[args.frame])
    else:
        data_path = args.data
    
    print(f"Data: {data_path}")
    
    if args.mode == 'original':
        visualize_original(data_path, args.voxel_size)
    elif args.mode == 'compare':
        visualize_comparison(args.model, data_path, args.voxel_size, args.threshold)
    elif args.mode == 'decompress':
        visualize_compressed(args.model, args.pcc, args.voxel_size)


if __name__ == "__main__":
    main()