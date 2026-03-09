import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import spconv.pytorch as spconv

class KittiPointCloudDataset(Dataset):
    def __init__(self, data_dir, voxel_size=0.1):
        super().__init__()
        self.data_dir = data_dir
        self.voxel_size = voxel_size
        # Get all .bin files in the directory
        self.files = sorted([os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.bin')])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # 1. Load raw KITTI data (float32 array of [x, y, z, reflectance])
        scan_path = self.files[idx]
        points = np.fromfile(scan_path, dtype=np.float32).reshape(-1, 4)
        
        # We only need x, y, z for geometry compression (ignore reflectance for now)
        xyz = points[:, :3]

        # 2. Voxelization: Convert continuous coordinates to discrete grid indices
        discrete_coords = np.floor(xyz / self.voxel_size).astype(np.int32)

        # 3. Remove duplicates: If multiple points fall in the same voxel, keep one
        # return_index=True gives us the indices of the unique voxels
        unique_coords, unique_indices = np.unique(discrete_coords, axis=0, return_index=True)
        
        # 4. Features: For geometry, the feature is just a '1' (occupancy)
        # We create a column of 1s matching the number of unique voxels
        features = np.ones((len(unique_coords), 1), dtype=np.float32)

        return torch.from_numpy(unique_coords), torch.from_numpy(features)

def sparse_collate_fn(batch):
    """
    Combines multiple point clouds into a single batch for spconv.
    """
    coords_list = []
    features_list = []
    
    for batch_idx, (coords, features) in enumerate(batch):
        # spconv expects coordinates in the format: [batch_index, x, y, z]
        # So we create a column of the current batch index and stack it with the coords
        batch_idx_col = torch.full((coords.shape[0], 1), batch_idx, dtype=torch.int32)
        batched_coords = torch.cat([batch_idx_col, coords], dim=1)
        
        coords_list.append(batched_coords)
        features_list.append(features)

    # Concatenate all point clouds in the batch into one massive sparse tensor list
    final_coords = torch.cat(coords_list, dim=0)
    final_features = torch.cat(features_list, dim=0)
    
    # We must define the maximum spatial dimensions of our grid (spatial_shape).
    # For KITTI, assuming a max range of 100m and voxel size of 0.1m, a grid of 2000x2000x256 is safe.
    spatial_shape = [2000, 2000, 256] 
    
    # Create the spconv tensor!
    sparse_tensor = spconv.SparseConvTensor(
        features=final_features, 
        indices=final_coords, 
        spatial_shape=spatial_shape, 
        batch_size=len(batch)
    )
    
    return sparse_tensor

# --- Example Usage ---
# dataset = KittiPointCloudDataset(data_dir='./data/kitti/sequences/00/velodyne/')
# dataloader = DataLoader(dataset, batch_size=4, collate_fn=sparse_collate_fn)
# for batch_sparse_tensor in dataloader:
#     output = model(batch_sparse_tensor.cuda())