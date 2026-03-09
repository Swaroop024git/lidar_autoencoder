import torch
import torch.nn as nn
import torch.nn.functional as F

class RateDistortionLoss(nn.Module):
    def __init__(self, lmbda=0.01, max_points=4096):
        super().__init__()
        self.lmbda = lmbda
        self.max_points = max_points  # Subsample to this many points for loss

    def chamfer_distance_sampled(self, pred_coords, target_coords):
        """
        Compute Chamfer distance with subsampling to avoid OOM.
        Randomly samples points if there are too many.
        
        pred_coords: (N, 3) predicted voxel coordinates
        target_coords: (M, 3) target voxel coordinates
        """
        # Subsample if needed
        if pred_coords.shape[0] > self.max_points:
            idx = torch.randperm(pred_coords.shape[0])[:self.max_points]
            pred_coords = pred_coords[idx]
        
        if target_coords.shape[0] > self.max_points:
            idx = torch.randperm(target_coords.shape[0])[:self.max_points]
            target_coords = target_coords[idx]
        
        # Now compute full distance matrix (max 4096 x 4096 = 16M entries = ~64MB)
        pred_f = pred_coords.float()
        target_f = target_coords.float()
        
        # (N, 1, 3) - (1, M, 3) -> (N, M, 3)
        diff = pred_f.unsqueeze(1) - target_f.unsqueeze(0)
        dist_sq = torch.sum(diff ** 2, dim=-1)  # (N, M)
        
        # Chamfer: average of bidirectional nearest-neighbor distances
        pred_to_target = dist_sq.min(dim=1)[0].mean()
        target_to_pred = dist_sq.min(dim=0)[0].mean()
        
        return (pred_to_target + target_to_pred) / 2

    def forward(self, pred_sparse_tensor, target_sparse_tensor, quantized_latents):
        """
        Sparse-native loss computation using sampled Chamfer distance.
        
        pred_sparse_tensor: The output SparseConvTensor from decoder
        target_sparse_tensor: The input SparseConvTensor
        quantized_latents: The latent features for rate estimation
        """
        
        # ==========================================
        # 1. DISTORTION (D): Sampled Chamfer Distance
        # ==========================================
        pred_indices = pred_sparse_tensor.indices  # (N, 4)
        target_indices = target_sparse_tensor.indices  # (M, 4)
        
        batch_size = target_sparse_tensor.batch_size
        total_chamfer = torch.tensor(0.0, device=quantized_latents.device)
        
        for b in range(batch_size):
            pred_mask = pred_indices[:, 0] == b
            target_mask = target_indices[:, 0] == b
            
            pred_coords = pred_indices[pred_mask][:, 1:4]  # (N_b, 3)
            target_coords = target_indices[target_mask][:, 1:4]  # (M_b, 3)
            
            if pred_coords.shape[0] > 0 and target_coords.shape[0] > 0:
                total_chamfer = total_chamfer + self.chamfer_distance_sampled(pred_coords, target_coords)
        
        distortion = total_chamfer / batch_size

        # ==========================================
        # 2. RATE (R): Bitrate Proxy
        # ==========================================
        rate = torch.abs(quantized_latents).mean()

        # ==========================================
        # 3. TOTAL LOSS
        # ==========================================
        total_loss = distortion + (self.lmbda * rate)
        
        return total_loss, distortion, rate