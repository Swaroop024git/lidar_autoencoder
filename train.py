import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import spconv.pytorch as spconv

# Import our custom modules (assuming they are saved in these files)
from models.svae import LidarFlowAE
from models.bottleneck import Quantizer
from data.dataset import KittiPointCloudDataset, sparse_collate_fn
from train.loss import RateDistortionLoss

def main():
    # ==========================================
    # 1. SETUP & HYPERPARAMETERS
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 50
    learning_rate = 1e-4
    lmbda = 0.01  # Balances Rate (file size) vs Distortion (quality)
    batch_size = 4
    
    print(f"Starting training on: {device}")

    # ==========================================
    # 2. INITIALIZE MODULES
    # ==========================================
    # Model
    model = LidarFlowAE().to(device)
    
    # Optimizer (AdamW is the industry standard for stabilizing sparse networks)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Loss Function
    criterion = RateDistortionLoss(lmbda=lmbda).to(device)
    
    # Data Loader
    dataset = KittiPointCloudDataset(data_dir='./data/data/', voxel_size=0.1)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=sparse_collate_fn)

    # Directory to save our trained models
    os.makedirs('checkpoints', exist_ok=True)

    # ==========================================
    # 3. THE TRAINING LOOP
    # ==========================================
    for epoch in range(epochs):
        model.train()
        total_loss, total_dist, total_rate = 0, 0, 0
        
        # Use tqdm for a nice progress bar in the terminal
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_sparse_tensor in progress_bar:
            # Move sparse tensor components to GPU
            # SparseConvTensor doesn't have .to(), so we recreate it with GPU tensors
            batch_sparse_tensor = spconv.SparseConvTensor(
                features=batch_sparse_tensor.features.to(device),
                indices=batch_sparse_tensor.indices.to(device),
                spatial_shape=batch_sparse_tensor.spatial_shape,
                batch_size=batch_sparse_tensor.batch_size
            )
            
            # Zero out old gradients from the previous step
            optimizer.zero_grad()
            
            # Forward Pass: Compress and Decompress
            # (Assuming LidarFlowAE returns the reconstructed tensor and the quantized latents)
            reconstructed_tensor, quantized_latents = model(batch_sparse_tensor)
            
            # Calculate Rate-Distortion Loss using Chamfer distance
            # This handles the mismatch in voxel counts between input and output
            loss, distortion, rate = criterion(
                reconstructed_tensor, 
                batch_sparse_tensor, 
                quantized_latents.features
            )
            
            # Backward Pass: Calculate the gradients (the "learning" step)
            loss.backward()
            
            # Optimizer Step: Update the model weights
            optimizer.step()
            
            # Update metrics for the progress bar
            total_loss += loss.item()
            total_dist += distortion.item()
            total_rate += rate.item()
            
            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}", 
                'Dist': f"{distortion.item():.4f}", 
                'Rate': f"{rate.item():.4f}"
            })
            
        # ==========================================
        # 4. SAVE CHECKPOINT
        # ==========================================
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Avg Loss: {avg_loss:.4f}")
        
        # Save the model every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"checkpoints/lidarflow_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    main()