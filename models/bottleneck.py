import torch
import torch.nn as nn

class Quantizer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        x: The continuous latent features from the encoder.
        """
        if self.training:
            # TRAINING MODE: Add uniform noise instead of rounding.
            # torch.rand_like(x) generates values between [0, 1).
            # Subtracting 0.5 shifts it to [-0.5, 0.5).
            noise = torch.rand_like(x) - 0.5
            quantized_x = x + noise
        else:
            # INFERENCE/EVAL MODE: Use the Straight-Through Estimator (STE).
            # Actually round the values to nearest integer.
            x_rounded = torch.round(x)
            
            # STE Trick: Forward pass is exact rounding. 
            # Backward pass bypasses the rounding operation entirely.
            quantized_x = x + (x_rounded - x).detach()
            
        return quantized_x

# Let's update our main model to include this bottleneck
class LidarFlowAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Assuming SparseEncoder and SparseDecoder are imported from our previous step
        self.encoder = SparseEncoder(in_channels=1, latent_channels=16)
        self.quantizer = Quantizer()
        self.decoder = SparseDecoder(latent_channels=16, out_channels=1)

    def forward(self, sparse_tensor):
        # 1. Encode to continuous latents
        latent = self.encoder(sparse_tensor)
        
        # 2. Quantize to discrete latents (this is what we'd write to disk)
        # Note: Because MinkowskiEngine uses sparse tensors, we apply quantization 
        # specifically to the .F attribute (the features), not the coordinates.
        latent_quantized = latent
        latent_quantized.F = self.quantizer(latent.F)
        
        # 3. Decode back to original shape
        reconstruction = self.decoder(latent_quantized)
        
        return reconstruction, latent_quantized