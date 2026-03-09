import torch
import torch.nn as nn
import spconv.pytorch as spconv

class SparseEncoder(nn.Module):
    def __init__(self, in_channels=1, latent_channels=16):
        super().__init__()
        # spconv uses SubMConv3d for stride=1 (keeps sparsity pattern exactly the same)
        self.conv1 = spconv.SubMConv3d(
            in_channels=in_channels, out_channels=16, kernel_size=3, padding=1, bias=False)
        self.relu1 = nn.ReLU()
        
        # SparseConv3d for stride=2 (downsamples the spatial resolution)
        self.conv2 = spconv.SparseConv3d(
            in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1, bias=False)
        self.relu2 = nn.ReLU()
        
        # Final downsample to latent space
        self.conv3 = spconv.SparseConv3d(
            in_channels=32, out_channels=latent_channels, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x):
        # x is a spconv.SparseConvTensor
        x = self.conv1(x)
        x = x.replace_feature(self.relu1(x.features)) # Apply activation to features only
        
        x = self.conv2(x)
        x = x.replace_feature(self.relu2(x.features))
        
        x = self.conv3(x)
        return x

class SparseDecoder(nn.Module):
    def __init__(self, latent_channels=16, out_channels=1):
        super().__init__()
        # Upsample by 2
        self.deconv1 = spconv.SparseConvTranspose3d(
            in_channels=latent_channels, out_channels=32, kernel_size=3, stride=2, padding=1, bias=False)
        self.relu1 = nn.ReLU()
        
        # Upsample by 2
        self.deconv2 = spconv.SparseConvTranspose3d(
            in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1, bias=False)
        self.relu2 = nn.ReLU()
        
        # Final output layer (stride 1)
        self.deconv3 = spconv.SubMConv3d(
            in_channels=16, out_channels=out_channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        x = self.deconv1(x)
        x = x.replace_feature(self.relu1(x.features))
        
        x = self.deconv2(x)
        x = x.replace_feature(self.relu2(x.features))
        
        x = self.deconv3(x)
        return x


class LidarFlowAE(nn.Module):
    """Lidar Flow Autoencoder combining Sparse Encoder and Decoder."""
    def __init__(self, in_channels=1, latent_channels=16, out_channels=1):
        super().__init__()
        self.encoder = SparseEncoder(in_channels=in_channels, latent_channels=latent_channels)
        self.decoder = SparseDecoder(latent_channels=latent_channels, out_channels=out_channels)

    def forward(self, x):
        latent = self.encoder(x)
        output = self.decoder(latent)
        return output, latent