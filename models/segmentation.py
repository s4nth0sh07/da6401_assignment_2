"""Segmentation model
"""

import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder

class VGG11UNet(nn.Module):
    """U-Net style segmentation network.
    """

    def __init__(self, num_classes: int = 3, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11UNet model.

        Args:
            num_classes: Number of output classes.
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the segmentation head.
        """
        super().__init__()
        #check_again
        self.encoder = VGG11Encoder(in_channels = in_channels)

        self.upconv5 = nn.ConvTranspose2d(512, 512, kernel_size = 2, stride = 2)
        self.decoder5 = self._double_conv_block(1024, 512)

        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size = 2, stride = 2)
        self.decoder4 = self._double_conv_block(768, 256)

        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size = 2, stride = 2)
        self.decoder3 = self._double_conv_block(384, 128)

        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size = 2, stride = 2)
        self.decoder2 = self._single_conv_block(192, 64)

        self.upconv1 = nn.ConvTranspose2d(64, 64, kernel_size = 2, stride = 2)
        self.decoder1 = self._single_conv_block(128, 64)

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size = 1)

    def _double_conv_block(self, in_c: int, out_c: int):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace = True),
            nn.Conv2d(out_c, out_c, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace = True)
        )
    
    def _single_conv_block(self, in_c: int, out_c: int):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    
    def decode(self, bottleneck, features):
        d5 = self.upconv5(bottleneck)
        d5 = torch.cat([features['block5'], d5], dim = 1)
        d5 = self.decoder5(d5)

        d4 = self.upconv4(d5)
        d4 = torch.cat([features['block4'], d4], dim = 1)
        d4 = self.decoder4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([features['block3'], d3], dim = 1)
        d3 = self.decoder3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([features['block2'], d2], dim = 1)
        d2 = self.decoder2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([features['block1'], d1], dim = 1)
        d1 = self.decoder1(d1)

        masks = self.final_conv(d1)
        return masks
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for segmentation model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].

        Returns:
            Segmentation logits [B, num_classes, H, W].
        """
        # TODO: Implement forward pass.
        bottleneck, features = self.encoder(x, return_features = True)

        return self.decode(bottleneck, features)
