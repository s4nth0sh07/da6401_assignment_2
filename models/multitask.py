"""Unified multi-task model
"""

import torch
import torch.nn as nn
from .classification import VGG11Classifier
from .localization import VGG11Localizer
from .segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
    """Shared-backbone multi-task model."""

    def __init__(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3, classifier_path: str = "classifier.pth", localizer_path: str = "localizer.pth", unet_path: str = "unet.pth"):
        """
        Initialize the shared backbone/heads using these trained weights.
        Args:
            num_breeds: Number of output classes for classification head.
            seg_classes: Number of output classes for segmentation head.
            in_channels: Number of input channels.
            classifier_path: Path to trained classifier weights.
            localizer_path: Path to trained localizer weights.
            unet_path: Path to trained unet weights.
        """
        import gdown
        gdown.download(id="1uYRu6yf_bbjxx_IxIDe9u1paxqmcn6vR", output=classifier_path, quiet=False)
        gdown.download(id="1wmgYv_vs971Ry8MnN0WdlYc6rMG94q44", output=localizer_path, quiet=False)
        gdown.download(id="1L8lbryiMGlF5yYy21sR97pHrIRJClg-5", output=unet_path, quiet=False)

        super().__init__()
        classification_model = VGG11Classifier(num_classes = num_breeds, in_channels = in_channels)
        localization_model = VGG11Localizer(in_channels = in_channels)
        unet_model = VGG11UNet(num_classes = seg_classes, in_channels = in_channels)

        classifier_checkpoint = torch.load(classifier_path, map_location='cpu')
        if "state_dict" in classifier_checkpoint:
            class_weights = classifier_checkpoint["state_dict"]
        else:
            class_weights = classifier_checkpoint
        classification_model.load_state_dict(class_weights, strict=True)

        localizer_checkpoint = torch.load(localizer_path, map_location='cpu')
        if "state_dict" in localizer_checkpoint:
            loc_weights = localizer_checkpoint["state_dict"]
        else:
            loc_weights = localizer_checkpoint
        localization_model.load_state_dict(loc_weights, strict=True)
        
        unet_checkpoint = torch.load(unet_path, map_location='cpu')
        if "state_dict" in unet_checkpoint:
            unet_weights = unet_checkpoint["state_dict"]
        else:
            unet_weights = unet_checkpoint
        unet_model.load_state_dict(unet_weights, strict=True)

        #here encoder is same for classifier, regressor and unet they use same VGG11 background
        self.encoder = classification_model.encoder
        self.adp_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        self.classifier = classification_model.classifier
        self.regressor = localization_model.regressor
        self.unet_decoder = unet_model


    def forward(self, x: torch.Tensor):
        """Forward pass for multi-task model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            A dict with keys:
            - 'classification': [B, num_breeds] logits tensor.
            - 'localization': [B, 4] bounding box tensor.
            - 'segmentation': [B, seg_classes, H, W] segmentation logits tensor
        """
        # TODO: Implement forward pass.
        bottleneck, features = self.encoder(x, return_features = True)
        pooled = self.adp_pool(bottleneck)
        flattened = torch.flatten(pooled, start_dim = 1)
        
        class_logits = self.classifier(flattened)
        #the regressor uses same VGG11 output as classifier, i.e, flattened
        bbox = self.regressor(flattened)

        #the unet uses the bottleneck, features from the VGG11 encoder
        mask_logits = self.unet_decoder.decode(bottleneck, features)
        return {
            'classification' : class_logits,
            'localization' : bbox,
            'segmentation' : mask_logits
        }

