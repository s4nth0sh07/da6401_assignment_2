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
        gdown.download(id="1DPW3eckZC50emT_R9XDCosJnvRFYJmb7", output=classifier_path, quiet=False)
        # gdown.download(id="<classifier.pth drive id>", output=classifier_path, quiet=False)
        # gdown.download(id="<localizer.pth drive id>", output=localizer_path, quiet=False)
        # gdown.download(id="<unet.pth drive id>", output=unet_path, quiet=False)

        super().__init__()
        classification_model = VGG11Classifier(num_classes = num_breeds, in_channels = in_channels)
        localization_model = VGG11Localizer(in_channels = in_channels)
        unet_model = VGG11UNet(num_classes = seg_classes, in_channels = in_channels)

        # 1. Load the downloaded checkpoint file
        classifier_checkpoint = torch.load(classifier_path, map_location='cpu')

        # 2. Extract ONLY the model weights (ignoring epoch/metric metadata)
        if "state_dict" in classifier_checkpoint:
            class_weights = classifier_checkpoint["state_dict"]
        else:
            class_weights = classifier_checkpoint

        # 3. Load the weights STRICTLY. If this crashes, the checkpoint is fundamentally incompatible.
        classification_model.load_state_dict(class_weights, strict=True)

        # classification_model.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        # localization_model.load_state_dict(torch.load(localizer_path, map_location='cpu'))
        # unet_model.load_state_dict(torch.load(unet_path, map_location='cpu'))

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

        bad_classes = ['Abyssinian', 'Bengal', 'Birman', 'Bombay', 'British_Shorthair', 'Egyptian_Mau', 'Maine_Coon', 'Persian', 'Ragdoll', 'Russian_Blue', 'Siamese', 'Sphynx', 'american_bulldog', 'american_pit_bull_terrier', 'basset_hound', 'beagle', 'boxer', 'chihuahua', 'english_cocker_spaniel', 'english_setter', 'german_shorthaired', 'great_pyrenees', 'havanese', 'japanese_chin', 'keeshond', 'leonberger', 'miniature_pinscher', 'newfoundland', 'pomeranian', 'pug', 'saint_bernard', 'samoyed', 'scottish_terrier', 'shiba_inu', 'staffordshire_bull_terrier', 'wheaten_terrier', 'yorkshire_terrier']
        good_classes = ['Abyssinian', 'american_bulldog', 'american_pit_bull_terrier', 'basset_hound', 'beagle', 'Bengal', 'Birman', 'Bombay', 'boxer', 'British_Shorthair', 'chihuahua', 'Egyptian_Mau', 'english_cocker_spaniel', 'english_setter', 'german_shorthaired', 'great_pyrenees', 'havanese', 'japanese_chin', 'keeshond', 'leonberger', 'Maine_Coon', 'miniature_pinscher', 'newfoundland', 'Persian', 'pomeranian', 'pug', 'Ragdoll', 'Russian_Blue', 'saint_bernard', 'samoyed', 'scottish_terrier', 'shiba_inu', 'Siamese', 'Sphynx', 'staffordshire_bull_terrier', 'wheaten_terrier', 'yorkshire_terrier']
        
        indices = [bad_classes.index(c) for c in good_classes]
        class_logits = class_logits[:, indices]

        bbox = self.regressor(flattened)
        mask_logits = self.unet_decoder.decode(bottleneck, features)

        return {
            'classification' : class_logits,
            'localization' : bbox,
            'segmentation' : mask_logits
        }

