"""Dataset skeleton for Oxford-IIIT Pet.
"""

import os
from torch.utils.data import Dataset
import albumentations as A
import random
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
import torch

class OxfordIIITPetDataset(Dataset):
    """Oxford-IIIT Pet multi-task dataset loader skeleton."""
    def __init__(self, root_directory: str, split: str = "train"):
        super().__init__()

        self.split = split
        self.input_image_size = 224
        self.img_folder = os.path.join(root_directory, "images")
        self.trimaps_folder = os.path.join(root_directory,"annotations", "trimaps")
        self.xml_folder= os.path.join(root_directory, "annotations", "xmls")

        valid_files = self._filter_valid_files()
        self._data_split(valid_files)
        self.transform = self._augment_data()

    def _filter_valid_files(self):
        valid_files = []
        unq_breeds = set()

        for file in sorted(os.listdir(self.img_folder)):
            if file.endswith('.jpg'):
                base, ext = os.path.splitext(file)
                mask_png= f"{base}.png"
                mask_path = os.path.join(self.trimaps_folder,mask_png)
                xml_xml = f"{base}.xml"
                xml_path= os.path.join(self.xml_folder, xml_xml)

                if os.path.exists(mask_path):
                    if os.path.exists(xml_path):
                        valid_files.append(base)
                        breed, number = base.rsplit('_', 1)
                        unq_breeds.add(breed)
        
        breeds= list(unq_breeds)
        self.classes = sorted(breeds)
        self.class_to_index ={category: i for i, category in enumerate(self.classes)}
        return valid_files
    
    def _data_split(self,valid_files: list):
        random.Random(42).shuffle(valid_files)
        temp = 0.8 * len(valid_files)
        index = int(temp)
        if self.split =="train":
            self.files = valid_files[:index]
        elif self.split == "val":
            self.files = valid_files[index:]

    def _augment_data(self):
        normalize = A.Normalize(mean = (0.485, 0.456,0.406),std = (0.229, 0.224, 0.225))
        bbox = A.BboxParams(format = 'pascal_voc',label_fields= ['class_labels'])
        if(self.split=="train"):
            return A.Compose([
                A.Resize(height = self.input_image_size, width = self.input_image_size),
                A.HorizontalFlip(p = 0.5),
                A.ShiftScaleRotate(shift_limit = 0.05, scale_limit = 0.05, rotate_limit = 15, p = 0.4),
                A.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2, hue = 0.1, p = 0.5), 
                normalize
            ], bbox_params = bbox)
        else:
            return A.Compose([
                A.Resize(height = self.input_image_size, width = self.input_image_size),
                normalize
            ], bbox_params = bbox)

    def __len__(self):
        return len(self.files)
    def __getitem__(self, index: int):
        file_id = self.files[index]

        image_path = os.path.join(self.img_folder, f"{file_id}.jpg")
        raw_img = plt.imread(image_path)
        if raw_img.ndim == 2:
            raw_img = np.repeat(raw_img[:, :, np.newaxis], 3, axis=2)
        elif raw_img.shape[-1] == 4:
            raw_img = raw_img[..., :3]

        mask_filepath = os.path.join(self.trimaps_folder, f"{file_id}.png")
        raw_mask = plt.imread(mask_filepath)
        if raw_mask.dtype.kind == 'f':
            raw_mask = (raw_mask * 255.0).round().astype(np.uint8)
        raw_mask = raw_mask.astype(np.int64) - 1

        xml_filepath = os.path.join(self.xml_folder, f"{file_id}.xml")
        xml_root = ET.parse(xml_filepath).getroot()
        bounding_box = xml_root.find('object').find('bndbox')
        
        coords = ['xmin', 'ymin', 'xmax', 'ymax']
        voc_box = [float(bounding_box.find(coord).text) for coord in coords]
        breed_label = file_id.rsplit('_', 1)[0]
        numeric_class = self.class_to_index[breed_label]
        tranformed = self.transform(image = raw_img, mask = raw_mask, bboxes = [voc_box], class_labels = [numeric_class])
        final_img = tranformed['image']
        final_mask = tranformed['mask']
        x_min, y_min, x_max, y_max = tranformed['bboxes'][0]

        bbox = ((x_max - x_min, y_max-y_min, x_min + (x_max - x_min) / 2.0, y_min + (y_max-y_min)/2.0))
        formatted_bbox = [bbox[2], bbox[3], bbox[0], bbox[1]]

        img_tensor = torch.from_numpy(np.transpose(final_img, (2,0,1))).float()
        mask_tensor = torch.tensor(final_mask, dtype=torch.long)
        class_tensor = torch.tensor(numeric_class, dtype=torch.long)
        bbox_tensor = torch.tensor(formatted_bbox, dtype=torch.float32)

        return img_tensor, class_tensor, bbox_tensor, mask_tensor

