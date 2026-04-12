"""Dataset for Oxford-IIIT Pet."""

import os
import xml.etree.ElementTree as ET
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


class OxfordIIITPetDataset(Dataset):
    """Oxford-IIIT Pet multi-task dataset loader."""

    def __init__(self, root_directory: str, transforms=None):
        super().__init__()

        self.transforms     = transforms
        self.img_folder     = os.path.join(root_directory, "images")
        self.trimaps_folder = os.path.join(root_directory, "annotations", "trimaps")
        self.xml_folder     = os.path.join(root_directory, "annotations", "xmls")
        split_file  = os.path.join(root_directory, "annotations", "trainval.txt")
        self.files  = self._load_from_split(split_file)

    def _load_from_split(self, split_file: str):
        samples = []

        with open(split_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts    = line.split()
                filename = parts[0]
                class_id = int(parts[1]) - 1   

                img_path  = os.path.join(self.img_folder,    f"{filename}.jpg")
                mask_path = os.path.join(self.trimaps_folder, f"{filename}.png")
                xml_path  = os.path.join(self.xml_folder,     f"{filename}.xml")

                if os.path.exists(img_path) and os.path.exists(mask_path) and os.path.exists(xml_path):
                    samples.append({
                        "filename": filename,
                        "class_id": class_id,
                    })

        print(f"Loaded {len(samples)} valid samples from official trainval.txt")
        return samples

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index: int):
        sample   = self.files[index]
        file_id  = sample["filename"]
        class_id = sample["class_id"]

        image_path = os.path.join(self.img_folder, f"{file_id}.jpg")
        raw_img    = np.array(Image.open(image_path).convert("RGB"))

        mask_path = os.path.join(self.trimaps_folder, f"{file_id}.png")
        raw_mask  = np.array(Image.open(mask_path), dtype=np.int64) - 1 
        xml_path = os.path.join(self.xml_folder, f"{file_id}.xml")
        bndbox   = ET.parse(xml_path).getroot().find("object").find("bndbox")
        voc_box  = [float(bndbox.find(c).text) for c in ("xmin", "ymin", "xmax", "ymax")]

        if self.transforms:
            out = self.transforms(
                image=raw_img,
                mask=raw_mask,
                bboxes=[voc_box],
                class_labels=[class_id],
            )
            final_img  = out["image"]       
            final_mask = out["mask"]        
            x_min, y_min, x_max, y_max = out["bboxes"][0]
        else:
            final_img  = torch.from_numpy(np.transpose(raw_img, (2, 0, 1))).float()
            final_mask = torch.tensor(raw_mask, dtype=torch.long)
            x_min, y_min, x_max, y_max = voc_box

        x_center    = (x_min + x_max) / 2.0
        y_center    = (y_min + y_max) / 2.0
        width       = x_max - x_min
        height      = y_max - y_min
        bbox_tensor = torch.tensor([x_center, y_center, width, height], dtype=torch.float32)
        img_tensor   = final_img.float()
        mask_tensor  = final_mask.long() if isinstance(final_mask, torch.Tensor) \
                       else torch.tensor(final_mask, dtype=torch.long)
        class_tensor = torch.tensor(class_id, dtype=torch.long)

        return img_tensor, class_tensor, bbox_tensor, mask_tensor