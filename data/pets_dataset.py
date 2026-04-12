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

        self.transforms =transforms
        self.img_folder=os.path.join(root_directory, "images")
        self.trimaps_folder=os.path.join(root_directory, "annotations", "trimaps")
        self.xml_folder= os.path.join(root_directory, "annotations", "xmls")
        split_file = os.path.join(root_directory, "annotations", "trainval.txt")
        self.files= self._fill_from_split(split_file)

    def _parse_split_file(self, split_file: str):
        entries = []
        with open(split_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    continue
                parts = line.split()
                temp_class = int(parts[1]) - 1
                entries.append((parts[0], temp_class))
        return entries

    def _filter_valid_samples(self, entries):
        valid = []
        for filename, class_id in entries:
            all_exist = all([
                os.path.exists(os.path.join(self.img_folder,f"{filename}.jpg")),
                os.path.exists(os.path.join(self.trimaps_folder,f"{filename}.png")),
                os.path.exists(os.path.join(self.xml_folder,f"{filename}.xml")),
            ])
            if all_exist:
                valid.append({"filename": filename, "class_id": class_id})
        return valid

    def _fill_from_split(self, split_file: str):
        entries = self._parse_split_file(split_file)
        samples = self._filter_valid_samples(entries)
        print(f"Loaded {len(samples)} valid samples from official trainval.txt")
        return samples

    def __len__(self):
        return len(self.files)

    def _load_raw_data(self, file_id):
        temp_image = Image.open(os.path.join(self.img_folder,f"{file_id}.jpg")).convert("RGB")
        img= np.array(temp_image)
        temp_trimap = Image.open(os.path.join(self.trimaps_folder,f"{file_id}.png"))
        mask= np.array(temp_trimap, dtype=np.int64) - 1

        temp_tree = ET.parse(os.path.join(self.xml_folder, f"{file_id}.xml")).getroot()
        temp_object= temp_tree.find("object")
        bndbox =temp_object.find("bndbox")
        corners =[float(bndbox.find(coord).text) for coord in ("xmin", "ymin", "xmax", "ymax")]

        return img, mask, corners

    def _corners_to_cxcywh(self, corners):
        #[xmin, ymin, xmax, ymax] to [cx, cy, w, h]
        x0, y0, x1, y1 = corners
        half_w = (x1 - x0) / 2.0
        half_h = (y1 - y0) / 2.0
        cx = x0 + half_w
        cy = y0 + half_h
        return torch.tensor([cx, cy, half_w*2, half_h*2], dtype=torch.float32)

    def _add_transforms(self, img, mask, corners, class_id):
        out= self.transforms(image=img, mask=mask, bboxes=[corners], class_labels=[class_id])
        temp_image = out["image"]
        img_t= temp_image.float()
        temp_mask = out["mask"]
        mask_t= temp_mask.long() if isinstance(temp_mask, torch.Tensor) \
                    else torch.tensor(temp_mask, dtype=torch.long)
        bbox_t= self._corners_to_cxcywh(list(out["bboxes"][0]))
        return img_t, mask_t, bbox_t

    def _to_tensors(self, img, mask, corners):
        temp_image = np.transpose(img, (2, 0, 1))
        img_t  = torch.from_numpy(temp_image).float()
        mask_t = torch.tensor(mask, dtype=torch.long)
        bbox_t = self._corners_to_cxcywh(corners)
        return img_t, mask_t, bbox_t

    def __getitem__(self, index: int):
        sample   = self.files[index]
        file_id  = sample["filename"]
        class_id = sample["class_id"]
        img, mask, corners = self._load_raw_data(file_id)

        if self.transforms:
            img_tensor,mask_tensor,bbox_tensor= self._add_transforms(img, mask, corners, class_id)
        else:
            img_tensor,mask_tensor,bbox_tensor= self._to_tensors(img, mask, corners)

        class_tensor= torch.tensor(class_id, dtype=torch.long)
        return img_tensor, class_tensor, bbox_tensor, mask_tensor