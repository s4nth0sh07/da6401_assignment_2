"""Training entrypoint for Multi-Task Visual Perception Pipeline."""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score
from data.pets_dataset import OxfordIIITPetDataset
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from losses.iou_loss import IoULoss


def _corners_from_cxcywh(box):
    temp_cx, temp_cy, temp_w, temp_h = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
    half_w = temp_w / 2
    half_h = temp_h / 2
    x1 = temp_cx - half_w
    y1 = temp_cy - half_h
    x2 = temp_cx + half_w
    y2 = temp_cy + half_h
    return x1, y1, x2, y2

def _compute_intersection(x1_a, y1_a, x2_a, y2_a, x1_b, y1_b, x2_b, y2_b):
    temp_ix1 = torch.max(x1_a, x1_b)
    temp_iy1 = torch.max(y1_a, y1_b)
    temp_ix2 = torch.min(x2_a, x2_b)
    temp_iy2 = torch.min(y2_a, y2_b)
    iw = torch.clamp(temp_ix2 - temp_ix1, min=0)
    ih = torch.clamp(temp_iy2 - temp_iy1, min=0)
    temp_inter = iw * ih
    return temp_inter

def batch_box_iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = _corners_from_cxcywh(box1)
    x1_2, y1_2, x2_2, y2_2 = _corners_from_cxcywh(box2)
    temp_inter_area = _compute_intersection(x1_1, y1_1, x2_1, y2_1,x1_2, y1_2, x2_2, y2_2)
    area1= (x2_1 - x1_1) * (y2_1 - y1_1)
    area2= (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - temp_inter_area
    temp_clamped = torch.clamp(union, min=1e-6)
    iou= temp_inter_area / temp_clamped
    return iou


def _build_train_transform(input_size, bbox_params):
    resize= A.Resize(height=input_size, width=input_size)
    flip= A.HorizontalFlip(p=0.5)
    temp_affine= A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.4)
    temp_jitter= A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5)
    norm= A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    temp_totensor= ToTensorV2()
    return A.Compose([resize, flip, temp_affine, temp_jitter, norm, temp_totensor],
                     bbox_params=bbox_params)

def _build_val_transform(input_size, bbox_params):
    resize= A.Resize(height=input_size, width=input_size)
    norm= A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    temp_totensor = ToTensorV2()
    return A.Compose([resize, norm, temp_totensor], bbox_params=bbox_params)

def get_transforms(input_size: int = 224):
    temp_bbox_params = A.BboxParams(
        format="pascal_voc",
        label_fields=["class_labels"],
        clip=True,
        min_visibility=0.1,
    )
    train_transform = _build_train_transform(input_size, temp_bbox_params)
    val_transform = _build_val_transform(input_size, temp_bbox_params)
    return train_transform, val_transform


def _split_indices(total_size, val_fraction=0.2, seed=42):
    val_size= int(val_fraction * total_size)
    train_size= total_size - val_size
    temp_generator= torch.Generator().manual_seed(seed)
    temp_all= torch.randperm(total_size, generator=temp_generator).tolist()
    train_idx= temp_all[:train_size]
    val_idx = temp_all[train_size:]
    return train_idx, val_idx

def _build_loaders(train_data, val_data, batch_size):
    temp_pin= torch.cuda.is_available()
    temp_workers = min(4, os.cpu_count())
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        num_workers=temp_workers, pin_memory=temp_pin,
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False,
        num_workers=temp_workers, pin_memory=temp_pin,
    )
    return train_loader, val_loader

def get_dataloaders(batch_size: int = 32):
    print("Loading datasets...")
    train_transform, val_transform = get_transforms()

    full_train_dataset = OxfordIIITPetDataset(root_directory="./dataset", transforms=train_transform)
    temp_total_size= len(full_train_dataset)
    train_idx, val_idx = _split_indices(temp_total_size)
    train_data= Subset(full_train_dataset, train_idx)

    full_val_dataset = OxfordIIITPetDataset(root_directory="./dataset", transforms=val_transform)
    val_data = Subset(full_val_dataset, val_idx)

    print(f"Total: {temp_total_size} | Train: {len(train_data)} | Val: {len(val_data)}")
    return _build_loaders(train_data, val_data, batch_size)


def _load_encoder_weights(model, checkpoint_path, device):
    if os.path.exists(checkpoint_path):
        print(f"Loading pre-trained encoder weights from {checkpoint_path}...")
        temp_ckpt = torch.load(checkpoint_path, map_location=device)
        state= temp_ckpt.get("state_dict", temp_ckpt)
        temp_enc_w= {k: v for k, v in state.items() if k.startswith("encoder.")}
        model.load_state_dict(temp_enc_w, strict=False)
    else:
        print(f"Warning: {checkpoint_path} not found. Training from scratch.")

def _freeze_encoder(model):
    for param in model.encoder.parameters():
        param.requires_grad = False
    temp_trainable = filter(lambda p: p.requires_grad, model.parameters())
    return temp_trainable


def _run_classifier_train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    running_loss= 0.0
    all_preds= []
    all_labels= []
    for images, labels, _, _ in train_loader:
        temp_images  = images.to(device)
        temp_labels  = labels.to(device)
        optimizer.zero_grad()
        out          = model(temp_images)
        temp_ce_loss = criterion(out, temp_labels)
        temp_ce_loss.backward()
        optimizer.step()
        running_loss += temp_ce_loss.item()
        argmax        = torch.argmax(out, dim=1)
        all_preds.extend(argmax.cpu().numpy())
        all_labels.extend(temp_labels.cpu().numpy())
    train_f1 = f1_score(all_labels, all_preds, average="macro")
    return running_loss, train_f1

def _run_classifier_val_epoch(model, val_loader, device):
    model.eval()
    all_preds  = []
    all_labels = []
    with torch.no_grad():
        for images, labels, _, _ in val_loader:
            temp_images= images.to(device)
            temp_labels = labels.to(device)
            out= model(temp_images)
            argmax      = torch.argmax(out, dim=1)
            all_preds.extend(argmax.cpu().numpy())
            all_labels.extend(temp_labels.cpu().numpy())
    val_f1 = f1_score(all_labels, all_preds, average="macro")
    return val_f1

def train_classifier(train_loader, val_loader, device, num_epochs: int = 10):
    print("\n--- Starting Task 1: Training Classifier ---")
    model= VGG11Classifier(num_classes=37, in_channels=3).to(device)
    optimizer= optim.Adam(model.parameters(), lr=1e-4)
    scheduler= torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    criterion= nn.CrossEntropyLoss()
    best_f1= 0.0

    for epoch in range(num_epochs):
        running_loss, train_f1 = _run_classifier_train_epoch(model, train_loader, optimizer, criterion, device)
        val_f1= _run_classifier_val_epoch(model, val_loader, device)
        temp_avg_loss= running_loss / len(train_loader)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {temp_avg_loss:.4f} | "
            f"Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f}"
        )
        scheduler.step(val_f1)

        if val_f1 > best_f1:
            best_f1= val_f1
            temp_ckpt = {"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_f1}
            print(f"  --> New best classifier! (Val F1: {best_f1:.4f}) Saving classifier.pth...")
            torch.save(temp_ckpt, "classifier.pth")


def _run_localizer_train_epoch(model, train_loader, optimizer, mse_criterion, iou_criterion, device):
    model.train()
    running_loss = 0.0
    for images, _, bboxes, _ in train_loader:
        temp_images= images.to(device)
        temp_bboxes= bboxes.to(device)
        optimizer.zero_grad()
        out= model(temp_images)
        temp_mse= mse_criterion(out, temp_bboxes)
        temp_iou_loss = iou_criterion(out, temp_bboxes)
        combined= temp_mse + temp_iou_loss
        combined.backward()
        optimizer.step()
        running_loss += combined.item()
    return running_loss

def _run_localizer_val_epoch(model, val_loader, device):
    model.eval()
    correct = 0
    total   = 0
    with torch.no_grad():
        for images, _, bboxes, _ in val_loader:
            temp_images = images.to(device)
            temp_bboxes = bboxes.to(device)
            out= model(temp_images)
            temp_iou= batch_box_iou(out, temp_bboxes)
            hits= (temp_iou >= 0.5).sum().item()
            correct+= hits
            total+= temp_bboxes.size(0)
    val_map = correct /total
    return val_map

def train_localizer(train_loader, val_loader, device, num_epochs: int = 10):
    print("\n--- Starting Task 2: Training Localizer ---")
    model= VGG11Localizer(in_channels=3).to(device)
    _load_encoder_weights(model, "classifier.pth", device)
    temp_trainable = _freeze_encoder(model)
    optimizer= optim.Adam(temp_trainable, lr=1e-4)
    mse_criterion= nn.MSELoss()
    iou_criterion  = IoULoss(reduction="mean")
    best_map= 0.0

    for epoch in range(num_epochs):
        running_loss= _run_localizer_train_epoch(model, train_loader, optimizer, mse_criterion, iou_criterion, device)
        val_map = _run_localizer_val_epoch(model, val_loader, device)
        temp_avg_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {temp_avg_loss:.4f} | Val mAP (AP50): {val_map:.4f}"
        )

        if val_map > best_map:
            best_map  = val_map
            temp_ckpt = {"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_map}
            print(f"  --> New best localizer! (Val mAP: {best_map:.4f}) Saving localizer.pth...")
            torch.save(temp_ckpt, "localizer.pth")


def _run_segmentation_train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for images, _, _, masks in train_loader:
        temp_images= images.to(device)
        temp_masks= torch.clamp(masks.to(device).long(), min=0, max=2)
        optimizer.zero_grad()
        out= model(temp_images)
        temp_ce_loss = criterion(out, temp_masks)
        temp_ce_loss.backward()
        optimizer.step()
        running_loss += temp_ce_loss.item()
    return running_loss

def _run_segmentation_val_epoch(model, val_loader, device):
    model.eval()
    intersection = torch.zeros(3).to(device)
    union= torch.zeros(3).to(device)
    with torch.no_grad():
        for images, _, _, masks in val_loader:
            temp_images = images.to(device)
            temp_masks  = torch.clamp(masks.to(device).long(), min=0, max=2)
            out= model(temp_images)
            preds= torch.argmax(out, dim=1)
            for c in range(3):
                temp_pred_c= (preds == c)
                temp_target_c = (temp_masks == c)
                temp_and= (temp_pred_c & temp_target_c).sum().float()
                sum_p= temp_pred_c.sum().float()
                sum_t= temp_target_c.sum().float()
                intersection[c] += temp_and
                union[c]        += sum_p + sum_t
    temp_numer= 2.0 * intersection + 1e-6
    temp_denom= union + 1e-6
    dice = temp_numer / temp_denom
    macro_dice= dice.mean().item()
    return macro_dice

def train_segmentation(train_loader, val_loader, device, num_epochs: int = 10):
    print("\n--- Starting Task 3: Training U-Net Segmentation ---")
    model= VGG11UNet(num_classes=3, in_channels=3).to(device)
    _load_encoder_weights(model, "classifier.pth", device)
    temp_trainable= _freeze_encoder(model)
    optimizer= optim.Adam(temp_trainable, lr=1e-4)
    criterion= nn.CrossEntropyLoss()
    best_dice= 0.0

    for epoch in range(num_epochs):
        running_loss= _run_segmentation_train_epoch(model, train_loader, optimizer, criterion, device)
        macro_dice= _run_segmentation_val_epoch(model, val_loader, device)
        temp_avg_loss= running_loss / len(train_loader)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {temp_avg_loss:.4f} | Val Dice Score: {macro_dice:.4f}"
        )

        if macro_dice > best_dice:
            best_dice= macro_dice
            temp_ckpt= {"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_dice}
            print(f"  --> New best U-Net! (Val Dice: {best_dice:.4f}) Saving unet.pth...")
            torch.save(temp_ckpt, "unet.pth")


if __name__ == "__main__":
    temp_cuda = torch.cuda.is_available()
    temp_mps= torch.backends.mps.is_available()
    device= torch.device("cuda" if temp_cuda else "mps" if temp_mps else "cpu")
    print(f"Hardware Accel: Using {device}")

    train_loader, val_loader = get_dataloaders(batch_size=16)
    train_classifier(train_loader, val_loader, device, num_epochs=100)
    train_localizer(train_loader, val_loader, device, num_epochs=70)
    train_segmentation(train_loader, val_loader, device, num_epochs=30)

    print("\nAll training complete! Checkpoints saved.")