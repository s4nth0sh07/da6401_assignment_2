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

def batch_box_iou(box1, box2):
    x1_1, y1_1 = box1[:, 0] - box1[:, 2] / 2, box1[:, 1] - box1[:, 3] / 2
    x2_1, y2_1 = box1[:, 0] + box1[:, 2] / 2, box1[:, 1] + box1[:, 3] / 2
    
    x1_2, y1_2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 1] - box2[:, 3] / 2
    x2_2, y2_2 = box2[:, 0] + box2[:, 2] / 2, box2[:, 1] + box2[:, 3] / 2
    
    inter_x1 = torch.max(x1_1, x1_2)
    inter_y1 = torch.max(y1_1, y1_2)
    inter_x2 = torch.min(x2_1, x2_2)
    inter_y2 = torch.min(y2_1, y2_2)
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    union_area = box1_area + box2_area - inter_area
    return inter_area / torch.clamp(union_area, min=1e-6)

def get_transforms(input_size: int = 224):

    bbox_params = A.BboxParams(
        format="pascal_voc",
        label_fields=["class_labels"],
        clip=True,               
        min_visibility=0.1,      
    )

    train_transform = A.Compose([
        A.Resize(height=input_size, width=input_size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.4),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=bbox_params)

    val_transform = A.Compose([
        A.Resize(height=input_size, width=input_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=bbox_params)

    return train_transform, val_transform

def get_dataloaders(batch_size: int = 32):
    print("Loading datasets...")
    train_transform, val_transform = get_transforms()

    full_train_dataset = OxfordIIITPetDataset(
        root_directory="./dataset",
        transforms=train_transform,
    )

    val_size   = int(0.2 * len(full_train_dataset))
    train_size = len(full_train_dataset) - val_size

    generator = torch.Generator().manual_seed(42)
    indices       = torch.randperm(len(full_train_dataset), generator=generator).tolist()
    train_indices = indices[:train_size]
    val_indices   = indices[train_size:]

    train_data = Subset(full_train_dataset, train_indices)

    full_val_dataset = OxfordIIITPetDataset(
        root_directory="./dataset",
        transforms=val_transform,
    )
    val_data = Subset(full_val_dataset, val_indices)

    print(f"Total: {len(full_train_dataset)} | Train: {len(train_data)} | Val: {len(val_data)}")

    use_pin_memory  = torch.cuda.is_available()
    optimal_workers = min(4, os.cpu_count())

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        num_workers=optimal_workers, pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False,
        num_workers=optimal_workers, pin_memory=use_pin_memory,
    )
    return train_loader, val_loader

def train_classifier(train_loader, val_loader, device, num_epochs: int = 10):
    print("\n--- Starting Task 1: Training Classifier ---")

    model     = VGG11Classifier(num_classes=37, in_channels=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = 0.0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        all_train_preds, all_train_labels = [], []

        for images, labels, _, _ in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_train_preds.extend(preds.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())

        train_f1 = f1_score(all_train_labels, all_train_preds, average="macro")

        model.eval()
        all_val_preds, all_val_labels = [], []

        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds   = torch.argmax(outputs, dim=1)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        val_f1 = f1_score(all_val_labels, all_val_preds, average="macro")

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {running_loss/len(train_loader):.4f} | "
            f"Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f}"
        )
        scheduler.step(val_f1)  

        if val_f1 > best_f1:
            best_f1 = val_f1
            print(f"  --> New best classifier! (Val F1: {best_f1:.4f}) Saving classifier.pth...")
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_f1},
                "classifier.pth",
            )


def train_localizer(train_loader, val_loader, device, num_epochs: int = 10):
    print("\n--- Starting Task 2: Training Localizer ---")

    model = VGG11Localizer(in_channels=3).to(device)
    if os.path.exists("classifier.pth"):
        print("Loading pre-trained encoder weights from classifier.pth...")
        checkpoint = torch.load("classifier.pth", map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        encoder_weights = {k: v for k, v in state_dict.items() if k.startswith("encoder.")}
        model.load_state_dict(encoder_weights, strict=False)
    else:
        print("Warning: classifier.pth not found. Training from scratch.")

    for param in model.encoder.parameters():
        param.requires_grad = False

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())

    optimizer     = optim.Adam(trainable_params, lr=1e-4)
    mse_criterion = nn.MSELoss()
    iou_criterion = IoULoss(reduction="mean")

    best_map = 0.0 

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, _, bboxes, _ in train_loader:
            images, bboxes = images.to(device), bboxes.to(device)

            optimizer.zero_grad()
            outputs  = model(images)
            loss     = mse_criterion(outputs, bboxes) + iou_criterion(outputs, bboxes)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct_boxes_50 = 0
        total_boxes = 0
        
        with torch.no_grad():
            for images, _, bboxes, _ in val_loader:
                images, bboxes = images.to(device), bboxes.to(device)
                outputs = model(images)
                
                iou = batch_box_iou(outputs, bboxes)
                correct_boxes_50 += (iou >= 0.5).sum().item()
                total_boxes += bboxes.size(0)

        val_map = correct_boxes_50 / total_boxes

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {running_loss/len(train_loader):.4f} | Val mAP (AP50): {val_map:.4f}"
        )

        if val_map > best_map:
            best_map = val_map
            print(f"  --> New best localizer! (Val mAP: {best_map:.4f}) Saving localizer.pth...")
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_map},
                "localizer.pth",
            )


def train_segmentation(train_loader, val_loader, device, num_epochs: int = 10):
    print("\n--- Starting Task 3: Training U-Net Segmentation ---")

    model = VGG11UNet(num_classes=3, in_channels=3).to(device)

    if os.path.exists("classifier.pth"):
        print("Loading pre-trained encoder weights from classifier.pth...")
        checkpoint = torch.load("classifier.pth", map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        
        encoder_weights = {k: v for k, v in state_dict.items() if k.startswith("encoder.")}
        model.load_state_dict(encoder_weights, strict=False)
    else:
        print("Warning: classifier.pth not found. Training from scratch.")

    for param in model.encoder.parameters():
        param.requires_grad = False

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = optim.Adam(trainable_params, lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_dice = 0.0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, _, _, masks in train_loader:
            images = images.to(device)
            masks  = torch.clamp(masks.to(device).long(), min=0, max=2)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        val_intersection = torch.zeros(3).to(device)
        val_union = torch.zeros(3).to(device)
        
        with torch.no_grad():
            for images, _, _, masks in val_loader:
                images = images.to(device)
                masks  = torch.clamp(masks.to(device).long(), min=0, max=2)
                outputs = model(images)
                
                preds = torch.argmax(outputs, dim=1)
                for c in range(3):
                    pred_c = (preds == c)
                    target_c = (masks == c)
                    val_intersection[c] += (pred_c & target_c).sum().float()
                    val_union[c] += pred_c.sum().float() + target_c.sum().float()

        dice_per_class = (2.0 * val_intersection + 1e-6) / (val_union + 1e-6)
        macro_dice = dice_per_class.mean().item()

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {running_loss/len(train_loader):.4f} | Val Dice Score: {macro_dice:.4f}"
        )

        if macro_dice > best_dice:
            best_dice = macro_dice
            print(f"  --> New best U-Net! (Val Dice: {best_dice:.4f}) Saving unet.pth...")
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_dice},
                "unet.pth",
            )

if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Hardware Accel: Using {device}")

    train_loader, val_loader = get_dataloaders(batch_size=16)
    train_classifier(train_loader, val_loader, device, num_epochs=100)
    train_localizer(train_loader, val_loader, device, num_epochs=70)
    train_segmentation(train_loader, val_loader, device, num_epochs=25)

    print("\nAll training complete! Checkpoints saved.")