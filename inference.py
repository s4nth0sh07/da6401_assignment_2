"""Inference and evaluation
"""

"""
inference.py
Executes training and W&B logging WITHOUT modifying train.py.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
import wandb

from train import get_dataloaders, batch_box_iou
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from losses.iou_loss import IoULoss

def wandb_train_classifier(train_loader, val_loader, device, num_epochs=15):
    print("\n--- Task 1: Classifier (W&B Enabled) ---")
    model = VGG11Classifier(num_classes=37, in_channels=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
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
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_train_preds.extend(preds.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_f1 = f1_score(all_train_labels, all_train_preds, average="macro")

        model.eval()
        val_running_loss = 0.0
        all_val_preds, all_val_labels = [], []

        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()
                
                preds = torch.argmax(outputs, dim=1)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        val_loss = val_running_loss / len(val_loader)
        val_f1 = f1_score(all_val_labels, all_val_preds, average="macro")

        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}")
        
        # LOG TASK 1 METRICS
        wandb.log({
            "Task1_Classification/Train_Loss": train_loss,
            "Task1_Classification/Val_Loss": val_loss,
            "Task1_Classification/Train_F1": train_f1,
            "Task1_Classification/Val_F1": val_f1,
            "epoch": epoch + 1
        })

        scheduler.step(val_f1)  
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_f1}, "classifier.pth")

def wandb_train_localizer(train_loader, val_loader, device, num_epochs=15):
    print("\n--- Task 2: Localizer (W&B Enabled) ---")
    model = VGG11Localizer(in_channels=3).to(device)
    if os.path.exists("classifier.pth"):
        checkpoint = torch.load("classifier.pth", map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        encoder_weights = {k: v for k, v in state_dict.items() if k.startswith("encoder.")}
        model.load_state_dict(encoder_weights, strict=False)

    for param in model.encoder.parameters():
        param.requires_grad = False

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=1e-4)
    mse_criterion = nn.MSELoss()
    iou_criterion = IoULoss(reduction="mean")
    best_iou = 0.0 

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_iou_sum, train_boxes = 0.0, 0

        for images, _, bboxes, _ in train_loader:
            images, bboxes = images.to(device), bboxes.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = mse_criterion(outputs, bboxes) + iou_criterion(outputs, bboxes)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            ious = batch_box_iou(outputs, bboxes)
            train_iou_sum += ious.sum().item()
            train_boxes += bboxes.size(0)

        train_loss = running_loss / len(train_loader)
        train_mean_iou = train_iou_sum / train_boxes

        model.eval()
        val_running_loss = 0.0
        val_iou_sum, val_boxes = 0.0, 0
        
        with torch.no_grad():
            for images, _, bboxes, _ in val_loader:
                images, bboxes = images.to(device), bboxes.to(device)
                outputs = model(images)
                loss = mse_criterion(outputs, bboxes) + iou_criterion(outputs, bboxes)
                val_running_loss += loss.item()
                
                ious = batch_box_iou(outputs, bboxes)
                val_iou_sum += ious.sum().item()
                val_boxes += bboxes.size(0)

        val_loss = val_running_loss / len(val_loader)
        val_mean_iou = val_iou_sum / val_boxes

        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train IoU: {train_mean_iou:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_mean_iou:.4f}")

        # LOG TASK 2 METRICS
        wandb.log({
            "Task2_Localization/Train_Loss": train_loss,
            "Task2_Localization/Val_Loss": val_loss,
            "Task2_Localization/Train_IoU": train_mean_iou,
            "Task2_Localization/Val_IoU": val_mean_iou,
            "epoch": epoch + 1
        })

        if val_mean_iou > best_iou:
            best_iou = val_mean_iou
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_iou}, "localizer.pth")

def wandb_train_segmentation(train_loader, val_loader, device, num_epochs=15):
    print("\n--- Task 3: U-Net Segmentation (W&B Enabled) ---")
    model = VGG11UNet(num_classes=3, in_channels=3).to(device)

    if os.path.exists("classifier.pth"):
        checkpoint = torch.load("classifier.pth", map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        encoder_weights = {k: v for k, v in state_dict.items() if k.startswith("encoder.")}
        model.load_state_dict(encoder_weights, strict=False)

    for param in model.encoder.parameters():
        param.requires_grad = False

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_dice = 0.0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_intersection = torch.zeros(3).to(device)
        train_union = torch.zeros(3).to(device)

        for images, _, _, masks in train_loader:
            images = images.to(device)
            masks = torch.clamp(masks.to(device).long(), min=0, max=2)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            preds = torch.argmax(outputs, dim=1)
            for c in range(3):
                pred_c = (preds == c)
                target_c = (masks == c)
                train_intersection[c] += (pred_c & target_c).sum().float()
                train_union[c] += pred_c.sum().float() + target_c.sum().float()

        train_loss = running_loss / len(train_loader)
        train_dice_per_class = (2.0 * train_intersection + 1e-6) / (train_union + 1e-6)
        train_macro_dice = train_dice_per_class.mean().item()

        model.eval()
        val_running_loss = 0.0
        val_intersection = torch.zeros(3).to(device)
        val_union = torch.zeros(3).to(device)
        
        with torch.no_grad():
            for images, _, _, masks in val_loader:
                images = images.to(device)
                masks = torch.clamp(masks.to(device).long(), min=0, max=2)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_running_loss += loss.item()
                
                preds = torch.argmax(outputs, dim=1)
                for c in range(3):
                    pred_c = (preds == c)
                    target_c = (masks == c)
                    val_intersection[c] += (pred_c & target_c).sum().float()
                    val_union[c] += pred_c.sum().float() + target_c.sum().float()

        val_loss = val_running_loss / len(val_loader)
        val_dice_per_class = (2.0 * val_intersection + 1e-6) / (val_union + 1e-6)
        val_macro_dice = val_dice_per_class.mean().item()

        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train Dice: {train_macro_dice:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_macro_dice:.4f}")

        # LOG TASK 3 METRICS
        wandb.log({
            "Task3_Segmentation/Train_Loss": train_loss,
            "Task3_Segmentation/Val_Loss": val_loss,
            "Task3_Segmentation/Train_Dice": train_macro_dice,
            "Task3_Segmentation/Val_Dice": val_macro_dice,
            "epoch": epoch + 1
        })

        if val_macro_dice > best_dice:
            best_dice = val_macro_dice
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "best_metric": best_dice}, "unet.pth")

if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Hardware Accel: Using {device}")
    
    # Initialize a single W&B run to capture everything
    wandb.init(project="da6401-assignment-2", name="Task2.8_All_Metrics_Run")

    # Get the dataloaders from your untouched train.py
    train_loader, val_loader = get_dataloaders(batch_size=16)
    
    # Running 15 epochs per task to ensure it easily finishes within your 3-hour limit
    wandb_train_classifier(train_loader, val_loader, device, num_epochs=15)
    wandb_train_localizer(train_loader, val_loader, device, num_epochs=15)
    wandb_train_segmentation(train_loader, val_loader, device, num_epochs=15)

    wandb.finish()
    print("\nAll training complete! Checkpoints saved and W&B logged.")