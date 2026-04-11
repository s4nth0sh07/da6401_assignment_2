"""Training entrypoint for Multi-Task Visual Perception Pipeline
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os

# Import your custom modules
from data.pets_dataset import OxfordIIITPetDataset
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from losses.iou_loss import IoULoss

def get_dataloaders(batch_size=32):
    """Loads dataset utilizing the internal split and augmentation logic."""
    print("Loading Augmented Datasets...")
    
    # Initialize separate datasets to trigger the correct Albumentations pipelines
    train_dataset = OxfordIIITPetDataset(root_directory='./dataset', split='train')
    val_dataset = OxfordIIITPetDataset(root_directory='./dataset', split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader

def train_classifier(train_loader, val_loader, device, num_epochs=10):
    print("\n--- Starting Task 1: Training Classifier ---")
    model = VGG11Classifier(num_classes=37, in_channels=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4) # Added weight decay here too!
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels, _, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        val_acc = correct / total
        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {running_loss/len(train_loader):.4f} | Val Accuracy: {val_acc:.4f}")
        scheduler.step(val_acc)
        # Save Checkpoint per checkpoints.md instructions
        if val_acc > best_acc:
            best_acc = val_acc
            print(f"🌟 New best classifier! Saving classifier.pth...")
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "best_metric": best_acc,
            }, "classifier.pth")

def train_localizer(train_loader, val_loader, device, num_epochs=10):
    print("\n--- Starting Task 2: Training Localizer ---")
    model = VGG11Localizer(in_channels=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # EXACTLY AS REQUESTED: MSE + Custom IoU Loss
    mse_criterion = nn.MSELoss()
    iou_criterion = IoULoss(reduction="mean")
    
    best_loss = float('inf') # For loss, lower is better
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for images, _, bboxes, _ in train_loader:
            images, bboxes = images.to(device), bboxes.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Combine losses
            loss_mse = mse_criterion(outputs, bboxes)
            loss_iou = iou_criterion(outputs, bboxes)
            loss = loss_mse + loss_iou
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, _, bboxes, _ in val_loader:
                images, bboxes = images.to(device), bboxes.to(device)
                outputs = model(images)
                loss = mse_criterion(outputs, bboxes) + iou_criterion(outputs, bboxes)
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {running_loss/len(train_loader):.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            print(f"🌟 New best localizer! Saving localizer.pth...")
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "best_metric": best_loss,
            }, "localizer.pth")

def train_segmentation(train_loader, val_loader, device, num_epochs=10):
    print("\n--- Starting Task 3: Training U-Net Segmentation ---")
    model = VGG11UNet(num_classes=3, in_channels=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # CrossEntropy is standard for multi-class semantic segmentation
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for images, _, _, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Validation (Pixel Accuracy)
        model.eval()
        correct_pixels, total_pixels = 0, 0
        with torch.no_grad():
            for images, _, _, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                
                total_pixels += masks.numel()
                correct_pixels += (predicted == masks).sum().item()
                
        pixel_acc = correct_pixels / total_pixels
        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {running_loss/len(train_loader):.4f} | Val Pixel Acc: {pixel_acc:.4f}")
        
        if pixel_acc > best_acc:
            best_acc = pixel_acc
            print(f"🌟 New best U-Net! Saving unet.pth...")
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "best_metric": best_acc,
            }, "unet.pth")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Hardware Accel: Using {device}")
    
    # 1. Load Data
    train_loader, val_loader = get_dataloaders(batch_size=16) # Lower batch size if you run out of RAM
    
    # 2. Train Models
    train_classifier(train_loader, val_loader, device, num_epochs=70)
    # train_localizer(train_loader, val_loader, device, num_epochs=70)
    # train_segmentation(train_loader, val_loader, device, num_epochs=25)
    
    print("\n🎉 All training complete! Checkpoints saved.")