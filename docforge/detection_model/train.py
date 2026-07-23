import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from model import DocForgeDetector

# Configuration
DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
CHECKPOINT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "checkpoints"))
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Map labels to indices
LABEL_MAP = {
    "authentic": 0,
    "copy_move": 1,
    "spliced": 2,
    "font_mismatch": 3
}

class DocForgeDataset(Dataset,):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_path"])
        image = Image.open(img_path).convert("RGB")
        
        # Original size of card is 600x400
        w, h = 600, 400
        
        # Normalize bbox coordinates to [0, 1]
        x1 = float(row["bbox_x1"]) / w
        y1 = float(row["bbox_y1"]) / h
        x2 = float(row["bbox_x2"]) / w
        y2 = float(row["bbox_y2"]) / h
        
        bbox = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
        label_str = row["label"]
        label_idx = LABEL_MAP.get(label_str, 0)
        
        if self.transform:
            image = self.transform(image)
            
        return image, label_idx, bbox

def main():
    print(f"Training on device: {DEVICE}")
    
    # Custom Augmentations mimicking real-world mobile capture noise
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = DocForgeDataset(
        csv_file=os.path.join(DATASET_DIR, "train.csv"),
        img_dir=DATASET_DIR,
        transform=train_transforms
    )
    
    val_dataset = DocForgeDataset(
        csv_file=os.path.join(DATASET_DIR, "val.csv"),
        img_dir=DATASET_DIR,
        transform=val_transforms
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Load model
    model = DocForgeDetector(backbone_name="resnet18", pretrained=True).to(DEVICE)
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_bbox = nn.SmoothL1Loss(reduction='none') # Masked reduction manually
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    best_val_loss = float("inf")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_cls_loss = 0.0
        train_bbox_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels, bboxes in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            bboxes = bboxes.to(DEVICE)
            
            optimizer.zero_grad()
            
            logits, pred_bboxes = model(images)
            
            # Classification Loss
            loss_cls = criterion_cls(logits, labels)
            
            # Masked Bounding Box Loss: only compute for tampered images (labels 1, 2, 3)
            # labels > 0 indicates copy_move, spliced, font_mismatch
            mask = (labels > 0).float().unsqueeze(1) # [batch_size, 1]
            raw_bbox_loss = criterion_bbox(pred_bboxes, bboxes)
            loss_bbox = (raw_bbox_loss * mask).mean()
            
            # Combine losses
            loss = loss_cls + 2.0 * loss_bbox
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            train_cls_loss += loss_cls.item() * images.size(0)
            train_bbox_loss += loss_bbox.item() * images.size(0)
            
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        epoch_loss = train_loss / total
        epoch_acc = correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_cls_loss = 0.0
        val_bbox_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels, bboxes in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                bboxes = bboxes.to(DEVICE)
                
                logits, pred_bboxes = model(images)
                loss_cls = criterion_cls(logits, labels)
                mask = (labels > 0).float().unsqueeze(1)
                raw_bbox_loss = criterion_bbox(pred_bboxes, bboxes)
                loss_bbox = (raw_bbox_loss * mask).mean()
                
                loss = loss_cls + 2.0 * loss_bbox
                
                val_loss += loss.item() * images.size(0)
                val_cls_loss += loss_cls.item() * images.size(0)
                val_bbox_loss += loss_bbox.item() * images.size(0)
                
                _, predicted = logits.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | "
              f"Train Loss: {epoch_loss:.4f} (Cls: {train_cls_loss/total:.4f}, BBox: {train_bbox_loss/total:.4f}) | "
              f"Train Acc: {epoch_acc*100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | "
              f"Val Acc: {epoch_val_acc*100:.2f}%")
              
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            checkpoint_path = os.path.join(CHECKPOINT_DIR, "detector.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"--> Saved best model checkpoint to {checkpoint_path}")
            
    print("Training finished!")

if __name__ == "__main__":
    main()
