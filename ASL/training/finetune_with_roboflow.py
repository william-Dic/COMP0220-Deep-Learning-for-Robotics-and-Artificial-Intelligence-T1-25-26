"""
Fine-tune ASL model with collected data + Roboflow ASL Letters dataset
Combines all real-world collected data with the Roboflow dataset
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
from torchvision import transforms, models
import os
from PIL import Image
import glob
from tqdm import tqdm
import pandas as pd
import numpy as np
import json

class ASLDataset(Dataset):
    """ASL Dataset Class - Supports CSV format (Roboflow) and directory format"""
    def __init__(self, csv_path=None, data_dir=None, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        
        # ASL Sign MNIST mapping (for compatibility)
        self.label_to_letter = {
            0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f', 6: 'g', 7: 'h', 8: 'i',
            9: 'k', 10: 'l', 11: 'm', 12: 'n', 13: 'o', 14: 'p', 15: 'q', 16: 'r',
            17: 's', 18: 't', 19: 'u', 20: 'v', 21: 'w', 22: 'x', 23: 'y'
        }
        
        if csv_path and os.path.exists(csv_path):
            # Load from CSV (Roboflow format: filename, A, B, C, ..., Z)
            print(f"Loading dataset from CSV: {csv_path}")
            df = pd.read_csv(csv_path)
            
            # Get the directory containing the CSV file
            csv_dir = os.path.dirname(csv_path)
            
            # Get all letter columns (A-Z)
            letter_columns = [col for col in df.columns if col.isupper() and len(col) == 1]
            letter_columns = sorted(letter_columns)  # A, B, C, ..., Z
            
            # Create letter to index mapping (a-z excluding j and z, matching our model)
            # Our model uses: a-z excluding j and z (24 classes)
            valid_letters = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
            self.classes = valid_letters
            self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
            self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
            
            # Process each row
            for idx, row in df.iterrows():
                filename = row['filename']
                img_path = os.path.join(csv_dir, filename)
                
                if not os.path.exists(img_path):
                    continue
                
                # Find which letter this image belongs to (should be exactly one)
                label_found = None
                for letter in letter_columns:
                    if row[letter] == 1:
                        letter_lower = letter.lower()
                        # Only include letters we support (exclude j and z)
                        if letter_lower in self.class_to_idx:
                            label_found = self.class_to_idx[letter_lower]
                            break
                
                if label_found is not None:
                    self.images.append(img_path)
                    self.labels.append(label_found)
            
            print(f"Loaded {len(self.images)} images from CSV, {len(self.classes)} classes")
            
        elif data_dir:
            # Load from directory structure (collected data)
            self.data_dir = data_dir
            # Define classes: a-z (excluding j and z)
            self.classes = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
            self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
            self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
            
            print(f"Loading dataset from directory: {data_dir}")
            for class_name in self.classes:
                class_dir = os.path.join(data_dir, class_name)
                if os.path.exists(class_dir):
                    image_files = glob.glob(os.path.join(class_dir, "*.jpg"))
                    for img_path in image_files:
                        self.images.append(img_path)
                        self.labels.append(self.class_to_idx[class_name])
            
            print(f"Loaded {len(self.images)} images from directory, {len(self.classes)} classes")
        else:
            raise ValueError("Either csv_path or data_dir must be provided")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        label = self.labels[idx]
        img_path = self.images[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Failed to load image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class ASLClassifier(nn.Module):
    """ASL Classification Model - Based on ResNet18"""
    def __init__(self, num_classes=24):
        super(ASLClassifier, self).__init__()
        self.backbone = models.resnet18(pretrained=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

def finetune_model():
    """Fine-tune ASL Recognition Model with all collected data + Roboflow dataset"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Load pretrained model
    pretrained_model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\best_asl_model.pth"
    if not os.path.exists(pretrained_model_path):
        print(f"Error: Pretrained model not found {pretrained_model_path}")
        return
    
    print(f"Loading pretrained model from: {pretrained_model_path}")
    checkpoint = torch.load(pretrained_model_path, map_location=device)
    
    # Data paths
    # Collected real-world data
    collected_data_dir_1 = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real"
    collected_data_dir_2 = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_2"
    
    # Roboflow ASL Letters dataset (CSV format)
    roboflow_train_csv = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_letters\train\_classes.csv"
    roboflow_valid_csv = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_letters\valid\_classes.csv"
    
    # Data augmentation
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    print("\nLoading datasets...")
    
    # Load collected datasets (without transform first to get class mapping)
    collected_temp = ASLDataset(data_dir=collected_data_dir_1, transform=None)
    
    # Get class mapping from collected dataset
    class_mapping = collected_temp.idx_to_class
    num_classes = len(class_mapping)
    
    # Create a wrapper class to apply different transforms based on split
    class TransformWrapper(Dataset):
        def __init__(self, dataset, transform):
            self.dataset = dataset
            self.transform = transform
        
        def __len__(self):
            return len(self.dataset)
        
        def __getitem__(self, idx):
            image, label = self.dataset[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
    
    # Load all datasets with proper transforms
    collected_1 = ASLDataset(data_dir=collected_data_dir_1, transform=None)
    collected_2 = ASLDataset(data_dir=collected_data_dir_2, transform=None)
    roboflow_train = ASLDataset(csv_path=roboflow_train_csv, transform=None)
    roboflow_valid = ASLDataset(csv_path=roboflow_valid_csv, transform=None)
    
    # Combine all collected datasets
    collected_combined = ConcatDataset([collected_1, collected_2])
    
    # Split collected data: 80% train, 20% val (with fixed seed for reproducibility)
    collected_size = len(collected_combined)
    collected_train_size = int(0.8 * collected_size)
    collected_val_size = collected_size - collected_train_size
    
    # Use fixed generator for consistent split
    generator = torch.Generator().manual_seed(42)
    collected_train_split, collected_val_split = random_split(
        collected_combined, [collected_train_size, collected_val_size], generator=generator
    )
    
    # Create train and val datasets with proper transforms
    collected_train = TransformWrapper(collected_train_split, train_transform)
    collected_val = TransformWrapper(collected_val_split, val_transform)
    
    # Roboflow datasets with transforms
    roboflow_train_dataset = TransformWrapper(roboflow_train, train_transform)
    roboflow_val_dataset = TransformWrapper(roboflow_valid, val_transform)
    
    # Combine all datasets: collected + roboflow
    train_dataset = ConcatDataset([collected_train, roboflow_train_dataset])
    val_dataset = ConcatDataset([collected_val, roboflow_val_dataset])
    
    print(f"\nDataset summary:")
    print(f"  Collected dataset 1: {len(collected_1)} images")
    print(f"  Collected dataset 2: {len(collected_2)} images")
    print(f"  Collected train split: {len(collected_train)} images")
    print(f"  Collected val split: {len(collected_val)} images")
    print(f"  Roboflow train: {len(roboflow_train)} images")
    print(f"  Roboflow valid: {len(roboflow_valid)} images")
    print(f"  Total train: {len(train_dataset)} images")
    print(f"  Total val: {len(val_dataset)} images")
    print(f"  Classes: {num_classes}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create model and load pretrained weights
    model = ASLClassifier(num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"\nLoaded pretrained model (val_acc: {checkpoint.get('val_acc', 'N/A'):.2f}%)")
    
    # Use lower learning rate for fine-tuning
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)  # Lower LR for fine-tuning
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-7)
    
    # Training parameters
    num_epochs = 20  # Fewer epochs for fine-tuning
    best_val_acc = checkpoint.get('val_acc', 0.0)
    patience = 3
    no_improve_count = 0
    
    # Save class mapping
    os.makedirs('models', exist_ok=True)
    class_mapping_json = {str(k): v for k, v in class_mapping.items()}
    with open('models/class_mapping.json', 'w') as f:
        json.dump(class_mapping_json, f, indent=2)
    
    print(f"\nStarting fine-tuning, {num_epochs} epochs...")
    print(f"Initial validation accuracy: {best_val_acc:.2f}%")
    print(f"Learning rate: {optimizer.param_groups[0]['lr']}\n")
    
    # Training loop
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, labels in train_pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100*train_correct/train_total:.2f}%'
            })
        
        # Validation phase (every epoch)
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, labels in val_pbar:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                val_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100*val_correct/val_total:.2f}%'
                })
        
        # Calculate average loss and accuracy
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # Update learning rate
        scheduler.step()
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
        print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')
        print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.6f}\n')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_mapping': class_mapping
            }, 'models/best_asl_model.pth')
            print(f'✓ Saved best model (Validation Accuracy: {val_acc:.2f}%)\n')
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f'\nEarly stopping: No improvement for {patience} validation checks')
                break
    
    print(f'\nFine-tuning completed!')
    print(f'Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Model saved to: models/best_asl_model.pth')

if __name__ == '__main__':
    finetune_model()

