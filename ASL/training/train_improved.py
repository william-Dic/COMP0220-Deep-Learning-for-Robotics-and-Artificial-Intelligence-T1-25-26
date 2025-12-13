"""
Improved ASL Training Script with Advanced Techniques
- ResNet50 (larger model)
- Stronger data augmentation
- Mixup augmentation
- Focal Loss for class imbalance
- Better learning rate scheduling
- Longer training with patience
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset, Subset
from torchvision import transforms, models
import os
from PIL import Image
import glob
from tqdm import tqdm
import json
import numpy as np

class ASLDataset(Dataset):
    """ASL Dataset Class - Load from directory structure"""
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Define classes: a-z (excluding j and z)
        self.classes = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # Load all images and labels
        print("Loading dataset from directory...")
        for class_name in self.classes:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                image_files = glob.glob(os.path.join(class_dir, "*.jpg"))
                for img_path in image_files:
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
        
        print(f"Loaded {len(self.images)} images, {len(self.classes)} classes")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Failed to load image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class ASLClassifier(nn.Module):
    """ASL Classification Model - Based on ResNet50 (larger model)"""
    def __init__(self, num_classes=24):
        super(ASLClassifier, self).__init__()
        # Use pretrained ResNet50 for better initialization
        self.backbone = models.resnet50(pretrained=True)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.6),  # Increased dropout
            nn.Linear(num_features, 1024),  # Larger hidden layer
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_model():
    """Train ASL Recognition Model with improved techniques"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Data paths - multiple collected real-world datasets
    collected_data_dirs = [
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_2",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_3"
    ]
    
    # Stronger data augmentation
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),  # Add horizontal flip
        transforms.RandomRotation(35),  # Increased rotation
        transforms.ColorJitter(brightness=0.6, contrast=0.6, saturation=0.5, hue=0.3),  # Stronger color jitter
        transforms.RandomAffine(degrees=0, translate=(0.25, 0.25), scale=(0.75, 1.25)),  # More translation/scale
        transforms.RandomPerspective(distortion_scale=0.3, p=0.4),  # More perspective
        transforms.ToTensor(),  # Convert to tensor first
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.33)),  # Random erasing (must be after ToTensor)
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets from multiple directories
    print("\nLoading collected datasets...")
    datasets = []
    for idx, data_dir in enumerate(collected_data_dirs):
        print(f"Loading dataset {idx + 1}/{len(collected_data_dirs)}: {data_dir}")
        dataset = ASLDataset(data_dir=data_dir, transform=None)
        datasets.append(dataset)
        print(f"  Loaded {len(dataset)} images")
    
    # Get class mapping from first dataset
    class_mapping = datasets[0].idx_to_class
    num_classes = len(class_mapping)
    
    # Combine all datasets
    full_dataset_no_transform = ConcatDataset(datasets)
    print(f"\nTotal images from all datasets: {len(full_dataset_no_transform)}")
    
    # Split dataset: 80% train, 20% val
    train_size = int(0.8 * len(full_dataset_no_transform))
    val_size = len(full_dataset_no_transform) - train_size
    
    # Use fixed generator for reproducible split
    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = random_split(
        range(len(full_dataset_no_transform)), [train_size, val_size], generator=generator
    )
    
    # Create wrapper to apply different transforms
    class TransformWrapper(Dataset):
        def __init__(self, base_dataset, indices, transform):
            self.base_dataset = base_dataset
            self.indices = indices
            self.transform = transform
        
        def __len__(self):
            return len(self.indices)
        
        def __getitem__(self, idx):
            actual_idx = self.indices[idx]
            image, label = self.base_dataset[actual_idx]
            if self.transform:
                image = self.transform(image)
            return image, label
    
    train_dataset = TransformWrapper(full_dataset_no_transform, train_indices, train_transform)
    val_dataset = TransformWrapper(full_dataset_no_transform, val_indices, val_transform)
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val: {len(val_dataset)} images")
    print(f"  Classes: {num_classes}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create model
    model = ASLClassifier(num_classes=num_classes)
    model = model.to(device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # Use Focal Loss for better handling of class imbalance
    criterion = FocalLoss(alpha=1, gamma=2)
    # Also try with label smoothing
    # criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Use AdamW with better learning rate
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-3)  # Higher weight decay
    
    # Use cosine annealing with warm restarts
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Training parameters
    num_epochs = 50  # More epochs
    best_val_acc = 0.0
    patience = 7  # More patience
    no_improve_count = 0
    use_mixup = True  # Enable mixup
    
    # Save class mapping
    os.makedirs('models', exist_ok=True)
    class_mapping_json = {str(k): v for k, v in class_mapping.items()}
    with open('models/class_mapping.json', 'w') as f:
        json.dump(class_mapping_json, f, indent=2)
    
    print(f"\nStarting improved training, {num_epochs} epochs...")
    print(f"Using ResNet50, Focal Loss, Mixup={use_mixup}")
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
            
            # Apply mixup if enabled
            if use_mixup and np.random.random() < 0.5:  # 50% chance to use mixup
                mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=0.2)
                outputs = model(mixed_images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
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
        
        # Validation phase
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
            }, 'models/best_asl_model_improved.pth')
            print(f'✓ Saved best model (Validation Accuracy: {val_acc:.2f}%)\n')
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f'\nEarly stopping: No improvement for {patience} validation checks')
                break
    
    print(f'\nTraining completed!')
    print(f'Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Model saved to: models/best_asl_model_improved.pth')

if __name__ == '__main__':
    train_model()

