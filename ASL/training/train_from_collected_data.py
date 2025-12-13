"""
Train ASL model from scratch using only collected real-world data
This should work better than fine-tuning since the data format is consistent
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
        print(f"Classes: {self.classes}")
        
        # Print class distribution
        from collections import Counter
        label_counts = Counter(self.labels)
        print("\nClass distribution:")
        for cls, idx in self.class_to_idx.items():
            count = label_counts.get(idx, 0)
            print(f"  {cls}: {count} images")
    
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
    """ASL Classification Model - Based on ResNet18"""
    def __init__(self, num_classes=24):
        super(ASLClassifier, self).__init__()
        # Use pretrained ResNet18 for better initialization
        self.backbone = models.resnet18(pretrained=True)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.6),  # Increased dropout for better regularization
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),  # Increased dropout
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

def train_model():
    """Train ASL Recognition Model from collected data"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Data paths - multiple collected real-world datasets (224x224 RGB)
    collected_data_dirs = [
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_2",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_3"
    ]
    
    # Data augmentation - stronger for real-world data
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.2, 0.2), scale=(0.8, 1.2)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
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
        dataset = ASLDataset(data_dir, transform=None)  # Load without transform first
        datasets.append(dataset)
        print(f"  Loaded {len(dataset)} images")
    
    # Get class mapping from first dataset
    class_mapping = datasets[0].idx_to_class
    num_classes = len(class_mapping)
    
    # Combine all datasets
    from torch.utils.data import ConcatDataset
    full_dataset_no_transform = ConcatDataset(datasets)
    print(f"\nTotal images from all datasets: {len(full_dataset_no_transform)}")
    
    # Create wrapper to apply transforms
    class TransformWrapper(Dataset):
        def __init__(self, base_dataset, transform):
            self.base_dataset = base_dataset
            self.transform = transform
        
        def __len__(self):
            return len(self.base_dataset)
        
        def __getitem__(self, idx):
            image, label = self.base_dataset[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
    
    # Split into training and validation sets (80% train, 20% val)
    train_size = int(0.8 * len(full_dataset_no_transform))
    val_size = len(full_dataset_no_transform) - train_size
    
    # Use fixed generator for reproducible split
    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = random_split(
        range(len(full_dataset_no_transform)), [train_size, val_size], generator=generator
    )
    
    # Create train and val datasets with proper transforms
    from torch.utils.data import Subset
    train_subset = Subset(full_dataset_no_transform, train_indices.indices)
    val_subset = Subset(full_dataset_no_transform, val_indices.indices)
    
    train_dataset = TransformWrapper(train_subset, train_transform)
    val_dataset = TransformWrapper(val_subset, val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create model with pretrained ResNet18
    model = ASLClassifier(num_classes=num_classes)
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)
    
    # Training parameters
    num_epochs = 30
    best_val_acc = 0.0
    patience = 3
    no_improve_count = 0
    
    # Save class mapping
    os.makedirs('models', exist_ok=True)
    class_mapping_json = {str(k): v for k, v in class_mapping.items()}
    with open('models/class_mapping.json', 'w') as f:
        json.dump(class_mapping_json, f, indent=2)
    
    print(f"\nStarting training from collected data, {num_epochs} epochs...")
    print(f"Training set: {len(train_dataset)} images")
    print(f"Validation set: {len(val_dataset)} images")
    print(f"Classes: {num_classes}\n")
    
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
            }, 'models/best_asl_model.pth')
            print(f'✓ Saved best model (Validation Accuracy: {val_acc:.2f}%)\n')
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f'\nEarly stopping: No improvement for {patience} validation checks')
                break
    
    print(f'\nTraining completed!')
    print(f'Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Model saved to: models/best_asl_model.pth')

if __name__ == '__main__':
    train_model()

