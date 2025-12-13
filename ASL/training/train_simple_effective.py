"""
Simple but Effective ASL Training Script
- ResNet18 (simple, fast, effective)
- Standard augmentation (proven to work)
- No fancy tricks, just solid training
- Focus on getting it right, not complex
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
        for class_name in self.classes:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                image_files = glob.glob(os.path.join(class_dir, "*.jpg"))
                for img_path in image_files:
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Failed to load image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class ASLClassifier(nn.Module):
    """ASL Classification Model - Simple ResNet18"""
    def __init__(self, num_classes=24):
        super(ASLClassifier, self).__init__()
        # Use pretrained ResNet18 - simple and effective
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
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

def train_model():
    """Train ASL Recognition Model - Simple and Effective"""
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
    
    # Standard data augmentation - proven to work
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
    
    # Print class distribution
    from collections import Counter
    all_labels = []
    for dataset in datasets:
        all_labels.extend(dataset.labels)
    label_counts = Counter(all_labels)
    print("\nClass distribution:")
    # class_mapping is idx_to_class, so iterate by index
    for idx in range(num_classes):
        cls = class_mapping[idx]
        count = label_counts.get(idx, 0)
        print(f"  {cls}: {count} images")
    
    # Split dataset: Use entire dataset 3 as validation set (most recent, separate collection)
    # This ensures no data leakage - validation set is completely separate
    print("\nUsing dataset 3 as validation set (separate collection session)")
    print("This prevents data leakage and gives more realistic validation accuracy")
    
    # Use dataset 3 as validation, datasets 1 and 2 as training
    train_datasets = datasets[:2]  # First two datasets for training
    val_dataset_single = datasets[2]  # Third dataset for validation
    
    train_dataset_no_transform = ConcatDataset(train_datasets)
    val_dataset_no_transform = val_dataset_single
    
    print(f"  Train datasets: {len(train_datasets)} datasets, {len(train_dataset_no_transform)} images")
    print(f"  Val dataset: {len(val_dataset_no_transform)} images")
    
    # Create wrapper to apply different transforms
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
    
    # Create train and val datasets with proper transforms
    train_dataset = TransformWrapper(train_dataset_no_transform, train_transform)
    val_dataset = TransformWrapper(val_dataset_no_transform, val_transform)
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val: {len(val_dataset)} images")
    print(f"  Classes: {num_classes}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create model - simple ResNet18
    model = ASLClassifier(num_classes=num_classes)
    model = model.to(device)
    
    print(f"\nModel: ResNet18 ({sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters)")
    
    # Simple loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing helps
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # Training parameters
    num_epochs = 50
    best_val_acc = 0.0
    patience = 10  # More patience
    no_improve_count = 0
    
    # Save class mapping
    os.makedirs('models', exist_ok=True)
    class_mapping_json = {str(k): v for k, v in class_mapping.items()}
    with open('models/class_mapping.json', 'w') as f:
        json.dump(class_mapping_json, f, indent=2)
    
    print(f"\nStarting training, {num_epochs} epochs...")
    print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
    print("Strategy: Simple, solid training - no fancy tricks\n")
    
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
        
        # Update learning rate based on validation accuracy
        scheduler.step(val_acc)
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
        print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')
        print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}\n')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'class_mapping': class_mapping
            }, 'models/best_asl_model_simple.pth')
            print(f'✓ Saved best model (Val Acc: {val_acc:.2f}%, Train Acc: {train_acc:.2f}%)\n')
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f'\nEarly stopping: No improvement for {patience} epochs')
                print(f'Best validation accuracy: {best_val_acc:.2f}%')
                break
    
    print(f'\nTraining completed!')
    print(f'Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Model saved to: models/best_asl_model_simple.pth')
    
    # Final recommendations
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    if best_val_acc < 80:
        print("\n⚠ Validation accuracy is below 80%")
        print("Recommendations:")
        print("1. Check data quality - remove bad images")
        print("2. Ensure class balance - all letters should have similar counts")
        print("3. Collect more diverse data - different angles, lighting")
        print("4. Check if train/inference preprocessing matches")
    elif best_val_acc < 90:
        print("\n✓ Good validation accuracy, but can improve")
        print("Try collecting more data or using ResNet34")
    else:
        print("\n✓ Excellent validation accuracy!")
        print("Model should work well in real-time")

if __name__ == '__main__':
    train_model()

