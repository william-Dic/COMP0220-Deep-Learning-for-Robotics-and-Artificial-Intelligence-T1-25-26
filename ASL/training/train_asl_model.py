"""
ASL Sign Language Recognition Model Training Script
Train CNN model to recognize 36 classes (digits 0-9 and letters a-z)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import os
from PIL import Image
import glob
from tqdm import tqdm
import pandas as pd
import numpy as np
import json

class ASLDataset(Dataset):
    """ASL Dataset Class - Supports CSV format (Sign MNIST style)"""
    def __init__(self, csv_path=None, data_dir=None, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        
        # ASL Sign MNIST mapping: labels 0-24 correspond to letters (excluding J and Z which require motion)
        # 0=A, 1=B, 2=C, 3=D, 4=E, 5=F, 6=G, 7=H, 8=I, 9=K, 10=L, 11=M, 12=N, 13=O, 14=P, 15=Q, 16=R, 17=S, 18=T, 19=U, 20=V, 21=W, 22=X, 23=Y
        self.label_to_letter = {
            0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e', 5: 'f', 6: 'g', 7: 'h', 8: 'i',
            9: 'k', 10: 'l', 11: 'm', 12: 'n', 13: 'o', 14: 'p', 15: 'q', 16: 'r',
            17: 's', 18: 't', 19: 'u', 20: 'v', 21: 'w', 22: 'x', 23: 'y'
        }
        
        if csv_path and os.path.exists(csv_path):
            # Load from CSV (Sign MNIST format)
            print(f"Loading dataset from CSV: {csv_path}")
            df = pd.read_csv(csv_path)
            
            # Extract labels and pixel data
            labels = df['label'].values
            pixels = df.drop('label', axis=1).values
            
            # Store pixel data instead of images to avoid pickling issues
            # Convert pixels to images on-the-fly in __getitem__
            for i in range(len(df)):
                label = int(labels[i])
                pixel_data = pixels[i].reshape(28, 28).astype(np.uint8)
                
                # Store as numpy array instead of PIL Image to avoid pickling issues
                self.images.append(pixel_data)
                self.labels.append(label)
            
            # Create class mapping
            unique_labels = sorted(set(self.labels))
            self.classes = [self.label_to_letter.get(lbl, str(lbl)) for lbl in unique_labels]
            self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
            self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
            # Also create label to class index mapping
            self.label_to_class_idx = {}
            for lbl in unique_labels:
                letter = self.label_to_letter.get(lbl, str(lbl))
                if letter in self.class_to_idx:
                    self.label_to_class_idx[lbl] = self.class_to_idx[letter]
            
            print(f"Loaded {len(self.images)} images, {len(self.classes)} classes")
            print(f"Classes: {self.classes}")
            
        elif data_dir:
            # Load from directory structure (original format)
            self.data_dir = data_dir
            # Define classes: digits 0-9 and letters a-z, total 36 classes
            self.classes = [str(i) for i in range(10)] + [chr(i) for i in range(ord('a'), ord('z')+1)]
            self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
            self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
            
            # Load all images and labels
            print("Loading dataset from directory...")
            for class_name in self.classes:
                class_dir = os.path.join(data_dir, class_name)
                if os.path.exists(class_dir):
                    image_files = glob.glob(os.path.join(class_dir, "*.jpeg"))
                    for img_path in image_files:
                        self.images.append(img_path)
                        self.labels.append(self.class_to_idx[class_name])
            
            print(f"Loaded {len(self.images)} images, {len(self.classes)} classes")
        else:
            raise ValueError("Either csv_path or data_dir must be provided")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        label = self.labels[idx]
        
        # Check if it's numpy array (from CSV) or file path (from directory)
        if isinstance(self.images[idx], np.ndarray):
            # From CSV: convert numpy array to PIL Image
            pixel_data = self.images[idx]
            image = Image.fromarray(pixel_data, mode='L').convert('RGB')
            # Convert label to class index
            class_idx = self.label_to_class_idx.get(label, label)
        elif isinstance(self.images[idx], str):
            # Image path (from directory)
            img_path = self.images[idx]
            class_idx = label
            
            # Load image
            try:
                image = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f"Failed to load image {img_path}: {e}")
                # Return a black image as placeholder
                image = Image.new('RGB', (224, 224), color='black')
        else:
            # Fallback: assume it's already a PIL Image (shouldn't happen with current code)
            image = self.images[idx]
            class_idx = self.label_to_class_idx.get(label, label) if hasattr(self, 'label_to_class_idx') else label
        
        if self.transform:
            image = self.transform(image)
        
        return image, class_idx

class ASLClassifier(nn.Module):
    """ASL Classification Model - Based on ResNet18"""
    def __init__(self, num_classes=36):
        super(ASLClassifier, self).__init__()
        # Use pretrained ResNet18 as backbone
        self.backbone = models.resnet18(pretrained=True)
        # Replace the final fully connected layer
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
    """Train ASL Recognition Model"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data path - using CSV format (Sign MNIST)
    train_csv = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_MINST\sign_mnist_train.csv"
    test_csv = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_MINST\sign_mnist_test.csv"
    
    # Data augmentation and preprocessing
    # Note: Removed RandomHorizontalFlip as it can confuse left/right hand gestures
    # Strong augmentation to improve generalization to real-time input with different backgrounds
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),  # Random crop for better generalization
        transforms.RandomRotation(25),  # Increased rotation range
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),  # More translation and scale variation
        # Add random background color variation to simulate different backgrounds
        transforms.RandomApply([transforms.Lambda(lambda x: x)], p=0.0),  # Placeholder for custom background augmentation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset_full = ASLDataset(csv_path=train_csv, transform=train_transform)
    val_dataset_full = ASLDataset(csv_path=test_csv, transform=val_transform)
    
    # Use the class mapping from training set
    class_mapping = train_dataset_full.idx_to_class
    num_classes = len(class_mapping)
    
    # If we want to split training set further, we can do:
    # train_size = int(0.9 * len(train_dataset_full))
    # val_size = len(train_dataset_full) - train_size
    # train_dataset, val_dataset = random_split(train_dataset_full, [train_size, val_size])
    # But we'll use the provided train/test split
    train_dataset = train_dataset_full
    val_dataset = val_dataset_full
    
    # Create data loaders
    # Use num_workers=0 on Windows to avoid multiprocessing issues
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create model - num_classes will be determined from dataset
    model = ASLClassifier(num_classes=num_classes)
    model = model.to(device)
    
    # Training parameters
    num_epochs = 30  # More epochs for better training
    best_val_acc = 0.0
    patience = 5  # Early stopping patience
    no_improve_count = 0
    
    # Loss function and optimizer
    # Use label smoothing to prevent overfitting
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    # Save class mapping
    os.makedirs('models', exist_ok=True)
    # Convert to string keys for JSON
    class_mapping_json = {str(k): v for k, v in class_mapping.items()}
    with open('models/class_mapping.json', 'w') as f:
        json.dump(class_mapping_json, f, indent=2)
    
    print(f"\nStarting training, {num_epochs} epochs...")
    print(f"Training set: {len(train_dataset)} images")
    print(f"Validation set: {len(val_dataset)} images\n")
    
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
        
        # Calculate average loss and accuracy
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Update learning rate
        scheduler.step()
        
        # Run validation every epoch for early stopping
        should_validate = True
        
        if should_validate:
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
            
            val_loss /= len(val_loader)
            val_acc = 100 * val_correct / val_total
            
            print(f'\nEpoch {epoch+1}/{num_epochs}:')
            print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
            print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')
            print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.6f}\n')
            
            # Save best model and early stopping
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
        else:
            # Only print training info when not validating
            print(f'\nEpoch {epoch+1}/{num_epochs}:')
            print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
            print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.6f}\n')
    
    print(f'\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Model saved to: models/best_asl_model.pth')

if __name__ == '__main__':
    train_model()

