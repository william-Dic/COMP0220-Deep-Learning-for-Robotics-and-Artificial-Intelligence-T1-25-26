"""
Diagnose why validation accuracy is 100% but real-time performance is poor
"""
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
import glob
import cv2
import numpy as np
from collections import Counter

class ASLClassifier(nn.Module):
    """ASL Classification Model"""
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

class ASLDataset(Dataset):
    """ASL Dataset Class"""
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        self.classes = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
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
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label, img_path

def analyze_data_distribution():
    """Analyze training data distribution"""
    data_dir = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real"
    
    print("=" * 60)
    print("DATA DISTRIBUTION ANALYSIS")
    print("=" * 60)
    
    dataset = ASLDataset(data_dir, transform=None)
    label_counts = Counter(dataset.labels)
    
    print(f"\nTotal images: {len(dataset.images)}")
    print(f"Classes: {len(dataset.classes)}")
    print("\nClass distribution:")
    for cls, idx in sorted(dataset.class_to_idx.items()):
        count = label_counts.get(idx, 0)
        print(f"  {cls}: {count} images")
    
    # Check for potential data leakage (similar images)
    print("\n" + "=" * 60)
    print("POTENTIAL ISSUES:")
    print("=" * 60)
    
    # Check if validation set is too similar to training set
    print("\n1. Data Split Issue:")
    print("   - Training and validation sets come from the same collection session")
    print("   - Same person, same environment, same camera angle")
    print("   - Model may have memorized specific patterns")
    
    print("\n2. Overfitting Indicators:")
    print("   - 100% validation accuracy suggests memorization")
    print("   - Real-time performance poor = poor generalization")
    
    print("\n3. Domain Mismatch:")
    print("   - Training: Controlled collection environment")
    print("   - Real-time: Variable lighting, angles, backgrounds")
    print("   - Different hand positions and gesture variations")
    
    return dataset

def test_model_on_validation(model, val_loader, device, class_mapping):
    """Test model on validation set"""
    model.eval()
    correct = 0
    total = 0
    class_correct = Counter()
    class_total = Counter()
    
    with torch.no_grad():
        for images, labels, paths in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            for i in range(labels.size(0)):
                label = labels[i].item()
                pred = predicted[i].item()
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1
    
    print("\n" + "=" * 60)
    print("VALIDATION SET PERFORMANCE")
    print("=" * 60)
    print(f"\nOverall Accuracy: {100*correct/total:.2f}%")
    print("\nPer-class accuracy:")
    for idx in sorted(class_total.keys()):
        cls = class_mapping[idx]
        acc = 100 * class_correct[idx] / class_total[idx]
        print(f"  {cls}: {acc:.2f}% ({class_correct[idx]}/{class_total[idx]})")
    
    return correct / total

def suggest_solutions():
    """Suggest solutions to improve real-time performance"""
    print("\n" + "=" * 60)
    print("RECOMMENDED SOLUTIONS")
    print("=" * 60)
    
    print("\n1. Collect More Diverse Data:")
    print("   - Different lighting conditions")
    print("   - Different camera angles")
    print("   - Different backgrounds")
    print("   - Multiple people (if possible)")
    print("   - Natural gesture variations")
    
    print("\n2. Improve Data Split:")
    print("   - Use separate collection sessions for train/val")
    print("   - Or collect completely new validation set")
    print("   - Ensure validation set represents real-world conditions")
    
    print("\n3. Regularization:")
    print("   - Increase dropout (0.5 -> 0.6)")
    print("   - Add more data augmentation")
    print("   - Use mixup or cutmix")
    print("   - Early stopping (already implemented)")
    
    print("\n4. Test-Time Augmentation (TTA):")
    print("   - Apply multiple augmentations at inference")
    print("   - Average predictions for more robust results")
    
    print("\n5. Model Architecture:")
    print("   - Try ResNet34 or ResNet50 (more capacity)")
    print("   - Or use ensemble of models")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Analyze data
    dataset = analyze_data_distribution()
    
    # Load model
    model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\best_asl_model_real.pth"
    if os.path.exists(model_path):
        print("\n" + "=" * 60)
        print("LOADING MODEL")
        print("=" * 60)
        
        checkpoint = torch.load(model_path, map_location=device)
        class_mapping = checkpoint.get('class_mapping', dataset.idx_to_class)
        num_classes = len(class_mapping)
        
        model = ASLClassifier(num_classes=num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        print(f"Model loaded. Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%")
        
        # Test on validation set
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Create validation loader (use 20% of data)
        from torch.utils.data import random_split
        val_size = int(0.2 * len(dataset))
        train_size = len(dataset) - val_size
        _, val_dataset = random_split(dataset, [train_size, val_size])
        val_dataset.dataset.transform = val_transform
        
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
        
        test_model_on_validation(model, val_loader, device, class_mapping)
    else:
        print(f"\nModel not found: {model_path}")
    
    # Suggest solutions
    suggest_solutions()

