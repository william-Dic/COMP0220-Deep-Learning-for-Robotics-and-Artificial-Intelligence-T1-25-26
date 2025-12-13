"""
Test the trained model on a sample image to verify it works correctly
"""
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import os
import glob

class ASLClassifier(nn.Module):
    """ASL Classification Model - Consistent with training script"""
    def __init__(self, num_classes=36):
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

def test_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\best_asl_model.pth"
    class_mapping_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\class_mapping.json"
    
    with open(class_mapping_path, 'r') as f:
        class_mapping = json.load(f)
    class_mapping = {int(k): v for k, v in class_mapping.items()}
    
    model = ASLClassifier(num_classes=36)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Test transform (same as validation)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Test on a few sample images from different classes
    data_dir = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_dataset\asl_dataset"
    test_classes = ['0', 'a', 'r', 'z']
    
    print("\nTesting model on sample images:")
    print("-" * 50)
    
    for cls in test_classes:
        class_dir = os.path.join(data_dir, cls)
        if os.path.exists(class_dir):
            image_files = glob.glob(os.path.join(class_dir, "*.jpeg"))
            if image_files:
                # Test first image
                img_path = image_files[0]
                image = Image.open(img_path).convert('RGB')
                img_tensor = transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    predicted_class = class_mapping[predicted.item()]
                    confidence_score = confidence.item()
                    
                    # Get top 3
                    top3_probs, top3_indices = torch.topk(probabilities, 3)
                    top3_classes = [class_mapping[idx.item()] for idx in top3_indices[0]]
                    top3_probs_list = [f'{p.item():.3f}' for p in top3_probs[0]]
                    
                    status = "✓" if predicted_class == cls else "✗"
                    print(f"{status} Class '{cls}': Predicted '{predicted_class}' (conf: {confidence_score:.3f})")
                    print(f"    Top 3: {top3_classes} with probs: {top3_probs_list}")

if __name__ == '__main__':
    test_model()

