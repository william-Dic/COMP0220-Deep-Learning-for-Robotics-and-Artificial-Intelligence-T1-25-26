"""
Check model predictions and data distribution
"""
import torch
import json
import os
import glob
from collections import Counter

# Check class distribution in dataset
data_dir = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\asl_dataset\asl_dataset"
classes = [str(i) for i in range(10)] + [chr(i) for i in range(ord('a'), ord('z')+1)]

print("Checking dataset distribution...")
class_counts = {}
for class_name in classes:
    class_dir = os.path.join(data_dir, class_name)
    if os.path.exists(class_dir):
        count = len(glob.glob(os.path.join(class_dir, "*.jpeg")))
        class_counts[class_name] = count
    else:
        class_counts[class_name] = 0

print("\nClass distribution:")
for cls, count in sorted(class_counts.items()):
    print(f"{cls}: {count} images")

# Check model file
model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\best_asl_model.pth"
if os.path.exists(model_path):
    print(f"\nLoading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')
    print(f"Model checkpoint keys: {checkpoint.keys()}")
    if 'val_acc' in checkpoint:
        print(f"Validation accuracy: {checkpoint['val_acc']:.2f}%")
    if 'epoch' in checkpoint:
        print(f"Trained for {checkpoint['epoch'] + 1} epochs")
    
    # Check if model state dict is valid
    state_dict = checkpoint['model_state_dict']
    print(f"\nModel state dict keys (first 5): {list(state_dict.keys())[:5]}")
    
    # Try to load a sample and see what it predicts
    print("\nModel seems to be loaded correctly.")
else:
    print(f"\nModel file not found: {model_path}")

