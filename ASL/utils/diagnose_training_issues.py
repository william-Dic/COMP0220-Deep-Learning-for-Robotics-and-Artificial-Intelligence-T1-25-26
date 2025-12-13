"""
Diagnose training issues and provide solutions
"""
import torch
import os
import glob
from collections import Counter
from PIL import Image
import numpy as np

def check_data_quality(data_dirs):
    """Check data quality across all datasets"""
    print("=" * 60)
    print("DATA QUALITY CHECK")
    print("=" * 60)
    
    valid_letters = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
    
    total_counts = Counter()
    all_images = []
    
    for data_dir in data_dirs:
        print(f"\nChecking: {data_dir}")
        if not os.path.exists(data_dir):
            print(f"  ⚠ Directory not found!")
            continue
        
        for letter in valid_letters:
            letter_dir = os.path.join(data_dir, letter)
            if os.path.exists(letter_dir):
                images = glob.glob(os.path.join(letter_dir, "*.jpg"))
                total_counts[letter] += len(images)
                all_images.extend(images[:5])  # Sample a few images
    
    print(f"\n{'='*60}")
    print("CLASS DISTRIBUTION:")
    print(f"{'='*60}")
    for letter in sorted(valid_letters):
        count = total_counts[letter]
        print(f"  {letter.upper()}: {count:4d} images")
    
    # Check for class imbalance
    counts = list(total_counts.values())
    if counts:
        min_count = min(counts)
        max_count = max(counts)
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        print(f"\nClass imbalance ratio: {imbalance_ratio:.2f}x")
        if imbalance_ratio > 2.0:
            print("  ⚠ Significant class imbalance detected!")
    
    # Check sample images
    print(f"\n{'='*60}")
    print("CHECKING SAMPLE IMAGES:")
    print(f"{'='*60}")
    issues = []
    for img_path in all_images[:10]:
        try:
            img = Image.open(img_path)
            if img.size[0] < 50 or img.size[1] < 50:
                issues.append(f"  ⚠ {img_path}: Too small ({img.size})")
            if img.mode != 'RGB':
                issues.append(f"  ⚠ {img_path}: Not RGB ({img.mode})")
        except Exception as e:
            issues.append(f"  ✗ {img_path}: Error - {e}")
    
    if issues:
        print("\nIssues found:")
        for issue in issues[:5]:
            print(issue)
    else:
        print("  ✓ Sample images look good")
    
    return total_counts, issues

def suggest_solutions():
    """Suggest solutions based on common issues"""
    print(f"\n{'='*60}")
    print("SUGGESTED SOLUTIONS")
    print(f"{'='*60}")
    
    print("\n1. SIMPLIFY THE MODEL:")
    print("   - Use ResNet18 instead of ResNet50 (faster, less overfitting)")
    print("   - Simpler architecture = easier to train")
    
    print("\n2. IMPROVE DATA QUALITY:")
    print("   - Ensure all images are clear and properly labeled")
    print("   - Remove blurry or incorrect images")
    print("   - Balance class distribution")
    
    print("\n3. SIMPLER TRAINING:")
    print("   - Remove complex augmentations (Mixup, etc.)")
    print("   - Use standard CrossEntropyLoss")
    print("   - Standard learning rate (0.001)")
    print("   - More epochs with patience")
    
    print("\n4. CHECK TRAIN/INFERENCE CONSISTENCY:")
    print("   - Ensure preprocessing matches exactly")
    print("   - Same image size (224x224)")
    print("   - Same normalization")
    
    print("\n5. START SIMPLE:")
    print("   - Train a simple model first")
    print("   - Get it working, then improve")
    print("   - Don't overcomplicate")

if __name__ == '__main__':
    data_dirs = [
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_2",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_3"
    ]
    
    counts, issues = check_data_quality(data_dirs)
    suggest_solutions()

