"""
Check for data leakage between train and validation sets
"""
import os
import glob
from collections import defaultdict
import torch
from torch.utils.data import random_split

def check_data_leakage():
    """Check if there's data leakage between train and val sets"""
    data_dirs = [
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_2",
        r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_3"
    ]
    
    print("=" * 60)
    print("CHECKING FOR DATA LEAKAGE")
    print("=" * 60)
    
    # Collect all image file paths
    all_images = defaultdict(list)
    valid_letters = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
    
    for data_dir in data_dirs:
        for letter in valid_letters:
            letter_dir = os.path.join(data_dir, letter)
            if os.path.exists(letter_dir):
                images = glob.glob(os.path.join(letter_dir, "*.jpg"))
                all_images[letter].extend(images)
    
    # Simulate the split
    total_size = sum(len(images) for images in all_images.values())
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    
    print(f"\nTotal images: {total_size}")
    print(f"Train size: {train_size} ({100*train_size/total_size:.1f}%)")
    print(f"Val size: {val_size} ({100*val_size/total_size:.1f}%)")
    
    # Check if images from same collection session are split
    print(f"\n{'='*60}")
    print("ANALYZING SPLIT BY COLLECTION SESSION")
    print(f"{'='*60}")
    
    # Group images by collection session (based on filename pattern)
    session_groups = defaultdict(list)
    for letter, images in all_images.items():
        for img_path in images:
            filename = os.path.basename(img_path)
            # Extract session identifier (e.g., timestamp prefix)
            # Format: letter_YYYYMMDD_HHMMSS_...
            parts = filename.split('_')
            if len(parts) >= 3:
                session_id = f"{letter}_{parts[1]}_{parts[2]}"  # letter + date + time
                session_groups[session_id].append(img_path)
    
    print(f"\nFound {len(session_groups)} collection sessions")
    
    # Check if sessions are split across train/val
    # If images from same session appear in both train and val, that's leakage
    generator = torch.Generator().manual_seed(42)
    all_paths = []
    for images in all_images.values():
        all_paths.extend(images)
    
    train_indices, val_indices = random_split(
        range(len(all_paths)), [train_size, val_size], generator=generator
    )
    
    train_paths = {all_paths[i] for i in train_indices.indices}
    val_paths = {all_paths[i] for i in val_indices.indices}
    
    leakage_count = 0
    for session_id, session_images in session_groups.items():
        train_count = sum(1 for img in session_images if img in train_paths)
        val_count = sum(1 for img in session_images if img in val_paths)
        
        if train_count > 0 and val_count > 0:
            leakage_count += 1
            if leakage_count <= 5:  # Show first 5 examples
                print(f"  ⚠ Session {session_id}: {train_count} in train, {val_count} in val")
    
    if leakage_count > 0:
        print(f"\n⚠ Found {leakage_count} sessions split across train/val")
        print("This can cause artificially high validation accuracy!")
        print("\nSolution: Use separate collection sessions for validation")
    else:
        print("\n✓ No obvious session-level leakage detected")
    
    # Check validation set size per class
    print(f"\n{'='*60}")
    print("VALIDATION SET SIZE PER CLASS")
    print(f"{'='*60}")
    
    val_counts = defaultdict(int)
    for img_path in val_paths:
        letter = os.path.basename(img_path).split('_')[0]
        val_counts[letter] += 1
    
    for letter in sorted(valid_letters):
        count = val_counts[letter]
        print(f"  {letter}: {count} images")
    
    min_val = min(val_counts.values()) if val_counts.values() else 0
    print(f"\nMinimum validation samples per class: {min_val}")
    if min_val < 50:
        print("  ⚠ Very small validation set - results may be unreliable")
    
    return leakage_count > 0

if __name__ == '__main__':
    check_data_leakage()

