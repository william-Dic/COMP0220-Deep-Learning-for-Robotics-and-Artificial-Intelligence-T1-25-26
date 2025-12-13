"""
ASL Dataset Balancing Script
Automatically checks dataset and collects data for letters with insufficient samples
Ensures all letters have the same number of images
"""
import cv2
import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
import time
from datetime import datetime
from collections import defaultdict
import glob

def analyze_dataset(data_dir):
    """
    Analyze dataset and return letter counts
    
    Args:
        data_dir: Directory containing letter subdirectories
    
    Returns:
        dict: Letter -> count mapping
        int: Maximum count (target count)
        list: Letters that need more data
    """
    letter_counts = {}
    valid_letters = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
    
    print(f"\n{'='*60}")
    print("Analyzing Dataset")
    print(f"{'='*60}")
    print(f"Dataset directory: {data_dir}\n")
    
    for letter in valid_letters:
        letter_dir = os.path.join(data_dir, letter)
        if os.path.exists(letter_dir):
            # Count JPG images
            image_files = glob.glob(os.path.join(letter_dir, "*.jpg"))
            count = len(image_files)
            letter_counts[letter] = count
        else:
            letter_counts[letter] = 0
    
    # Find maximum count (target)
    max_count = max(letter_counts.values()) if letter_counts.values() else 0
    
    # Find letters that need more data
    letters_to_collect = []
    for letter, count in sorted(letter_counts.items()):
        needed = max_count - count
        if needed > 0:
            letters_to_collect.append((letter, count, needed))
        print(f"  {letter.upper()}: {count:4d} images", end="")
        if needed > 0:
            print(f" → Need {needed:4d} more (target: {max_count})")
        else:
            print(f" ✓")
    
    print(f"\n{'='*60}")
    print(f"Target count: {max_count} images per letter")
    print(f"Letters needing data: {len(letters_to_collect)}")
    print(f"{'='*60}\n")
    
    return letter_counts, max_count, letters_to_collect

def collect_letter_data(class_name, needed_count, output_dir, yolo_model, cap, duration_per_batch=10, fps=60):
    """
    Collect data for a specific letter
    
    Args:
        class_name: Letter to collect (e.g., 'g')
        needed_count: Number of images needed
        output_dir: Output directory
        yolo_model: YOLO model for hand detection
        cap: VideoCapture object
        duration_per_batch: Duration per collection batch in seconds
        fps: Frames per second to capture
    
    Returns:
        int: Number of images collected
    """
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    
    # Calculate how many batches we need
    images_per_batch = duration_per_batch * fps
    num_batches = (needed_count + images_per_batch - 1) // images_per_batch  # Ceiling division
    remaining_needed = needed_count
    
    frame_interval = 1.0 / fps
    total_collected = 0
    
    for batch_idx in range(num_batches):
        batch_needed = min(remaining_needed, images_per_batch)
        batch_duration = batch_needed / fps  # Adjust duration for last batch
        
        print(f"\n  Batch {batch_idx + 1}/{num_batches} for {class_name.upper()}")
        print(f"  Collecting {batch_needed} images ({batch_duration:.1f} seconds)...")
        
        # Wait for user to press Enter
        waiting_for_start = True
        while waiting_for_start:
            ret, frame = cap.read()
            if not ret:
                return total_collected
            
            # Use YOLO to detect hands for preview
            results = yolo_model(frame, stream=True, verbose=False)
            annotated_frame = frame.copy()
            detected_hand = False
            
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        if conf > 0.4:
                            detected_hand = True
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            break
            
            # Display current class label
            label_text = f"Class: {class_name.upper()} | Batch {batch_idx + 1}/{num_batches}"
            progress_text = f"Need: {remaining_needed} more | Collected: {total_collected}"
            instruction_text = "Press ENTER to start (or 'q' to skip this letter)"
            
            # Draw semi-transparent background
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (10, 10), (700, 140), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, annotated_frame, 0.3, 0, annotated_frame)
            
            cv2.putText(annotated_frame, label_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(annotated_frame, progress_text, (20, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, instruction_text, (20, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if not detected_hand:
                cv2.putText(annotated_frame, "No hand detected", (20, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("ASL Dataset Balancing", annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('\r') or key == ord('\n'):  # Enter key
                waiting_for_start = False
                time.sleep(0.5)
            elif key == ord('q'):
                print(f"  Skipping remaining batches for {class_name.upper()}")
                return total_collected
        
        # Start collection
        collected_count = 0
        start_time = time.time()
        last_capture_time = start_time
        max_wait_time = batch_duration * 3  # Allow up to 3x the expected time as safety limit
        
        while collected_count < batch_needed:
            current_time = time.time()
            elapsed_time = current_time - start_time
            
            # Safety check: only break if we've waited way too long (3x expected time)
            # This prevents infinite loops but allows enough time to collect all images
            if elapsed_time > max_wait_time:
                print(f"  ⚠ Time limit reached. Collected {collected_count}/{batch_needed} images.")
                break
            
            ret, frame = cap.read()
            if not ret:
                break
            
            # Use YOLO to detect hands
            results = yolo_model(frame, stream=True, verbose=False)
            
            annotated_frame = frame.copy()
            detected_hand = False
            hand_roi = None
            
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        if conf > 0.4:
                            detected_hand = True
                            
                            # Extract hand region
                            margin = 30
                            x1_expanded = max(0, x1 - margin)
                            y1_expanded = max(0, y1 - margin)
                            x2_expanded = min(frame.shape[1], x2 + margin)
                            y2_expanded = min(frame.shape[0], y2 + margin)
                            
                            # Ensure minimum size
                            width = x2_expanded - x1_expanded
                            height = y2_expanded - y1_expanded
                            min_size = 100
                            if width < min_size:
                                center_x = (x1_expanded + x2_expanded) // 2
                                x1_expanded = max(0, center_x - min_size // 2)
                                x2_expanded = min(frame.shape[1], center_x + min_size // 2)
                            if height < min_size:
                                center_y = (y1_expanded + y2_expanded) // 2
                                y1_expanded = max(0, center_y - min_size // 2)
                                y2_expanded = min(frame.shape[0], center_y + min_size // 2)
                            
                            hand_roi = frame[y1_expanded:y2_expanded, x1_expanded:x2_expanded]
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            break
            
            # Capture image
            if detected_hand and hand_roi is not None and hand_roi.size > 0:
                if current_time - last_capture_time >= frame_interval:
                    # Preprocess hand ROI
                    if len(hand_roi.shape) == 3:
                        hand_rgb = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2RGB)
                    else:
                        hand_rgb = cv2.cvtColor(hand_roi, cv2.COLOR_GRAY2RGB)
                    
                    # Resize to 224x224
                    hand_224 = cv2.resize(hand_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
                    
                    # Save image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    filename = f"{class_name}_{timestamp}_{total_collected + collected_count:04d}.jpg"
                    filepath = os.path.join(class_dir, filename)
                    
                    cv2.imwrite(filepath, cv2.cvtColor(hand_224, cv2.COLOR_RGB2BGR))
                    
                    collected_count += 1
                    total_collected += 1
                    remaining_needed -= 1
                    last_capture_time = current_time
            
            # Display progress
            progress_text = f"{class_name.upper()}: {collected_count}/{batch_needed} (Total: {total_collected}/{needed_count})"
            time_text = f"Time: {elapsed_time:.1f}s / {batch_duration:.1f}s"
            
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (10, 10), (700, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, annotated_frame, 0.3, 0, annotated_frame)
            
            cv2.putText(annotated_frame, progress_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(annotated_frame, time_text, (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Progress bar
            progress_ratio = min(collected_count / batch_needed, 1.0)
            bar_width = 500
            bar_height = 20
            bar_x = 20
            bar_y = 110
            cv2.rectangle(annotated_frame, (bar_x, bar_y), 
                         (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
            cv2.rectangle(annotated_frame, (bar_x, bar_y), 
                         (bar_x + int(bar_width * progress_ratio), bar_y + bar_height), (0, 255, 0), -1)
            
            cv2.imshow("ASL Dataset Balancing", annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"  Stopped early for {class_name.upper()}")
                return total_collected
        
        print(f"  ✓ Collected {collected_count} images in this batch")
    
    return total_collected

def balance_dataset(data_dir, duration_per_batch=10, fps=60):
    """
    Main function to balance the dataset
    
    Args:
        data_dir: Directory containing the dataset
        duration_per_batch: Duration per collection batch in seconds
        fps: Frames per second to capture
    """
    # Analyze dataset
    letter_counts, target_count, letters_to_collect = analyze_dataset(data_dir)
    
    if not letters_to_collect:
        print("✓ Dataset is already balanced! All letters have the same number of images.")
        return
    
    print(f"\nWill collect data for {len(letters_to_collect)} letters:")
    for letter, current, needed in letters_to_collect:
        print(f"  {letter.upper()}: {current} → {target_count} (need {needed})")
    
    response = input("\nProceed with collection? (y/n): ")
    if response.lower() != 'y':
        print("Collection cancelled.")
        return
    
    # Set device
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    if device == 'cuda':
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Load YOLO model
    yolo_model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo\ckpt\best.pt"
    if not os.path.exists(yolo_model_path):
        print(f"Error: YOLO model file not found {yolo_model_path}")
        return
    
    print("Loading YOLO hand detection model...")
    yolo_model = YOLO(yolo_model_path)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Collect data for each letter
    print(f"\n{'='*60}")
    print("Starting Collection")
    print(f"{'='*60}\n")
    
    for idx, (letter, current_count, needed_count) in enumerate(letters_to_collect):
        print(f"\n{'='*60}")
        print(f"Letter {idx + 1}/{len(letters_to_collect)}: {letter.upper()}")
        print(f"Current: {current_count}, Target: {target_count}, Need: {needed_count}")
        print(f"{'='*60}")
        
        collected = collect_letter_data(
            class_name=letter,
            needed_count=needed_count,
            output_dir=data_dir,
            yolo_model=yolo_model,
            cap=cap,
            duration_per_batch=duration_per_batch,
            fps=fps
        )
        
        print(f"✓ Collected {collected} images for {letter.upper()}")
        
        # Automatically continue to next letter
        if idx < len(letters_to_collect) - 1:
            print(f"\nAutomatically continuing to next letter...")
            time.sleep(1)  # Brief pause before next letter
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Final analysis
    print(f"\n{'='*60}")
    print("Final Dataset Status")
    print(f"{'='*60}")
    final_counts, final_target, _ = analyze_dataset(data_dir)
    
    # Check if balanced
    all_same = len(set(final_counts.values())) == 1
    if all_same:
        print("\n✓ Dataset is now balanced!")
    else:
        print("\n⚠ Dataset is not fully balanced. Some letters still need more data.")
    
    print(f"{'='*60}")

if __name__ == '__main__':
    # Dataset directory to balance
    dataset_dir = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real_3"
    
    print("=" * 60)
    print("ASL Dataset Balancing Tool")
    print("=" * 60)
    print("\nThis script will:")
    print("1. Analyze your dataset")
    print("2. Find letters with insufficient data")
    print("3. Collect data to balance all letters")
    print(f"\nDataset directory: {dataset_dir}")
    print("\nPress any key to start analysis...")
    input()
    
    balance_dataset(
        data_dir=dataset_dir,
        duration_per_batch=10,  # 10 seconds per batch
        fps=60                  # 60 images per second
    )

