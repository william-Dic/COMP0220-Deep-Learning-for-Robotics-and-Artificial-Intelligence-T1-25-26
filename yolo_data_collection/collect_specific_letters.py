"""
ASL Dataset Collection Script for Specific Letters
Allows collecting data for only selected letters (e.g., G and H)
Useful for supplementing existing datasets
"""
import cv2
import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
import time
from datetime import datetime

def collect_specific_letters(letters, output_dir="collected_asl_data_supplement", duration=10, fps=60):
    """
    Collect ASL hand gesture data for specific letters only
    
    Args:
        letters: List of letters to collect (e.g., ['g', 'h'] or ['G', 'H'])
        output_dir: Directory to save collected images
        duration: Collection duration per class in seconds (default: 10)
        fps: Frames per second to capture (default: 60)
    """
    # Normalize letters to lowercase
    letters = [letter.lower() for letter in letters]
    
    # Validate letters
    valid_letters = [chr(i) for i in range(ord('a'), ord('z')+1)]
    invalid_letters = [l for l in letters if l not in valid_letters]
    if invalid_letters:
        print(f"Error: Invalid letters: {invalid_letters}")
        print(f"Valid letters are: a-z (excluding j and z)")
        return
    
    # Remove duplicates and sort
    letters = sorted(list(set(letters)))
    
    # Set device - check for CUDA availability
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Load YOLO hand detection model
    yolo_model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo\ckpt\best.pt"
    if not os.path.exists(yolo_model_path):
        print(f"Error: YOLO model file not found {yolo_model_path}")
        return
    
    print("Loading YOLO hand detection model...")
    yolo_model = YOLO(yolo_model_path)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print(f"\n{'='*60}")
    print(f"ASL Dataset Collection - Specific Letters")
    print(f"Letters to collect: {', '.join([l.upper() for l in letters])}")
    print(f"Number of letters: {len(letters)}")
    print(f"Duration per class: {duration} seconds")
    print(f"Capture rate: {fps} images/second")
    print(f"Total images per class: {duration * fps}")
    print(f"Total images: {len(letters) * duration * fps}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")
    
    # Collection parameters
    frame_interval = 1.0 / fps  # Time between captures
    
    # Loop through each class
    for class_idx, class_name in enumerate(letters):
        # Create output directory for this class
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Check if directory already has images
        existing_images = len([f for f in os.listdir(class_dir) if f.endswith('.jpg')])
        if existing_images > 0:
            print(f"Warning: {class_dir} already contains {existing_images} images")
            response = input(f"Continue collecting for {class_name.upper()}? (y/n): ")
            if response.lower() != 'y':
                print(f"Skipping {class_name.upper()}")
                continue
        
        print(f"\n{'='*60}")
        print(f"Class {class_idx + 1}/{len(letters)}: {class_name.upper()}")
        print(f"{'='*60}")
        
        # Wait for user to press Enter
        waiting_for_start = True
        while waiting_for_start:
            ret, frame = cap.read()
            if not ret:
                break
            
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
            
            # Display current class label in top-left corner
            label_text = f"Current Class: {class_name.upper()}"
            instruction_text = "Press ENTER to start collection (or 'q' to quit)"
            
            # Draw semi-transparent background for text
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (10, 10), (600, 100), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, annotated_frame, 0.3, 0, annotated_frame)
            
            cv2.putText(annotated_frame, label_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(annotated_frame, instruction_text, (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if not detected_hand:
                cv2.putText(annotated_frame, "No hand detected", (20, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("ASL Data Collection - Specific Letters", annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('\r') or key == ord('\n'):  # Enter key
                waiting_for_start = False
                print(f"Starting collection for {class_name.upper()}...")
                time.sleep(0.5)  # Brief pause
            elif key == ord('q'):
                print("\nCollection cancelled by user")
                cap.release()
                cv2.destroyAllWindows()
                return
        
        # Start collection
        total_images = duration * fps
        collected_count = 0
        start_time = time.time()
        last_capture_time = start_time
        
        while True:
            current_time = time.time()
            elapsed_time = current_time - start_time
            
            # Check if collection time is up
            if elapsed_time >= duration:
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
                # Detect hand bounding boxes
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        if conf > 0.4:  # Confidence threshold
                            detected_hand = True
                            
                            # Extract hand region (add some margin)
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
                            
                            # Draw bounding box
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            break  # Only use first detected hand
            
            # Capture image at specified interval
            if detected_hand and hand_roi is not None and hand_roi.size > 0:
                if current_time - last_capture_time >= frame_interval:
                    # Preprocess hand ROI - save as 224x224 RGB directly (real-world format)
                    if len(hand_roi.shape) == 3:
                        # BGR to RGB
                        hand_rgb = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2RGB)
                    else:
                        # Grayscale to RGB
                        hand_rgb = cv2.cvtColor(hand_roi, cv2.COLOR_GRAY2RGB)
                    
                    # Resize directly to 224x224 (preserve quality)
                    hand_224 = cv2.resize(hand_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
                    
                    # Save image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    filename = f"{class_name}_{timestamp}_{collected_count:04d}.jpg"
                    filepath = os.path.join(class_dir, filename)
                    
                    # Save as JPEG
                    cv2.imwrite(filepath, cv2.cvtColor(hand_224, cv2.COLOR_RGB2BGR))
                    
                    collected_count += 1
                    last_capture_time = current_time
            
            # Display progress
            progress_text = f"Collecting {class_name.upper()}: {collected_count}/{total_images} images"
            time_remaining = duration - elapsed_time
            time_text = f"Time remaining: {time_remaining:.1f}s"
            
            # Draw progress info
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (10, 10), (600, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, annotated_frame, 0.3, 0, annotated_frame)
            
            cv2.putText(annotated_frame, progress_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(annotated_frame, time_text, (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Progress bar
            progress_ratio = min(elapsed_time / duration, 1.0)
            bar_width = 500
            bar_height = 20
            bar_x = 20
            bar_y = 110
            cv2.rectangle(annotated_frame, (bar_x, bar_y), 
                         (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
            cv2.rectangle(annotated_frame, (bar_x, bar_y), 
                         (bar_x + int(bar_width * progress_ratio), bar_y + bar_height), (0, 255, 0), -1)
            
            cv2.imshow("ASL Data Collection - Specific Letters", annotated_frame)
            
            # Allow early exit with 'q'
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"\nCollection stopped early for {class_name.upper()}")
                break
        
        print(f"✓ Collected {collected_count} images for {class_name.upper()}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n{'='*60}")
    print("Collection completed!")
    print(f"Images saved to: {output_dir}")
    print(f"{'='*60}")

if __name__ == '__main__':
    # Example: Collect only G and H
    # You can modify this list to collect any letters you need
    letters_to_collect = ['i']
    
    # You can also specify output directory
    # If you want to add to existing dataset, use the same directory
    output_directory = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_real"
    
    # Or create a new supplement directory
    # output_directory = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\collected_asl_data_supplement"
    
    print("=" * 60)
    print("ASL Data Collection - Specific Letters")
    print("=" * 60)
    print(f"\nLetters to collect: {', '.join([l.upper() for l in letters_to_collect])}")
    print(f"Output directory: {output_directory}")
    print("\nInstructions:")
    print("1. Make the ASL sign for each letter")
    print("2. Press ENTER when ready to start collecting")
    print("3. Hold the sign steady for 10 seconds")
    print("4. The script will automatically move to the next letter")
    print("\nPress any key to continue...")
    input()
    
    collect_specific_letters(
        letters=letters_to_collect,
        output_dir=output_directory,
        duration=10,  # 10 seconds per letter
        fps=60        # 60 images per second
    )

