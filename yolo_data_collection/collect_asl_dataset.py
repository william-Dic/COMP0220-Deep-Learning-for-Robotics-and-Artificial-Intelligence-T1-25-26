"""
ASL Dataset Collection Script
Uses YOLO to detect hands and automatically collect training data
Collects 60 images per second for 10 seconds per class (600 images per class)
Automatically cycles through all letters a-z
"""
import cv2
import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
import time
from datetime import datetime

def collect_asl_data_auto(output_dir="collected_asl_data_real_3", duration=20, fps=60):
    """
    Automatically collect ASL hand gesture data for all letters a-z
    
    Args:
        output_dir: Directory to save collected images
        duration: Collection duration per class in seconds (default: 10)
        fps: Frames per second to capture (default: 60, i.e., 1 image every ~0.0167 seconds)
    """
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
    
    # Define classes to collect (a-z, excluding j and z as they require motion)
    classes_to_collect = [chr(i) for i in range(ord('a'), ord('z')+1) if chr(i) not in ['j', 'z']]
    # Or collect all letters including j and z
    # classes_to_collect = [chr(i) for i in range(ord('a'), ord('z')+1)]
    
    print(f"\n{'='*60}")
    print(f"ASL Dataset Auto-Collection")
    print(f"Classes to collect: {len(classes_to_collect)} ({', '.join(classes_to_collect)})")
    print(f"Duration per class: {duration} seconds")
    print(f"Capture rate: {fps} images/second")
    print(f"Total images per class: {duration * fps}")
    print(f"Total images: {len(classes_to_collect) * duration * fps}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")
    
    # Collection parameters
    frame_interval = 1.0 / fps  # Time between captures
    
    # Loop through each class
    for class_idx, class_name in enumerate(classes_to_collect):
        # Create output directory for this class
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Class {class_idx + 1}/{len(classes_to_collect)}: {class_name.upper()}")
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
            
            cv2.imshow("ASL Data Collection", annotated_frame)
            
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
                    # Resize directly to 224x224 to preserve details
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
                    cv2.imwrite(filepath, cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2BGR))
                    
                    collected_count += 1
                    last_capture_time = current_time
                    
                    # Display progress every 10 images to avoid spam
                    if collected_count % 10 == 0:
                        progress = (collected_count / total_images) * 100
                        print(f"  {class_name.upper()}: {collected_count}/{total_images} images ({progress:.1f}%) - Time: {elapsed_time:.1f}s")
            
            # Display status on frame
            # Draw semi-transparent background
            overlay = annotated_frame.copy()
            cv2.rectangle(overlay, (10, 10), (600, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, annotated_frame, 0.3, 0, annotated_frame)
            
            label_text = f"Collecting: {class_name.upper()}"
            status_text = f"Images: {collected_count}/{total_images} | Time: {elapsed_time:.1f}/{duration}s"
            progress_text = f"Progress: {(elapsed_time/duration)*100:.1f}%"
            
            cv2.putText(annotated_frame, label_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(annotated_frame, status_text, (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, progress_text, (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if not detected_hand:
                cv2.putText(annotated_frame, "No hand detected", (20, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display frame
            cv2.imshow("ASL Data Collection", annotated_frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nCollection stopped by user")
                cap.release()
                cv2.destroyAllWindows()
                return
        
        print(f"  ✓ Completed {class_name.upper()}: {collected_count} images saved to {class_dir}")
        
        # Brief pause before next class
        if class_idx < len(classes_to_collect) - 1:
            print(f"\n  Next class: {classes_to_collect[class_idx + 1].upper()} (starting in 2 seconds...)")
            time.sleep(2)
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print(f"Collection completed for all classes!")
    print(f"Total classes: {len(classes_to_collect)}")
    print(f"Total images: {len(classes_to_collect) * duration * fps}")
    print(f"Saved to: {output_dir}")
    print(f"{'='*60}\n")

def main():
    """Main function"""
    print("ASL Dataset Auto-Collection Tool")
    print("=" * 60)
    print("This tool will automatically collect data for all letters a-z")
    print("(excluding j and z which require motion)")
    print("=" * 60)
    
    # Use default settings directly
    duration = 20
    fps = 60
    print(f"\nUsing default settings: {duration} seconds per class, {fps} images/second")
    print("Starting collection...\n")
    
    # Start collection
    collect_asl_data_auto(duration=duration, fps=fps)
    
    print("\nData collection session ended. Thank you!")

if __name__ == '__main__':
    main()

