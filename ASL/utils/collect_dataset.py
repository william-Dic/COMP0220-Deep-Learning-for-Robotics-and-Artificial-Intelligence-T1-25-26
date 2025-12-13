"""
ASL Dataset Collection Script
Uses YOLO to detect hands and automatically collect training data
Collects 10 images per second for 10 seconds (100 images total)
"""
import cv2
import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
import time
from datetime import datetime

def collect_asl_data(class_name, output_dir="collected_data", duration=10, fps=10):
    """
    Collect ASL hand gesture data using YOLO hand detection
    
    Args:
        class_name: The ASL class to collect (e.g., 'a', 'b', '0', etc.)
        output_dir: Directory to save collected images
        duration: Collection duration in seconds (default: 10)
        fps: Frames per second to capture (default: 10, i.e., 1 image every 0.1 seconds)
    """
    # Set device
    device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'
    print(f"Using device: {device}")
    
    # Load YOLO hand detection model
    yolo_model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\ckpt\best.pt"
    if not os.path.exists(yolo_model_path):
        print(f"Error: YOLO model file not found {yolo_model_path}")
        return
    
    print("Loading YOLO hand detection model...")
    yolo_model = YOLO(yolo_model_path)
    
    # Create output directory for this class
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print(f"\n{'='*60}")
    print(f"Collecting data for class: {class_name.upper()}")
    print(f"Duration: {duration} seconds")
    print(f"Capture rate: {fps} images/second")
    print(f"Total images: {duration * fps}")
    print(f"Output directory: {class_dir}")
    print(f"{'='*60}")
    print("\nGet ready! Starting in 3 seconds...")
    time.sleep(1)
    print("2...")
    time.sleep(1)
    print("1...")
    time.sleep(1)
    print("START! Show the gesture now!\n")
    
    # Collection parameters
    frame_interval = 1.0 / fps  # Time between captures (0.1 seconds for 10 fps)
    total_images = duration * fps
    collected_count = 0
    frame_count = 0
    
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
        
        frame_count += 1
        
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
                # Preprocess hand ROI to match training data format
                # Convert to grayscale, resize to 28x28, then to 224x224, then to RGB
                if len(hand_roi.shape) == 3:
                    hand_gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
                else:
                    hand_gray = hand_roi
                
                # Resize to 28x28 (matching Sign MNIST format)
                hand_28 = cv2.resize(hand_gray, (28, 28), interpolation=cv2.INTER_AREA)
                
                # Resize to 224x224
                hand_224 = cv2.resize(hand_28, (224, 224), interpolation=cv2.INTER_LINEAR)
                
                # Convert to RGB
                hand_rgb = cv2.cvtColor(hand_224, cv2.COLOR_GRAY2RGB)
                
                # Save image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
                filename = f"{class_name}_{timestamp}_{collected_count:04d}.jpg"
                filepath = os.path.join(class_dir, filename)
                
                # Save as JPEG
                cv2.imwrite(filepath, cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2BGR))
                
                collected_count += 1
                last_capture_time = current_time
                
                # Display progress
                progress = (collected_count / total_images) * 100
                print(f"Captured {collected_count}/{total_images} images ({progress:.1f}%) - Time: {elapsed_time:.1f}s")
        
        # Display status on frame
        status_text = f"Class: {class_name.upper()} | Collected: {collected_count}/{total_images} | Time: {elapsed_time:.1f}s"
        cv2.putText(annotated_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if not detected_hand:
            cv2.putText(annotated_frame, "No hand detected", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display frame
        cv2.imshow("ASL Data Collection", annotated_frame)
        
        # Press 'q' to quit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nCollection stopped by user")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print(f"Collection completed!")
    print(f"Total images collected: {collected_count}")
    print(f"Saved to: {class_dir}")
    print(f"{'='*60}\n")

def main():
    """Main function to collect data for multiple classes"""
    print("ASL Dataset Collection Tool")
    print("=" * 60)
    
    # Get class name from user
    class_name = input("Enter the ASL class to collect (e.g., 'a', 'b', '0', '1', etc.): ").strip().lower()
    
    if not class_name:
        print("Error: Class name cannot be empty")
        return
    
    # Optional: Get collection parameters
    print("\nDefault settings: 10 seconds, 10 images/second (100 total)")
    use_default = input("Use default settings? (y/n): ").strip().lower()
    
    if use_default == 'y' or use_default == '':
        duration = 10
        fps = 10
    else:
        try:
            duration = int(input("Enter collection duration in seconds: "))
            fps = int(input("Enter images per second (fps): "))
        except ValueError:
            print("Invalid input, using defaults")
            duration = 10
            fps = 10
    
    # Start collection
    collect_asl_data(class_name, duration=duration, fps=fps)
    
    # Ask if user wants to collect more classes
    while True:
        more = input("\nCollect data for another class? (y/n): ").strip().lower()
        if more == 'y':
            class_name = input("Enter the ASL class: ").strip().lower()
            if class_name:
                collect_asl_data(class_name, duration=duration, fps=fps)
        else:
            break
    
    print("\nData collection session ended. Thank you!")

if __name__ == '__main__':
    main()

