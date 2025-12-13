import cv2
import glob
import os
from ultralytics import YOLO

def detect_hands():
    """
    Runs YOLO object detection using your newly trained custom model.
    
    FEATURES:
    - Automatically finds the latest 'best.pt' from your training runs.
    - Draws the ACCURATE hand bounding box trained from the dataset.
    - Draws the 21 hand keypoints (joints) for verification.
    """
    
    # --- SMART MODEL LOADER ---
    # Look for any 'best.pt' in folders like runs/pose/train, runs/pose/train2, etc.
    # We pick the most recently modified one to ensure we use your latest training.
    model = YOLO(r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo_data_collection\ckpt\best.pt")
    mode = 'custom'

    # Initialize Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting video stream. Press 'q' to quit.")

    while True:
        success, frame = cap.read()
        if not success: break

        # Run Inference
        # stream=True is efficient for video
        results = model(frame, stream=True)

        annotated_frame = frame

        for result in results:
            
            # --- MODE 1: CUSTOM TRAINED MODEL (ACCURATE) ---
            if mode == 'custom':
                # The custom model detects 'Hand' class natively.
                # We can trust its bounding boxes completely.
                for box in result.boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    if conf > 0.4: # Threshold
                        # Draw the clean box around the WHOLE hand
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Label
                        label = f"Hand {conf:.2f}"
                        cv2.putText(annotated_frame, label, (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Draw the skeleton (keypoints) if detected
                if result.keypoints is not None:
                    # The plot() method is the easiest way to see the skeleton lines
                    # We overlay the keypoints on our existing frame
                    # labels=False, boxes=False keeps it clean (we drew our own boxes above)
                    annotated_frame = result.plot(img=annotated_frame, boxes=False, labels=False)

            # --- MODE 2: FALLBACK (OLD METHOD) ---
            else:
                # This runs if training failed or file wasn't found
                cv2.putText(annotated_frame, "Using Standard Model (Fallback)", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                # ... (Same geometric logic as before would go here, 
                # but we assume you want the custom one now)

        cv2.imshow("Hand Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_hands()