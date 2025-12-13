"""
Real-time ASL Sign Language Recognition Script
Combines YOLO hand detection and ASL classification model for real-time recognition
"""
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
from PIL import Image
import json
import os
from ultralytics import YOLO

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

def load_asl_model(model_path, class_mapping_path, device):
    """Load trained ASL model"""
    # Load class mapping first to determine number of classes
    with open(class_mapping_path, 'r') as f:
        class_mapping = json.load(f)
    # Convert string keys to integers
    class_mapping = {int(k): v for k, v in class_mapping.items()}
    
    # Determine number of classes from class mapping
    num_classes = len(class_mapping)
    print(f"Detected {num_classes} classes from class mapping")
    
    # Load checkpoint to verify
    checkpoint = torch.load(model_path, map_location=device)
    
    # Create model with correct number of classes
    model = ASLClassifier(num_classes=num_classes)
    
    # Check if model loaded correctly
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded successfully. Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    
    model = model.to(device)
    model.eval()
    
    # Verify model is in eval mode
    for param in model.parameters():
        param.requires_grad = False
    
    return model, class_mapping

def remove_background_simple(hand_roi):
    """
    Simple background removal using skin color detection
    This is a basic approach - for better results, use more advanced methods
    """
    # Convert to HSV for better skin color detection
    hsv = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask for skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Apply morphological operations to clean up the mask
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Apply mask to original image
    result = hand_roi.copy()
    result[mask == 0] = [0, 0, 0]  # Set background to black
    
    return result, mask

def preprocess_hand_image(hand_roi):
    """
    Preprocess hand region image for ASL classification
    Training data is 224x224 RGB real-world images
    Match validation transform: Resize to 224x224, keep RGB, normalize
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Convert to PIL Image (RGB format)
    if isinstance(hand_roi, np.ndarray):
        # Ensure it's RGB (convert from BGR if needed)
        if len(hand_roi.shape) == 3 and hand_roi.shape[2] == 3:
            # BGR to RGB
            hand_roi_rgb = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2RGB)
        elif len(hand_roi.shape) == 2:
            # Grayscale to RGB
            hand_roi_rgb = cv2.cvtColor(hand_roi, cv2.COLOR_GRAY2RGB)
        else:
            hand_roi_rgb = hand_roi
        
        # Ensure minimum size
        if hand_roi_rgb.shape[0] < 10 or hand_roi_rgb.shape[1] < 10:
            hand_roi_rgb = cv2.resize(hand_roi_rgb, (224, 224))
        
        hand_roi = Image.fromarray(hand_roi_rgb)
    else:
        # Already PIL Image, ensure it's RGB
        if hand_roi.mode != 'RGB':
            hand_roi = hand_roi.convert('RGB')
    
    # Apply transforms (Resize to 224x224, ToTensor, Normalize)
    hand_tensor = transform(hand_roi).unsqueeze(0)
    return hand_tensor

def predict_asl(model, hand_tensor, device, class_mapping, debug=False):
    """Predict ASL gesture"""
    with torch.no_grad():
        hand_tensor = hand_tensor.to(device)
        outputs = model(hand_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_idx = predicted.item()
        predicted_class = class_mapping.get(predicted_idx, f"unknown_{predicted_idx}")
        confidence_score = confidence.item()
        
        # Debug: print top 3 predictions
        if debug:
            top3_probs, top3_indices = torch.topk(probabilities, 3)
            top3_classes = [class_mapping.get(idx.item(), f"unknown_{idx.item()}") for idx in top3_indices[0]]
            top3_probs_list = [f'{p.item():.3f}' for p in top3_probs[0]]
            print(f"Top 3 predictions: {top3_classes} with probs: {top3_probs_list}")
            print(f"Predicted index: {predicted_idx}, Class: {predicted_class}, Confidence: {confidence_score:.3f}")
        
        return predicted_class, confidence_score

def realtime_asl_recognition():
    """Real-time ASL Recognition Main Function"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load YOLO hand detection model
    yolo_model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\yolo\ckpt\best.pt"
    if not os.path.exists(yolo_model_path):
        print(f"Error: YOLO model file not found {yolo_model_path}")
        return
    
    print("Loading YOLO hand detection model...")
    yolo_model = YOLO(yolo_model_path)
    
    # Load ASL classification model
    asl_model_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\best_asl_model.pth"
    class_mapping_path = r"C:\Users\Guanming Wang\Desktop\dl_cw\ASL\models\class_mapping.json"
    
    if not os.path.exists(asl_model_path):
        print(f"Error: ASL model file not found {asl_model_path}")
        print("Please run train_asl_model.py to train the model first")
        return
    
    print("Loading ASL classification model...")
    asl_model, class_mapping = load_asl_model(asl_model_path, class_mapping_path, device)
    print("Models loaded successfully!\n")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Starting real-time recognition, press 'q' to quit")
    print("Press 'd' to toggle debug mode (show top 3 predictions)")
    print(f"Class mapping: {class_mapping}")
    
    # Prediction settings
    min_confidence = 0.3  # Minimum confidence threshold
    debug_mode = True  # Toggle with 'd' key
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Use YOLO to detect hands
        results = yolo_model(frame, stream=True, verbose=False)
        
        annotated_frame = frame.copy()
        detected_hand = False
        
        for result in results:
            # Detect hand bounding boxes
            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    if conf > 0.4:  # YOLO confidence threshold
                        detected_hand = True
                        
                        # Extract hand region (add some margin)
                        # Make sure we have a square-ish region for better prediction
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
                        
                        # Check if hand region is large enough
                        if hand_roi.size > 0 and hand_roi.shape[0] > 50 and hand_roi.shape[1] > 50:
                            try:
                                # Save hand ROI for debugging (optional)
                                if debug_mode and frame_count % 60 == 0:
                                    debug_dir = "debug_hand_rois"
                                    os.makedirs(debug_dir, exist_ok=True)
                                    debug_path = os.path.join(debug_dir, f"hand_roi_{frame_count}.jpg")
                                    cv2.imwrite(debug_path, hand_roi)
                                    print(f"Saved hand ROI to {debug_path} (size: {hand_roi.shape})")
                                
                                # Preprocess and predict ASL gesture
                                hand_tensor = preprocess_hand_image(hand_roi)
                                # Only debug every 30 frames to avoid spam
                                debug_now = debug_mode and (frame_count % 30 == 0)
                                predicted_class, confidence = predict_asl(asl_model, hand_tensor, device, class_mapping, debug=debug_now)
                                
                                # Draw bounding box
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                
                                # Display prediction result directly (no history smoothing)
                                if confidence >= min_confidence:
                                    label = f"ASL: {predicted_class.upper()} ({confidence:.2f})"
                                    color = (0, 255, 0)
                                else:
                                    label = f"ASL: {predicted_class.upper()} ({confidence:.2f}) [LOW]"
                                    color = (0, 165, 255)  # Orange for low confidence
                                
                                cv2.putText(annotated_frame, label, (x1, y1 - 10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                                
                                # Keypoints drawing removed for cleaner inference display
                            except Exception as e:
                                print(f"Prediction error: {e}")
                                cv2.putText(annotated_frame, "Prediction error", (x1, y1 - 10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # If no hand detected, show message
        if not detected_hand:
            cv2.putText(annotated_frame, "No hand detected", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display frame
        cv2.imshow("Real-time ASL Recognition", annotated_frame)
        
        frame_count += 1
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nRecognition ended")

if __name__ == '__main__':
    realtime_asl_recognition()

