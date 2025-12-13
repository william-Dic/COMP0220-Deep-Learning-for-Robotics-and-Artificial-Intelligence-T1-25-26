from ultralytics import YOLO

def train_hand_model():
    """
    Trains a YOLO11 Pose model specifically on the Hand Keypoints dataset.
    
    This script will:
    1. Download the 'yolo11n-pose.pt' pretrained model.
    2. Download the 'hand-keypoints' dataset (approx 370MB) automatically.
    3. Fine-tune the model to detect hands and their 21 keypoints.
    
    NOTE: Training is much faster on a GPU. If running on CPU, this may take hours.
    """
    
    # 1. Load the model recommended in the Ultralytics docs
    # We use 'yolo11n-pose.pt' as the starting point.
    print("Loading base model (yolo11n-pose.pt)...")
    model = YOLO('yolo11n-pose.pt') 

    # 2. Train the model
    # 'data' argument: 'hand-keypoints.yaml' is a built-in dataset config in Ultralytics.
    # 'epochs': The docs recommend 100, but 50 is often enough for a good result.
    # 'imgsz': 640 is the standard input size.
    print("Starting training... (Press Ctrl+C to stop if needed)")
    
    results = model.train(
        data='hand-keypoints.yaml', 
        epochs=8, 
        imgsz=640, 
        plots=True
    )
    
    print("Training Complete!")
    print(f"Your custom model is saved at: {results.save_dir}/weights/best.pt")
    print("You can now run 'hand_detection_yolo.py' to use this model.")

if __name__ == '__main__':
    # This block is necessary for multiprocessing on Windows/Mac
    train_hand_model()