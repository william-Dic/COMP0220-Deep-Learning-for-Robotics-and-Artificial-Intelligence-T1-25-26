# ASL Sign Language Recognition Project

## Project Structure

```
ASL/
├── training/              # Training scripts
│   ├── train_asl_model.py                    # Train with Sign MNIST dataset
│   ├── train_from_collected_data.py           # Train with collected real-world data (ResNet18)
│   ├── train_with_resnet34.py                 # Train with ResNet34 (larger model)
│   ├── finetune_asl_model.py                  # Fine-tune with collected data
│   └── finetune_with_roboflow.py              # Fine-tune with Roboflow dataset
│
├── inference/            # Real-time inference scripts
│   ├── realtime_asl_recognition_resnet18.py  # Real-time recognition (ResNet18)
│   └── realtime_asl_recognition_resnet34.py  # Real-time recognition (ResNet34)
│
├── utils/                # Utility and diagnostic scripts
│   ├── diagnose_model.py                      # Diagnose model performance issues
│   ├── check_model.py                        # Check model structure
│   ├── check_csv_dataset.py                  # Check CSV dataset format
│   └── test_model_on_sample.py               # Test model on sample images
│
├── models/               # Trained models
│   ├── best_asl_model.pth                    # ResNet18 model (Sign MNIST)
│   ├── best_asl_model_real.pth               # ResNet18 model (real-world data)
│   ├── best_asl_model_resnet34.pth           # ResNet34 model
│   └── class_mapping.json                    # Class index to letter mapping
│
├── asl_MINST/            # Sign MNIST dataset
└── asl_letters/          # Roboflow ASL Letters dataset
```

## Quick Start

### Training

1. **Train with collected real-world data (ResNet18):**
   ```bash
   cd ASL/training
   python train_from_collected_data.py
   ```

2. **Train with ResNet34 (better performance):**
   ```bash
   cd ASL/training
   python train_with_resnet34.py
   ```

3. **Fine-tune existing model:**
   ```bash
   cd ASL/training
   python finetune_asl_model.py
   ```

### Inference

1. **Real-time recognition with ResNet18:**
   ```bash
   cd ASL/inference
   python realtime_asl_recognition_resnet18.py
   ```

2. **Real-time recognition with ResNet34:**
   ```bash
   cd ASL/inference
   python realtime_asl_recognition_resnet34.py
   ```

### Utilities

- **Diagnose model issues:**
  ```bash
  cd ASL/utils
  python diagnose_model.py
  ```

## Model Information

- **ResNet18**: ~11M parameters, faster inference, good for basic tasks
- **ResNet34**: ~21M parameters, better accuracy, recommended for production

## Data Sources

1. **Sign MNIST**: CSV format, 28x28 grayscale images
2. **Collected Real-world Data**: 224x224 RGB images from YOLO hand detection
3. **Roboflow ASL Letters**: Public dataset (optional)

## Notes

- All models use 24 classes (a-z excluding j and z)
- Models are saved in `models/` directory
- Class mapping is saved in `models/class_mapping.json`
- Real-time inference requires YOLO hand detection model

