# This file is for training the YOLO26 Classification Model
# This model will read the entire image that is input and
# classifies it into one category.

from ultralytics import YOLO

model = YOLO("yolo26n-cls.pt")

results = model.train(
    # --- DATASET & DURATION ---
    data="training_data",        # Path to your dataset folder (containing train/ and val/ subfolders) or .yaml file for detection
    epochs=150,                  # Maximum number of full passes through your training dataset
    patience=30,                 # Early stopping: halts training if validation accuracy stops improving for 25 straight epochs (prevents overfitting)

    # --- INPUT RESOLUTION & HARDWARE ---
    imgsz=640,                   # Resizes input images to 640x640 pixels; gives high detail for tiny rim/surface defects while running fast on Hailo-8
    batch=32,                    # Number of images processed simultaneously per step; 32 fits comfortably in M3 Pro unified memory at 640x640
    device="mps",                # Uses Apple's Metal Performance Shaders (your M3 Pro GPU) for fast local training
    workers=4,                   # Number of CPU background threads loading and augmenting images; 4 prevents macOS multiprocessing overhead

    # --- OPTIMIZER & LEARNING RATE ---
    optimizer="AdamW",           # Adaptive optimizer that converges smoothly and resists overfitting on smaller industrial datasets
    lr0=0.001,                   # Initial learning rate; kept conservative (0.001) so pretrained weights adapt gently to subtle metal defects
    lrf=0.01,                    # Final learning rate multiplier (ends at lr0 * 0.01 = 0.00001) to fine-tune weights near the end of training

    # --- GEOMETRIC AUGMENTATIONS (CONVEYOR-TUNED) ---
    augment=True,                # Master switch enabling data augmentation during training
    degrees=180.0,               # Randomly rotates cans up to ±180° (ideal for top-down cameras; change to 5.0 if viewing cans from the side)
    fliplr=0.5,                  # 50% chance to mirror images horizontally (doubles effective training variety for symmetrical cans)
    flipud=0.5,                  # 50% chance to flip images vertically (safe for top-down views; set to 0.0 for side-view cans)
    translate=0.1,               # Shifts image up to ±10% horizontally/vertically to simulate slight belt alignment variations
    scale=0.1,                   # Zooms in/out up to ±10% to account for minor distance or can-height tolerances
    shear=0.0,                   # Disabled (0.0) so circular can rims are never warped into ovals
    perspective=0.0,             # Disabled (0.0) because your camera angle relative to the conveyor is fixed

    # --- MULTI-IMAGE & COLOR AUGMENTATIONS (B&W TUNED) ---
    mosaic=0.0,                  # Disabled (0.0); stitching 4 images together is unhelpful for single-can conveyor framing
    mixup=0.0,                   # Disabled (0.0); blending two cans on top of each other hides hairline dents and creases
    hsv_h=0.0,                   # Disabled (0.0) because images are black-and-white (no color hue exists)
    hsv_s=0.0,                   # Disabled (0.0) because grayscale images have zero color saturation
    hsv_v=0.20,                  # Varies brightness/exposure by ±20% so the model handles minor LED ring-light glare and shadow shifts
)