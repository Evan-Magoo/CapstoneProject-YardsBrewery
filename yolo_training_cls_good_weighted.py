# This file is for training the YOLO26 Classification Model
# This model will read the entire image that is input and
# classifies it into one category.

import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.classify import ClassificationTrainer

# Alphabetical order of subfolders in training_data/train:
# [crushed_can, damaged_can_body, damaged_rim, deformed_rim, good_cans, no_cans]
CLASS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 4.0, 1.0]


class WeightedGoodCanTrainer(ClassificationTrainer):
    """Classification trainer with per-class cross-entropy weights favoring good_cans."""

    def criterion(self, preds, batch):
        logits = preds[0] if isinstance(preds, (tuple, list)) else preds
        targets = batch["cls"].to(logits.device).long()
        weights = torch.tensor(CLASS_WEIGHTS, dtype=logits.dtype, device=logits.device)
        loss = F.cross_entropy(logits, targets, weight=weights)
        return loss, loss.detach()


def main():
    model = YOLO("yolo26n-cls.pt")

    results = model.train(
        # --- CUSTOM WEIGHTED TRAINER ---
        trainer=WeightedGoodCanTrainer,

        # --- DATASET & DURATION ---
        data="training_data",        # Path to your dataset folder (containing train/ and val/ subfolders)
        epochs=150,                  # Maximum number of full passes through your training dataset
        patience=30,                 # Early stopping: halts training if validation accuracy stops improving for 30 straight epochs (prevents overfitting)

        # --- INPUT RESOLUTION & HARDWARE ---
        imgsz=640,                   # Resizes input images to 640x640 pixels; gives high detail for tiny rim/surface defects while running fast on Hailo-8
        batch=32,                    # Number of images processed simultaneously per step; 32 fits comfortably in M3 Pro unified memory at 640x640
        device="mps",                # Uses Apple's Metal Performance Shaders (your M3 Pro GPU) for fast local training
        workers=4,                   # Number of CPU background threads loading and augmenting images; 4 prevents macOS multiprocessing overhead

        # --- OPTIMIZER & LEARNING RATE ---
        optimizer="AdamW",           # Adaptive optimizer that converges smoothly and resists overfitting on smaller industrial datasets
        lr0=0.001,                   # Initial learning rate; kept conservative (0.001) so pretrained weights adapt gently to subtle metal defects
        lrf=0.01,                    # Final learning rate multiplier (ends at lr0 * 0.01 = 0.00001) to fine-tune weights near the end of training
        cos_lr=True,

        # --- GEOMETRIC AUGMENTATIONS (CONVEYOR-TUNED) ---
        fliplr=0.5,                  # 50% chance to mirror images horizontally (doubles effective training variety for symmetrical cans)
        flipud=0.5,                  # 50% chance to flip images vertically (safe for top-down views; set to 0.0 for side-view cans)
        scale=0.1,                   # Zooms in/out up to ±10% to account for minor distance or can-height tolerances

        # --- MULTI-IMAGE & COLOR AUGMENTATIONS (B&W TUNED) ---
        hsv_h=0.0,                   # Disabled (0.0) because images are black-and-white (no color hue exists)
        hsv_s=0.0,                   # Disabled (0.0) because grayscale images have zero color saturation
        hsv_v=0.20,                  # Varies brightness/exposure by ±20% so the model handles minor LED ring-light glare and shadow shifts

        # --- PRESERVE SMALL DEFECTS ---
        auto_augment=None,
        erasing=0.0,

        # --- LOGGING & REPRODUCTIVITY ---
        seed=42,
        plots=True,
    )
    return results


if __name__ == "__main__":
    main()