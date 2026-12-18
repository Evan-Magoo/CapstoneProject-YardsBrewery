
from pathlib import Path
from ultralytics import YOLO

# Project paths
PROJECT_DIRECTORY = Path(__file__).parent

MODEL_PATH = PROJECT_DIRECTORY / "can_grading_model.pt"

INPUT_FOLDER = (
    PROJECT_DIRECTORY / "test_images" / "batch_input"
)

# Load trained YOLO model
model = YOLO(str(MODEL_PATH))

# Find images
supported_formats = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

image_files = [
    str(file)
    for file in sorted(INPUT_FOLDER.iterdir())
    if file.is_file()
    and file.suffix.lower() in supported_formats
]

print("Images found:", len(image_files))

print("\n========== YOLO BATCH PREDICTIONS ==========")

# Run classification
results = model.predict(
    source=image_files,
    imgsz=224,
    verbose=False
)

good_count = 0
bad_count = 0
no_can_count = 0

for result in results:

    predicted_class = result.probs.top1
    confidence = float(result.probs.top1conf)

    class_name = model.names[predicted_class]

    print("\nImage:", Path(result.path).name)
    print("Prediction:", class_name)
    print(f"Confidence: {confidence:.2%}")

    if class_name == "good_cans":
        good_count += 1

    elif class_name == "bad_cans":
        bad_count += 1

    elif class_name == "no_cans":
        no_can_count += 1

print("\n========== CLASSIFICATION SUMMARY ==========")
print("Good cans:", good_count)
print("Bad cans:", bad_count)
print("No cans:", no_can_count)
print("Total images:", len(results))
print("============================================")
