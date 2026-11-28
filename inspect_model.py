
from ultralytics import YOLO

# Load your trained YOLO model
model = YOLO("can_grading_model.pt")

# Display model information
print("\n========== MODEL INFORMATION ==========")

print("Model type:", type(model))
print("Model names:", model.names)

print("\nNumber of classes:", len(model.names))

print("\nClass labels:")
for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")

print("\n========== MODEL DETAILS ==========")
print(model.info())
