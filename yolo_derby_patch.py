
from pathlib import Path
import cv2
from ultralytics import YOLO
from session_manager import InspectionSession
from image_storage import save_defective_can


# Project paths
PROJECT_DIRECTORY = Path(__file__).parent

MODEL_PATH = PROJECT_DIRECTORY / "can_grading_model.pt"

INPUT_FOLDER = (
    PROJECT_DIRECTORY / "test_images" / "batch_input"
)

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def run_yolo_derby_test():

    # Load YOLO model
    print("Loading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    # Find input images
    image_files = sorted([
        file for file in INPUT_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_FORMATS
    ])

    if not image_files:
        print("No images found!")
        return

    print("Images found:", len(image_files))

    # Run YOLO classification
    print("\nRunning YOLO predictions...")

    results = model.predict(
        source=[str(file) for file in image_files],
        imgsz=224,
        verbose=False
    )

    # Start inspection session
    session = InspectionSession()
    session.start_session()

    good_count = 0
    bad_count = 0
    no_can_count = 0
    error_count = 0

    # Physical can numbering
    can_number = 0

    try:

        for result in results:

            image_name = Path(result.path).name

            # Get prediction
            predicted_class = result.probs.top1
            confidence = float(result.probs.top1conf)

            class_name = model.names[predicted_class]

            print("\nImage:", image_name)
            print("Prediction:", class_name)
            print(f"Confidence: {confidence:.2%}")

            # Ignore images without cans
            if class_name == "no_cans":
                no_can_count += 1
                print("No can detected. Skipping.")
                continue

            # Assign physical can number
            next_can_number = can_number + 1

            # GOOD CAN
            if class_name == "good_cans":

                session.record_pass()
                can_number = next_can_number
                good_count += 1

                print("Good can recorded.")

            # BAD CAN
            elif class_name == "bad_cans":

                frame = cv2.imread(result.path)

                if frame is None:
                    print("Could not load image for storage.")
                    error_count += 1
                    continue

                try:

                    save_defective_can(
                        session.session_id,
                        next_can_number,
                        frame,
                        class_name,
                        confidence
                    )

                    session.record_fail()
                    can_number = next_can_number
                    bad_count += 1

                    print("Defective can recorded.")

                except Exception as error:
                    error_count += 1
                    print("Storage error:", error)

            else:
                print("Unknown classification. Skipping.")
                error_count += 1

    finally:
        # Save final session totals
        session.end_session()

    print("\n========== YOLO + DERBY SUMMARY ==========")
    print("Good cans:", good_count)
    print("Bad cans:", bad_count)
    print("No cans:", no_can_count)
    print("Storage/processing errors:", error_count)
    print("Total cans recorded:", session.total_cans)
    print("Session ID:", session.session_id)
    print("==========================================")


if __name__ == "__main__":
    run_yolo_derby_test()
