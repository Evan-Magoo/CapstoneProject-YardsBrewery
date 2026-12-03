
import os
from pathlib import Path

from session_manager import InspectionSession
from image_storage import save_defective_can

import cv2


# Project directory
PROJECT_DIRECTORY = Path(__file__).parent

# Input image folder
INPUT_FOLDER = PROJECT_DIRECTORY / "test_images" / "batch_input"

# Supported image formats
SUPPORTED_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def run_batch_test():

    # Find all images in the input folder
    image_files = sorted([
        file for file in INPUT_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_FORMATS
    ])

    if not image_files:
        print("No images found in batch_input!")
        return

    print(f"Found {len(image_files)} images.")

    # Create inspection session
    session = InspectionSession()
    session.start_session()

    successful_saves = 0
    failed_saves = 0

    try:
        for image_file in image_files:

            # Load image
            frame = cv2.imread(str(image_file))

            if frame is None:
                print(f"Could not read: {image_file.name}")
                failed_saves += 1
                continue

            # Assign can number
            can_number = successful_saves + failed_saves + 1

            # Placeholder classification for testing
            defect_type = "Unclassified (Batch Test)"
            confidence = None

            try:
                # Save image and metadata
                save_defective_can(
                    session.session_id,
                    can_number,
                    frame,
                    defect_type,
                    confidence
                )

                # Record failed can
                session.record_fail()
                successful_saves += 1

                print(f"Processed {image_file.name}")

            except Exception as error:
                failed_saves += 1
                print(f"Error processing {image_file.name}: {error}")

    finally:
        # Finish inspection session
        session.end_session()

    print("\n========== BATCH TEST SUMMARY ==========")
    print("Images found:", len(image_files))
    print("Successfully saved:", successful_saves)
    print("Failed to process:", failed_saves)
    print("Session ID:", session.session_id)
    print("========================================")


if __name__ == "__main__":
    run_batch_test()
