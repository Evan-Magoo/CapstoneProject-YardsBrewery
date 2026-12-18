
import os
import cv2

from datetime import datetime, timezone
from derby_db import connect_database


# Main image storage directory
PROJECT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIRECTORY = os.path.join(PROJECT_DIRECTORY, "images")


def save_defective_can(
    session_id,
    can_number,
    frame,
    defect_type,
    confidence
):
    # Create a folder for this inspection session
    session_folder = os.path.join(IMAGE_DIRECTORY, session_id)
    os.makedirs(session_folder, exist_ok=True)

    # Generate image filename
    filename = f"can_{can_number:04d}.jpg"
    image_path = os.path.join(session_folder, filename)

    # Save image using OpenCV
    success = cv2.imwrite(
        image_path,
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    if not success:
        raise IOError("Could not save defective can image.")

    # Get image file size
    image_size = os.path.getsize(image_path)

    # Record inspection timestamp
    inspection_time = datetime.now(timezone.utc).isoformat()

    # Insert defective can information into Derby
    connection = connect_database()
    cursor = connection.cursor()

    try:
        cursor.execute("""
            INSERT INTO DEFECTIVE_CANS (
                SESSION_ID,
                CAN_NUMBER,
                INSPECTION_TIME,
                DEFECT_TYPE,
                CONFIDENCE,
                IMAGE_PATH,
                IMAGE_SIZE
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            can_number,
            inspection_time,
            defect_type,
            confidence,
            image_path,
            image_size
        ))

        connection.commit()

        print("Defective can saved successfully!")
        print("Image:", image_path)
        print("Defect:", defect_type)
        print("Confidence:", confidence)

        return image_path

    except Exception:
        # Remove image if database insertion fails
        if os.path.exists(image_path):
            os.remove(image_path)
        raise

    finally:
        cursor.close()
        connection.close()
