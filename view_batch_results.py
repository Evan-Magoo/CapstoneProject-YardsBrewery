
import os
import cv2

from derby_db import connect_database


def view_batch_results():

    session_id = input("Enter your inspection session ID: ").strip()

    connection = connect_database()
    cursor = connection.cursor()

    try:
        # Retrieve inspection session summary
        cursor.execute("""
            SELECT SESSION_ID, START_TIME, END_TIME,
                   TOTAL_CANS, PASSED_CANS, FAILED_CANS
            FROM INSPECTION_SESSIONS
            WHERE SESSION_ID = ?
        """, (session_id,))

        session = cursor.fetchone()

        if session is None:
            print("Inspection session not found.")
            return

        print("\n========== INSPECTION SESSION ==========")
        print("Session ID:", session[0])
        print("Start time:", session[1])
        print("End time:", session[2])
        print("Total cans:", session[3])
        print("Passed:", session[4])
        print("Failed:", session[5])

        # Retrieve defective can records
        cursor.execute("""
            SELECT CAN_NUMBER, INSPECTION_TIME,
                   DEFECT_TYPE, CONFIDENCE,
                   IMAGE_PATH, IMAGE_SIZE
            FROM DEFECTIVE_CANS
            WHERE SESSION_ID = ?
            ORDER BY CAN_NUMBER
        """, (session_id,))

        records = cursor.fetchall()

        print("\n========== SAVED IMAGE RECORDS ==========")

        for record in records:
            can_number = record[0]
            defect_type = record[2]
            confidence = record[3]
            image_path = record[4]
            image_size = record[5]

            print(f"\nCan number: {can_number}")
            print("Defect:", defect_type)
            print("Confidence:", confidence)
            print("Image size:", image_size, "bytes")
            print("Image exists:", os.path.exists(image_path))
            print("Image path:", image_path)

            # Display the saved image
            if os.path.exists(image_path):
                image = cv2.imread(image_path)

                if image is not None:
                    cv2.imshow(
                        f"Can Number {can_number}",
                        image
                    )

                    print("Press any key to view the next image.")
                    print("Press Q to stop viewing.")

                    key = cv2.waitKey(0)

                    cv2.destroyAllWindows()

                    if key & 0xFF == ord("q"):
                        break

        print("\nTotal database records retrieved:", len(records))

    finally:
        cursor.close()
        connection.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    view_batch_results()
