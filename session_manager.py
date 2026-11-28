
import uuid
from datetime import datetime, timezone

from derby_db import connect_database


class InspectionSession:

    def __init__(self):
        self.session_id = None
        self.total_cans = 0
        self.passed_cans = 0
        self.failed_cans = 0

    def start_session(self):
        # Generate a unique session ID
        self.session_id = (
            "SESSION_" + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_" + uuid.uuid4().hex[:6]
        )

        start_time = datetime.now(timezone.utc).isoformat()

        connection = connect_database()
        cursor = connection.cursor()

        try:
            cursor.execute("""
                INSERT INTO INSPECTION_SESSIONS
                (SESSION_ID, START_TIME, TOTAL_CANS,
                 PASSED_CANS, FAILED_CANS)
                VALUES (?, ?, 0, 0, 0)
            """, (self.session_id, start_time))

            connection.commit()

            print("Inspection session started!")
            print("Session ID:", self.session_id)

        finally:
            cursor.close()
            connection.close()

        return self.session_id

    def record_pass(self):
        self.total_cans += 1
        self.passed_cans += 1

    def record_fail(self):
        self.total_cans += 1
        self.failed_cans += 1

    def end_session(self):
        if self.session_id is None:
            print("No active inspection session.")
            return

        end_time = datetime.now(timezone.utc).isoformat()

        connection = connect_database()
        cursor = connection.cursor()

        try:
            cursor.execute("""
                UPDATE INSPECTION_SESSIONS
                SET END_TIME = ?,
                    TOTAL_CANS = ?,
                    PASSED_CANS = ?,
                    FAILED_CANS = ?
                WHERE SESSION_ID = ?
            """, (
                end_time,
                self.total_cans,
                self.passed_cans,
                self.failed_cans,
                self.session_id
            ))

            connection.commit()

            print("\nInspection session completed!")
            print("Total cans:", self.total_cans)
            print("Passed:", self.passed_cans)
            print("Failed:", self.failed_cans)

        finally:
            cursor.close()
            connection.close()
