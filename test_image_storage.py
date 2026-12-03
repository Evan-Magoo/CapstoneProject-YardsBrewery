
import os
import cv2

from session_manager import InspectionSession
from image_storage import save_defective_can


# Start inspection session
session = InspectionSession()
session.start_session()

# Load test can image
image_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "test_images",
    "test_can.jpg"
)

frame = cv2.imread(image_path)

if frame is None:
    raise FileNotFoundError("Could not load test_can.jpg")

# Simulate a defective can
can_number = 1
defect_type = "Dent"
confidence = 0.96

# Save image and database record
save_defective_can(
    session.session_id,
    can_number,
    frame,
    defect_type,
    confidence
)

# Record failed can
session.record_fail()

# End inspection session
session.end_session()
