
from session_manager import InspectionSession

# Create a new inspection session
session = InspectionSession()

# Start session
session.start_session()

# Simulate 10 inspected cans
for i in range(7):
    session.record_pass()

for i in range(3):
    session.record_fail()

# End session
session.end_session()
