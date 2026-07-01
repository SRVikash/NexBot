import logging
from datetime import datetime
from typing import Dict, Any, Tuple
from app.config import settings
from app.attendance_repository import AttendanceRepository

logger = logging.getLogger(__name__)

class AttendanceService:
    def __init__(self, repository: AttendanceRepository):
        self.repository = repository

    def _determine_status(self, current_time_str: str) -> str:
        """Determines the attendance status based on the configured thresholds."""
        try:
            # current_time_str is in HH:MM format (24-hour)
            current_time = datetime.strptime(current_time_str, "%H:%M").time()
            late_time = datetime.strptime(settings.LATE_THRESHOLD, "%H:%M").time()
            half_day_time = datetime.strptime(settings.HALF_DAY_THRESHOLD, "%H:%M").time()

            if current_time >= half_day_time:
                return "Half Day"
            elif current_time >= late_time:
                return "Late"
            else:
                return "Present"
        except Exception as e:
            logger.error(f"Error determining attendance status for time {current_time_str}: {e}")
            return "Present"

    def check_in(self, employee_id: str, confidence: float, device: str = "Webcam") -> Tuple[bool, Dict[str, Any]]:
        """
        Marks attendance check-in for an employee once per day.
        Returns (success, result_dict).
        """
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_24h = now.strftime("%H:%M")
        time_12h = now.strftime("%I:%M %p")  # Formatted e.g. "09:03 AM"

        # Check duplicate check-in
        existing = self.repository.get_by_employee_and_date(employee_id, date_str)
        if existing:
            logger.info(f"Duplicate Check-In attempt by {employee_id} on {date_str}.")
            # The existing check_in is already in 12-hour format or we return it
            # We must convert check_in time to the required "09:02 AM" format
            try:
                # If check_in is stored as "09:02 AM", return it directly
                # If it's stored in a different format, we format it cleanly.
                check_in_time = existing["check_in"]
            except Exception:
                check_in_time = time_12h
                
            return False, {
                "status": "already_checked_in",
                "message": "Already Checked In",
                "checkIn": check_in_time
            }

        # Determine status
        status = self._determine_status(time_24h)

        # Insert to DB
        success = self.repository.insert_attendance(
            employee_id=employee_id,
            date_str=date_str,
            check_in=time_12h,
            status=status,
            confidence=confidence,
            device=device
        )

        if success:
            logger.info(f"Employee Recognized: {employee_id}. Attendance Marked as {status}.")
            return True, {
                "status": "success",
                "message": "Attendance Marked",
                "checkIn": time_12h
            }
        else:
            logger.error(f"Database Error: Failed to mark attendance for {employee_id}.")
            return False, {
                "status": "error",
                "message": "Database error occurred."
            }

    def check_out(self, employee_id: str) -> Dict[str, Any]:
        """Marks check-out for an employee today."""
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_12h = now.strftime("%I:%M %p")

        success = self.repository.update_checkout(employee_id, date_str, time_12h)
        if success:
            logger.info(f"Employee checkout recorded: {employee_id} at {time_12h}.")
            return {
                "status": "success",
                "message": "Checkout Recorded",
                "checkOut": time_12h
            }
        else:
            return {
                "status": "error",
                "message": "Failed to update checkout. Ensure check-in exists and checkout was not already recorded."
            }
