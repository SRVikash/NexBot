import sqlite3
import logging
from typing import List, Dict, Any, Optional
from app.database import DatabaseManager

logger = logging.getLogger(__name__)

class AttendanceRepository:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def get_by_date(self, date_str: str) -> List[Dict[str, Any]]:
        """Retrieves all attendance records for a specific date."""
        query = """
        SELECT a.id, a.employee_id, e.employee_name, a.attendance_date, a.check_in, a.check_out, a.status, a.device, a.confidence, a.created_at
        FROM attendance a
        LEFT JOIN employees e ON a.employee_id = e.employee_id
        WHERE a.attendance_date = ?
        """
        try:
            with self.db_manager.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (date_str,))
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as e:
            logger.error(f"Error fetching attendance for date {date_str}: {e}")
            return []

    def get_by_employee_and_date(self, employee_id: str, date_str: str) -> Optional[Dict[str, Any]]:
        """Retrieves an attendance record for a specific employee on a specific date."""
        query = """
        SELECT id, employee_id, attendance_date, check_in, check_out, status, device, confidence, created_at
        FROM attendance
        WHERE employee_id = ? AND attendance_date = ?
        """
        try:
            with self.db_manager.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (employee_id, date_str))
                row = cursor.fetchone()
                return dict(row) if row else None
        except sqlite3.Error as e:
            logger.error(f"Error fetching attendance for employee {employee_id} on {date_str}: {e}")
            return None

    def insert_attendance(
        self, employee_id: str, date_str: str, check_in: str, status: str, confidence: float, device: str
    ) -> bool:
        """Inserts a new attendance check-in record."""
        query = """
        INSERT INTO attendance (employee_id, attendance_date, check_in, status, confidence, device)
        VALUES (?, ?, ?, ?, ?, ?)
        """
        try:
            with self.db_manager.get_connection() as conn:
                conn.execute(query, (employee_id, date_str, check_in, status, confidence, device))
                conn.commit()
            logger.info(f"Attendance inserted for {employee_id} on {date_str} as {status}.")
            return True
        except sqlite3.Error as e:
            logger.error(f"Error inserting attendance for {employee_id}: {e}")
            return False

    def update_checkout(self, employee_id: str, date_str: str, check_out: str) -> bool:
        """Updates the check-out time for a specific employee on a specific date."""
        query = """
        UPDATE attendance
        SET check_out = ?
        WHERE employee_id = ? AND attendance_date = ? AND check_out IS NULL
        """
        try:
            with self.db_manager.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (check_out, employee_id, date_str))
                conn.commit()
                if cursor.rowcount > 0:
                    logger.info(f"Check-out updated for {employee_id} on {date_str} at {check_out}.")
                    return True
                else:
                    logger.warning(f"No active check-in record found to check-out for {employee_id} on {date_str}.")
                    return False
        except sqlite3.Error as e:
            logger.error(f"Error updating check-out for {employee_id}: {e}")
            return False

    def get_history(self, employee_id: str) -> List[Dict[str, Any]]:
        """Retrieves attendance history for a specific employee."""
        query = """
        SELECT a.id, a.employee_id, e.employee_name, a.attendance_date, a.check_in, a.check_out, a.status, a.device, a.confidence, a.created_at
        FROM attendance a
        LEFT JOIN employees e ON a.employee_id = e.employee_id
        WHERE a.employee_id = ?
        ORDER BY a.attendance_date DESC
        """
        try:
            with self.db_manager.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (employee_id,))
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as e:
            logger.error(f"Error fetching attendance history for {employee_id}: {e}")
            return []

    def get_dashboard_metrics(self, date_str: str) -> Dict[str, Any]:
        """Calculates dashboard metrics for the given date."""
        try:
            with self.db_manager.get_connection() as conn:
                cursor = conn.cursor()
                
                # 1. Total Registered Employees
                cursor.execute("SELECT COUNT(*) FROM employees")
                total_employees = cursor.fetchone()[0]
                
                # 2. Today's Present Count (status = 'Present', 'Late', 'Half Day')
                cursor.execute(
                    "SELECT COUNT(*) FROM attendance WHERE attendance_date = ? AND status IN ('Present', 'Late', 'Half Day')",
                    (date_str,)
                )
                present_count = cursor.fetchone()[0]
                
                # 3. Late Count (status = 'Late')
                cursor.execute(
                    "SELECT COUNT(*) FROM attendance WHERE attendance_date = ? AND status = 'Late'",
                    (date_str,)
                )
                late_count = cursor.fetchone()[0]
                
                # Calculate Absent Count
                absent_count = max(0, total_employees - present_count)
                
                return {
                    "todayPresentCount": present_count,
                    "todayAbsentCount": absent_count,
                    "lateCount": late_count,
                    "registeredEmployees": total_employees,
                    "todayVisitors": 0  # To be populated from volatile session cache or logs if needed
                }
        except sqlite3.Error as e:
            logger.error(f"Error fetching dashboard metrics: {e}")
            return {
                "todayPresentCount": 0,
                "todayAbsentCount": 0,
                "lateCount": 0,
                "registeredEmployees": 0,
                "todayVisitors": 0
            }
