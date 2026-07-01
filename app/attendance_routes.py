from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.database import DatabaseManager, get_db
from app.attendance_repository import AttendanceRepository
from app.attendance_service import AttendanceService

router = APIRouter(tags=["Attendance"])

# Request/Response Models
class CheckInRequest(BaseModel):
    employee_id: str = Field(..., alias="employeeId")
    confidence: float

    model_config = {
        "populate_by_name": True
    }

class CheckInResponse(BaseModel):
    status: str
    message: str
    check_in: Optional[str] = Field(default=None, alias="checkIn")

    model_config = {
        "populate_by_name": True
    }

class CheckOutRequest(BaseModel):
    employee_id: str = Field(..., alias="employeeId")

    model_config = {
        "populate_by_name": True
    }

class CheckOutResponse(BaseModel):
    status: str
    message: str
    check_out: Optional[str] = Field(default=None, alias="checkOut")

    model_config = {
        "populate_by_name": True
    }

class AttendanceRecordResponse(BaseModel):
    id: int
    employee_id: str = Field(..., alias="employeeId")
    employee_name: Optional[str] = Field(default=None, alias="employeeName")
    attendance_date: str = Field(..., alias="attendanceDate")
    check_in: str = Field(..., alias="checkIn")
    check_out: Optional[str] = Field(default=None, alias="checkOut")
    status: str
    device: Optional[str] = None
    confidence: Optional[float] = None
    created_at: Optional[str] = Field(default=None, alias="createdAt")

    model_config = {
        "populate_by_name": True
    }

class DashboardResponse(BaseModel):
    today_present_count: int = Field(..., alias="todayPresentCount")
    today_absent_count: int = Field(..., alias="todayAbsentCount")
    late_count: int = Field(..., alias="lateCount")
    registered_employees: int = Field(..., alias="registeredEmployees")
    today_visitors: int = Field(..., alias="todayVisitors")

    model_config = {
        "populate_by_name": True
    }

# Dependency Injection Helpers
def get_attendance_service(db: DatabaseManager = Depends(get_db)) -> AttendanceService:
    repo = AttendanceRepository(db)
    return AttendanceService(repo)

# Today's visitors volatile session cache
# (This allows us to track real-time unique unknown visitors detected during this execution session)
visitor_counter = 0

@router.post("/attendance/checkin", response_model=CheckInResponse)
def checkin_endpoint(payload: CheckInRequest, service: AttendanceService = Depends(get_attendance_service)):
    """Marks attendance check-in for an employee."""
    success, result = service.check_in(
        employee_id=payload.employee_id,
        confidence=payload.confidence,
        device="API"
    )
    if not success and result.get("status") == "error":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.get("message")
        )
    return CheckInResponse(
        status=result["status"],
        message=result["message"],
        checkIn=result.get("checkIn")
    )

@router.post("/attendance/checkout", response_model=CheckOutResponse)
def checkout_endpoint(payload: CheckOutRequest, service: AttendanceService = Depends(get_attendance_service)):
    """Marks checkout for today's attendance."""
    result = service.check_out(employee_id=payload.employee_id)
    if result.get("status") == "error":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.get("message")
        )
    return CheckOutResponse(
        status=result["status"],
        message=result["message"],
        checkOut=result.get("checkOut")
    )

@router.get("/attendance/today", response_model=List[AttendanceRecordResponse])
def get_today_attendance(db: DatabaseManager = Depends(get_db)):
    """Returns today's attendance records."""
    repo = AttendanceRepository(db)
    date_str = datetime.now().strftime("%Y-%m-%d")
    records = repo.get_by_date(date_str)
    
    return [
        AttendanceRecordResponse(
            id=r["id"],
            employeeId=r["employee_id"],
            employeeName=r.get("employee_name"),
            attendanceDate=r["attendance_date"],
            checkIn=r["check_in"],
            checkOut=r.get("check_out"),
            status=r["status"],
            device=r.get("device"),
            confidence=r.get("confidence"),
            createdAt=r.get("created_at")
        )
        for r in records
    ]

@router.get("/attendance/{employeeId}", response_model=List[AttendanceRecordResponse])
def get_employee_attendance_history(employeeId: str, db: DatabaseManager = Depends(get_db)):
    """Returns attendance history for a specific employee."""
    repo = AttendanceRepository(db)
    records = repo.get_history(employeeId)
    return [
        AttendanceRecordResponse(
            id=r["id"],
            employeeId=r["employee_id"],
            employeeName=r.get("employee_name"),
            attendanceDate=r["attendance_date"],
            checkIn=r["check_in"],
            checkOut=r.get("check_out"),
            status=r["status"],
            device=r.get("device"),
            confidence=r.get("confidence"),
            createdAt=r.get("created_at")
        )
        for r in records
    ]

@router.get("/dashboard", response_model=DashboardResponse)
def get_dashboard(db: DatabaseManager = Depends(get_db)):
    """Returns dashboard attendance metrics."""
    repo = AttendanceRepository(db)
    date_str = datetime.now().strftime("%Y-%m-%d")
    metrics = repo.get_dashboard_metrics(date_str)
    
    # Merge today's visitors count from the session cache
    metrics["todayVisitors"] = visitor_counter
    
    return DashboardResponse(
        todayPresentCount=metrics["todayPresentCount"],
        todayAbsentCount=metrics["todayAbsentCount"],
        lateCount=metrics["lateCount"],
        registeredEmployees=metrics["registeredEmployees"],
        todayVisitors=metrics["todayVisitors"]
    )
