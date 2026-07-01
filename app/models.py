from pydantic import BaseModel, Field
from typing import Optional

class HealthResponse(BaseModel):
    status: str = "healthy"
    model_loaded: bool

class RecognitionResponse(BaseModel):
    recognized: bool
    employeeId: Optional[str] = Field(default=None, alias="employeeId")
    employeeName: Optional[str] = Field(default=None, alias="employeeName")
    confidence: Optional[float] = Field(default=None)

    model_config = {
        "populate_by_name": True
    }

class RegisterRequest(BaseModel):
    employee_id: str = Field(..., alias="employeeId")
    employee_name: str = Field(..., alias="employeeName")

    model_config = {
        "populate_by_name": True
    }

class RegisterResponse(BaseModel):
    status: str
    employee_id: str = Field(..., alias="employeeId")

    model_config = {
        "populate_by_name": True
    }

class EmployeeResponse(BaseModel):
    employee_id: str = Field(..., alias="employeeId")
    employee_name: str = Field(..., alias="employeeName")
    embedding_path: Optional[str] = Field(default=None, alias="embeddingPath")
    registered_at: Optional[str] = Field(default=None, alias="registeredAt")

    model_config = {
        "populate_by_name": True
    }
