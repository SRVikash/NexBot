import io
import logging
from typing import List
from contextlib import asynccontextmanager
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, status
from app.config import settings
from app.database import DatabaseManager, get_db
from app.detector import FaceDetector
from app.recognizer import FaceRecognizer
from app.camera import CameraService
from app.models import HealthResponse, RecognitionResponse, RegisterRequest, RegisterResponse, EmployeeResponse

# Setup logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Global instances
detector = None
recognizer = None
camera_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector, recognizer, camera_service
    logger.info("Starting up Face Recognition service...")
    
    # 1. Initialize DB
    db_manager = DatabaseManager()
    
    try:
        # 2. Initialize Detector & Recognizer
        detector = FaceDetector()
        recognizer = FaceRecognizer(db_manager)
        
        # 3. Initialize & Start Camera Service if configured
        camera_service = CameraService(detector, recognizer)
        # We start the webcam loop in a separate thread.
        # If no webcam is connected, it will log an error and exit the thread gracefully.
        camera_service.start()
        
    except Exception as e:
        logger.error(f"Startup initialization failed: {e}", exc_info=True)
    
    yield
    
    # Shutdown logic
    logger.info("Shutting down Face Recognition service...")
    if camera_service:
        camera_service.stop()

from app.attendance_routes import router as attendance_router

app = FastAPI(
    title="AI Physical Receptionist - Face Recognition Module",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(attendance_router)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Checks the health of the API and verifies if models are loaded."""
    model_loaded = detector is not None and recognizer is not None
    return HealthResponse(status="healthy", model_loaded=model_loaded)

@app.post("/recognize", response_model=RecognitionResponse)
async def recognize_image(file: UploadFile = File(...)):
    """
    Upload an image containing a face to recognize it.
    Returns recognition status, employeeId, employeeName, and confidence.
    """
    if detector is None or recognizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models are not loaded or initialized."
        )
        
    try:
        # Read uploaded image bytes
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid image format."
            )

        # Detect and recognize face(s) in the image
        faces = detector.detect_faces(img)
        
        if not faces:
            return RecognitionResponse(recognized=False)
        
        # In case of multiple faces, we will take the largest face/first detected face
        # for this recognize endpoint, or the one with the highest recognition confidence.
        best_result = {"recognized": False, "employeeId": None, "employeeName": None, "confidence": 0.0}
        
        for face in faces:
            recognized, emp_id, emp_name, confidence = recognizer.recognize_face(face.embedding)
            if recognized and confidence > best_result["confidence"]:
                best_result = {
                    "recognized": True,
                    "employeeId": emp_id,
                    "employeeName": emp_name,
                    "confidence": confidence
                }
        
        if best_result["recognized"]:
            return RecognitionResponse(
                recognized=True,
                employeeId=best_result["employeeId"],
                employeeName=best_result["employeeName"],
                confidence=best_result["confidence"]
            )
            
        return RecognitionResponse(recognized=False)
        
    except Exception as e:
        logger.error(f"Error during recognition request: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred: {str(e)}"
        )

@app.post("/register", response_model=RegisterResponse)
async def register_employee(payload: RegisterRequest, db: DatabaseManager = Depends(get_db)):
    """
    Register a new employee.
    """
    try:
        embedding_filename = f"{payload.employee_id}.npy"
        embedding_path = f"embeddings/{embedding_filename}"
        
        success = db.add_employee(
            employee_id=payload.employee_id,
            employee_name=payload.employee_name,
            embedding_path=embedding_path
        )
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database operation failed."
            )
        
        # If recognizer is loaded, refresh cache
        if recognizer:
            recognizer.reload_known_faces()
            
        return RegisterResponse(status="success", employeeId=payload.employee_id)
    except Exception as e:
        logger.error(f"Error during employee registration API: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/employees", response_model=List[EmployeeResponse])
async def list_employees(db: DatabaseManager = Depends(get_db)):
    """
    Returns a list of all registered employees.
    """
    try:
        employees = db.get_all_employees()
        return [
            EmployeeResponse(
                employeeId=emp["employee_id"],
                employeeName=emp["employee_name"],
                embeddingPath=emp.get("embedding_path"),
                registeredAt=emp.get("registered_at")
            )
            for emp in employees
        ]
    except Exception as e:
        logger.error(f"Error listing employees: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.delete("/employees/{employee_id}")
async def delete_employee_endpoint(employee_id: str, db: DatabaseManager = Depends(get_db)):
    """
    Deletes an employee from the database and removes their embedding file.
    """
    try:
        success = db.delete_employee(employee_id)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Employee {employee_id} not found."
            )
        if recognizer:
            recognizer.reload_known_faces()
        return {"status": "success", "message": f"Employee {employee_id} deleted."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting employee {employee_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
