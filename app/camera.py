import cv2
import logging
import time
import threading
from typing import List, Dict, Any, Tuple
import numpy as np
from app.config import settings
from app.detector import FaceDetector
from app.recognizer import FaceRecognizer

logger = logging.getLogger(__name__)

class CameraService:
    def __init__(self, detector: FaceDetector, recognizer: FaceRecognizer):
        self.detector = detector
        self.recognizer = recognizer
        self.running = False
        self.cap = None
        self.thread = None
        self._lock = threading.Lock()
        
        # State to store the last recognized faces metadata to persist them between recognition intervals
        self.active_tracked_faces: List[Dict[str, Any]] = []
        
        # Registration components
        from app.pose_capture import PoseCaptureService
        from app.registration import RegistrationManager
        self.pose_service = PoseCaptureService(detector)
        self.registration_manager = RegistrationManager(recognizer.db_manager)
        self.registration_mode = False
        self.unknown_detected = False

        # Attendance components
        from app.attendance_repository import AttendanceRepository
        from app.attendance_service import AttendanceService
        self.attendance_repo = AttendanceRepository(recognizer.db_manager)
        self.attendance_service = AttendanceService(self.attendance_repo)
        self.checked_in_cache: Dict[str, str] = {}
        self.newly_checked_in: Dict[str, str] = {}
        self.last_visitor_log_time = 0.0
        
        # Populate today's check-ins from database on startup
        try:
            from datetime import datetime
            date_str = datetime.now().strftime("%Y-%m-%d")
            records = self.attendance_repo.get_by_date(date_str)
            for r in records:
                self.checked_in_cache[r["employee_id"]] = r["check_in"]
            logger.info(f"Loaded {len(self.checked_in_cache)} check-in records into camera cache.")
        except Exception as e:
            logger.error(f"Failed to populate check-in cache: {e}")

    def start(self) -> None:
        """Starts the camera capture thread."""
        if self.running:
            logger.warning("Camera service is already running.")
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        logger.info("Camera service thread started.")

    def stop(self) -> None:
        """Stops the camera capture thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=3.0)
            self.thread = None
        logger.info("Camera service thread stopped.")

    def _run_loop(self) -> None:
        """Main loop that grabs frames, runs detection & recognition, and displays overlays."""
        self.cap = cv2.VideoCapture(settings.CAMERA_INDEX)
        
        if not self.cap.isOpened():
            logger.error(f"Failed to open video source/camera at index {settings.CAMERA_INDEX}.")
            self.running = False
            return

        frame_count = 0
        logger.info("Webcam feed opened successfully.")

        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Failed to grab frame.")
                    time.sleep(0.01)
                    continue

                frame_count += 1
                
                # Copy frame for processing
                display_frame = frame.copy()
                h, w, _ = frame.shape
                
                if self.registration_mode:
                    # In registration mode, let PoseCaptureService take control of processing
                    display_frame, captured_emb = self.pose_service.process_frame(frame)
                    
                    if self.pose_service.is_complete:
                        # Show final state on window for user feedback before terminal transition
                        cv2.rectangle(display_frame, (0, 0), (w, 110), (0, 0, 0), -1)
                        cv2.putText(
                            display_frame,
                            "POSES COMPLETE! Enter details in terminal...",
                            (15, 55),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA
                        )
                        cv2.imshow("AI Physical Receptionist - Face Recognition", display_frame)
                        cv2.waitKey(500)  # Wait briefly to let the user see the text
                        
                        # Trigger blocking console registration prompt
                        self.registration_manager.prompt_and_register(self.pose_service.captured_embeddings)
                        
                        # Reload DB cache in recognizer
                        self.recognizer.reload_known_faces()
                        
                        # Reset states
                        self.registration_mode = False
                        self.unknown_detected = False
                        self.pose_service.reset()
                        # Clear old tracked faces list
                        with self._lock:
                            self.active_tracked_faces = []
                else:
                    # Normal Mode: Face detection and recognition
                    if frame_count % settings.RECOGNITION_INTERVAL_FRAMES == 0 or frame_count == 1:
                        faces = self.detector.detect_faces(frame)
                        
                        tracked_faces = []
                        has_unknown = False
                        for face in faces:
                            bbox = face.bbox.astype(int)
                            embedding = face.embedding
                            
                            # Match embedding
                            recognized, emp_id, emp_name, confidence = self.recognizer.recognize_face(embedding)
                            if not recognized:
                                has_unknown = True
                            
                            tracked_faces.append({
                                "bbox": bbox,
                                "recognized": recognized,
                                "employee_id": emp_id,
                                "employee_name": emp_name,
                                "confidence": confidence
                            })
                        
                        self.unknown_detected = has_unknown
                        with self._lock:
                            self.active_tracked_faces = tracked_faces
                    
                    # Render bounding boxes using active tracked faces
                    with self._lock:
                        for face in self.active_tracked_faces:
                            bbox = face["bbox"]
                            recognized = face["recognized"]
                            
                            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                            
                            if recognized:
                                color = (0, 255, 0)  # Green
                                text = f"{face['employee_name']} ({face['confidence']:.2f})"
                            else:
                                color = (0, 0, 255)  # Red
                                text = "Unknown"
                            
                            # Draw bounding box
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                            cv2.rectangle(display_frame, (x1, y1 - 25), (x2, y1), color, -1)
                            cv2.putText(
                                display_frame, 
                                text, 
                                (x1 + 5, y1 - 7), 
                                cv2.FONT_HERSHEY_SIMPLEX, 
                                0.5, 
                                (255, 255, 255), 
                                1, 
                                cv2.LINE_AA
                            )
                    
                    # Draw attendance / visitor banners at the bottom of the screen
                    banner_drawn = False
                    if self.active_tracked_faces:
                        largest_face = max(
                            self.active_tracked_faces,
                            key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1])
                        )
                        
                        recognized = largest_face["recognized"]
                        emp_id = largest_face["employee_id"]
                        emp_name = largest_face["employee_name"]
                        confidence = largest_face["confidence"]
                        
                        if recognized:
                            # Auto check-in trigger
                            if emp_id not in self.checked_in_cache:
                                success, res = self.attendance_service.check_in(
                                    employee_id=emp_id,
                                    confidence=confidence,
                                    device="Webcam"
                                )
                                if success:
                                    from datetime import datetime
                                    check_in_time = res.get("checkIn", datetime.now().strftime("%I:%M %p"))
                                    self.checked_in_cache[emp_id] = check_in_time
                                    self.newly_checked_in[emp_id] = check_in_time
                                elif res.get("status") == "already_checked_in":
                                    from datetime import datetime
                                    self.checked_in_cache[emp_id] = res.get("checkIn", datetime.now().strftime("%I:%M %p"))
                            
                            # Render bottom banner
                            if emp_id in self.newly_checked_in:
                                # Green Banner: ✓ Attendance Marked
                                check_in_time = self.newly_checked_in[emp_id]
                                cv2.rectangle(display_frame, (0, h - 50), (w, h), (0, 200, 0), -1)  # Green
                                cv2.putText(
                                    display_frame,
                                    f"Attendance Marked - {emp_name} at {check_in_time}",
                                    (15, h - 18),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (255, 255, 255),
                                    2,
                                    cv2.LINE_AA
                                )
                            elif emp_id in self.checked_in_cache:
                                # Blue Banner: Welcome Back Vikash
                                check_in_time = self.checked_in_cache[emp_id]
                                cv2.rectangle(display_frame, (0, h - 50), (w, h), (200, 0, 0), -1)  # Blue
                                cv2.putText(
                                    display_frame,
                                    f"Welcome Back {emp_name} (Checked in at {check_in_time})",
                                    (15, h - 18),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (255, 255, 255),
                                    2,
                                    cv2.LINE_AA
                                )
                            banner_drawn = True
                        else:
                            # Unknown Person: Red Banner
                            cv2.rectangle(display_frame, (0, h - 50), (w, h), (0, 0, 200), -1)  # Red
                            cv2.putText(
                                display_frame,
                                "Unknown Person. Press Y to Register",
                                (15, h - 18),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2,
                                cv2.LINE_AA
                            )
                            banner_drawn = True
                            
                            # Log unique visitor count
                            current_time = time.time()
                            if current_time - self.last_visitor_log_time > 10.0:
                                from app import attendance_routes
                                attendance_routes.visitor_counter += 1
                                self.last_visitor_log_time = current_time

                    if self.unknown_detected and not banner_drawn:
                        cv2.rectangle(display_frame, (0, h - 50), (w, h), (0, 0, 200), -1)
                        cv2.putText(
                            display_frame,
                            "I don't recognize you. Press Y on keyboard to register",
                            (15, h - 18),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA
                        )

                # Show frame in OpenCV window
                cv2.imshow("AI Physical Receptionist - Face Recognition", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Exit key 'q' pressed.")
                    break
                elif (key == ord('y') or key == ord('Y')) and self.unknown_detected and not self.registration_mode:
                    logger.info("Y pressed. Starting Guided Registration...")
                    self.registration_mode = True
                    self.pose_service.reset()

        except Exception as e:
            logger.error(f"Error in camera loop: {e}", exc_info=True)
        finally:
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            self.running = False
            logger.info("Camera resources released.")

    def recognize_single_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Processes a single frame and returns recognition results. (Used for API endpoints)."""
        faces = self.detector.detect_faces(frame)
        results = []
        for face in faces:
            embedding = face.embedding
            recognized, emp_id, emp_name, confidence = self.recognizer.recognize_face(embedding)
            results.append({
                "recognized": recognized,
                "employeeId": emp_id,
                "employeeName": emp_name,
                "confidence": confidence
            })
        return results
