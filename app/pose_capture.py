import cv2
import time
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from app.config import settings
from app.detector import FaceDetector

logger = logging.getLogger(__name__)

class PoseCaptureService:
    POSES = [
        "Look Straight",
        "Turn Left",
        "Turn Right",
        "Look Up",
        "Look Down",
        "Smile"
    ]
    
    def __init__(self, detector: FaceDetector):
        self.detector = detector
        self.reset()
        
    def reset(self) -> None:
        self.current_pose_index = 0
        self.captured_embeddings: List[np.ndarray] = []
        self.last_capture_time = 0.0
        self.is_complete = False
        self.status_message = "Press Y to start registration"
        self.last_feedback = ""
        self.feedback_color = (255, 255, 255)
        
    def is_active(self) -> bool:
        return self.current_pose_index < len(self.POSES) and not self.is_complete
        
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Processes a frame during registration.
        Returns:
            - display_frame: The frame with overlays drawn on it.
            - embedding: An embedding if a pose was successfully captured in this frame, else None.
        """
        if self.is_complete:
            return frame, None
            
        display_frame = frame.copy()
        h, w, _ = frame.shape
        
        # 1. Detect faces
        faces = self.detector.detect_faces(frame)
        
        current_time = time.time()
        cooldown_remaining = max(0.0, settings.POSE_DELAY_SECONDS - (current_time - self.last_capture_time))
        
        target_pose = self.POSES[self.current_pose_index]
        instruction_text = f"{target_pose}..."
        
        captured_embedding = None
        
        if not faces:
            self.last_feedback = "No face detected"
            self.feedback_color = (0, 0, 255)  # Red
        else:
            # Get largest face
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            
            # Draw bounding box
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 191, 0), 2)
            
            # Check validation criteria
            score = getattr(face, 'det_score', 0.0)
            
            # Blur detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_roi = gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            
            if face_roi.size == 0:
                blur_var = 0.0
            else:
                blur_var = cv2.Laplacian(face_roi, cv2.CV_64F).var()
                
            if score < settings.DETECTION_THRESHOLD:
                self.last_feedback = f"Low confidence ({score:.2f} < {settings.DETECTION_THRESHOLD:.2f})"
                self.feedback_color = (0, 0, 255)
            elif blur_var < settings.BLUR_THRESHOLD:
                self.last_feedback = f"Image blurry ({blur_var:.1f} < {settings.BLUR_THRESHOLD:.1f})"
                self.feedback_color = (0, 0, 255)
            elif cooldown_remaining > 0:
                self.last_feedback = f"Waiting {cooldown_remaining:.1f}s..."
                self.feedback_color = (0, 255, 255)  # Yellow
            else:
                # Capture!
                self.captured_embeddings.append(face.embedding)
                captured_embedding = face.embedding
                self.last_capture_time = current_time
                self.current_pose_index += 1
                self.last_feedback = "Captured"
                self.feedback_color = (0, 255, 0)  # Green
                
                if self.current_pose_index >= len(self.POSES):
                    self.is_complete = True
                    self.status_message = "Poses capture completed!"
                    
        # Render Overlay Info
        # Background bar for registration state at the top
        cv2.rectangle(display_frame, (0, 0), (w, 110), (0, 0, 0), -1)
        
        cv2.putText(
            display_frame,
            f"REGISTRATION - {self.current_pose_index}/{len(self.POSES)} Poses",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA
        )
        
        cv2.putText(
            display_frame,
            instruction_text,
            (15, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
        
        cv2.putText(
            display_frame,
            f"Feedback: {self.last_feedback}",
            (15, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            self.feedback_color,
            1,
            cv2.LINE_AA
        )
        
        # Draw progress bar
        progress_w = int((self.current_pose_index / len(self.POSES)) * w)
        cv2.rectangle(display_frame, (0, 105), (progress_w, 110), (0, 255, 0), -1)
        
        return display_frame, captured_embedding
