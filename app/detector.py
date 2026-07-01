import logging
import cv2
import numpy as np
from typing import List, Any
from insightface.app import FaceAnalysis
from app.config import settings

logger = logging.getLogger(__name__)

class FaceDetector:
    def __init__(self):
        try:
            # Prepare InsightFace FaceAnalysis
            # We only need detection and recognition. We can omit gender and age modules for efficiency.
            self.app = FaceAnalysis(
                name=settings.MODEL_NAME,
                root=str(settings.BASE_DIR / ".insightface"),
                allowed_modules=["detection", "recognition"]
            )
            # Use CPU (ctx_id=-1) by default. If GPU is available/preferred, it can be changed to 0.
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            logger.info(f"InsightFace FaceAnalysis model '{settings.MODEL_NAME}' initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize FaceAnalysis model: {e}")
            raise

    def detect_faces(self, frame: np.ndarray) -> List[Any]:
        """
        Detects faces in the given frame.
        Returns a list of Face objects containing bounding box, keypoints, gender, age, and embeddings.
        """
        if frame is None:
            return []
        try:
            # InsightFace expects BGR image (OpenCV default)
            faces = self.app.get(frame)
            return faces
        except Exception as e:
            logger.error(f"Error during face detection: {e}")
            return []
