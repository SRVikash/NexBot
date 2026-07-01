import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from app.database import DatabaseManager
from app.utils import load_embedding, calculate_cosine_similarity
from app.config import settings

logger = logging.getLogger(__name__)

class FaceRecognizer:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.known_faces: List[Dict[str, Any]] = []
        self.reload_known_faces()

    def reload_known_faces(self) -> None:
        """Loads all employee records and their corresponding embeddings into memory."""
        try:
            employees = self.db_manager.get_all_employees()
            loaded_faces = []
            
            for emp in employees:
                embedding = load_embedding(emp["embedding_path"])
                if embedding is not None:
                    loaded_faces.append({
                        "employee_id": emp["employee_id"],
                        "employee_name": emp["employee_name"],
                        "embedding": embedding
                    })
                else:
                    logger.warning(f"Could not load embedding for employee {emp['employee_id']} at {emp['embedding_path']}")
            
            self.known_faces = loaded_faces
            logger.info(f"Loaded {len(self.known_faces)} employee embeddings into cache.")
        except Exception as e:
            logger.error(f"Failed to reload known faces cache: {e}")

    def recognize_face(self, target_embedding: np.ndarray) -> Tuple[bool, Optional[str], Optional[str], float]:
        """
        Compares the target embedding with all loaded embeddings using cosine similarity.
        Returns: (is_recognized, employee_id, employee_name, confidence)
        """
        if not self.known_faces:
            return False, None, None, 0.0

        best_match_id = None
        best_match_name = None
        highest_similarity = -1.0

        for face in self.known_faces:
            similarity = calculate_cosine_similarity(target_embedding, face["embedding"])
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_match_id = face["employee_id"]
                best_match_name = face["employee_name"]

        # Check if the highest similarity exceeds the configured threshold
        if highest_similarity >= settings.SIMILARITY_THRESHOLD:
            return True, best_match_id, best_match_name, float(highest_similarity)
        
        return False, None, None, float(highest_similarity)
