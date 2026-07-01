import numpy as np
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

def load_embedding(file_path: str) -> Optional[np.ndarray]:
    """Loads a face embedding from a numpy file."""
    try:
        path = Path(file_path)
        if not path.is_absolute():
            from app.config import settings
            path = settings.BASE_DIR / path
        if not path.exists():
            logger.error(f"Embedding file not found: {path}")
            return None
        return np.load(path)
    except Exception as e:
        logger.error(f"Failed to load embedding from {file_path}: {e}")
        return None

def save_embedding(embedding: np.ndarray, file_path: str) -> bool:
    """Saves a face embedding to a numpy file."""
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embedding)
        return True
    except Exception as e:
        logger.error(f"Failed to save embedding to {file_path}: {e}")
        return False

def calculate_cosine_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """Calculates cosine similarity between two embeddings."""
    try:
        dot_product = np.dot(embedding_a, embedding_b)
        norm_a = np.linalg.norm(embedding_a)
        norm_b = np.linalg.norm(embedding_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot_product / (norm_a * norm_b))
    except Exception as e:
        logger.error(f"Error calculating cosine similarity: {e}")
        return 0.0
