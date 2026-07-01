import sys
import os
import cv2
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from app.database import DatabaseManager
from app.detector import FaceDetector
from app.utils import save_embedding
from app.config import settings

def register_mock(image_path: str, employee_id: str, employee_name: str):
    print(f"Loading image: {image_path}...")
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not load image.")
        return

    print("Initializing face detector...")
    detector = FaceDetector()
    faces = detector.detect_faces(img)

    if not faces:
        print("Error: No face detected in the image.")
        return

    print(f"Detected {len(faces)} face(s). Generating embedding for the largest face...")
    # Use the largest detected face
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    embedding = face.embedding

    # Define paths
    embedding_filename = f"{employee_id}.npy"
    dest_path = settings.EMBEDDING_PATH / embedding_filename

    # Save embedding file
    if save_embedding(embedding, str(dest_path)):
        print(f"Saved embedding to {dest_path}")
        
        # Save to database
        db_manager = DatabaseManager()
        # Store relative or absolute path (relative is cleaner)
        rel_path = f"embeddings/{embedding_filename}"
        abs_path = str(settings.EMBEDDING_PATH / embedding_filename)
        
        if db_manager.add_employee(employee_id, employee_name, abs_path):
            print(f"Successfully registered {employee_name} ({employee_id}) in SQLite!")
        else:
            print("Error: Failed to save to database.")
    else:
        print("Error: Failed to save embedding file.")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python register_mock_employee.py <image_path> <employee_id> <employee_name>")
        sys.exit(1)
        
    img_path = sys.argv[1]
    emp_id = sys.argv[2]
    emp_name = sys.argv[3]
    register_mock(img_path, emp_id, emp_name)
