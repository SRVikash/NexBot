import os
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional
from app.config import settings
from app.database import DatabaseManager
from app.utils import save_embedding

logger = logging.getLogger(__name__)

class RegistrationManager:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def average_embeddings(self, embeddings: List[np.ndarray]) -> Optional[np.ndarray]:
        """Averages a list of embeddings to produce a single representative embedding."""
        if not embeddings:
            return None
        embeddings_arr = np.array(embeddings)
        mean_embedding = np.mean(embeddings_arr, axis=0)
        norm = np.linalg.norm(mean_embedding)
        if norm > 0:
            mean_embedding = mean_embedding / norm
        return mean_embedding

    def prompt_and_register(self, embeddings: List[np.ndarray]) -> bool:
        """
        Prompts for employee details on the console/terminal and stores registration data.
        Runs after pose capture completes.
        """
        print("\n" + "="*50)
        print("         STARTING EMPLOYEE REGISTRATION")
        print("="*50)
        
        # 1. Ask for Employee ID
        while True:
            emp_id = input("Enter Employee ID (e.g. EMP001): ").strip()
            if not emp_id:
                print("Employee ID cannot be empty.")
                continue
            
            # Check duplicate
            existing = self.db_manager.get_employee(emp_id)
            if existing:
                overwrite = input(f"Employee ID {emp_id} already exists ({existing['employee_name']}). Overwrite? (y/n): ").strip().lower()
                if overwrite == 'y':
                    break
                else:
                    print("Registration cancelled or please enter a different ID.")
                    continue
            else:
                break

        # 2. Ask for Employee Name
        while True:
            emp_name = input("Enter Employee Name (e.g. Vikash): ").strip()
            if not emp_name:
                print("Employee Name cannot be empty.")
                continue
            break

        # 3. Generate Average Embedding
        representative_embedding = self.average_embeddings(embeddings)
        if representative_embedding is None:
            print("Error: Could not generate representative embedding from captures.")
            return False

        # 4. Save embedding to disk
        embedding_filename = f"{emp_id}.npy"
        dest_path = settings.EMBEDDING_PATH / embedding_filename
        
        # Save file
        if save_embedding(representative_embedding, str(dest_path)):
            # Store embeddings as: embeddings/EMP001.npy
            rel_path = f"embeddings/{embedding_filename}"
            if self.db_manager.add_employee(emp_id, emp_name, rel_path):
                print(f"Successfully registered {emp_name} ({emp_id})!")
                return True
            else:
                print("Failed to save employee to the database.")
        else:
            print("Failed to save embedding file to disk.")
            
        return False
