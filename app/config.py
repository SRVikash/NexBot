import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Camera configuration
    CAMERA_INDEX: int = 0
    
    # Recognition threshold for cosine similarity
    SIMILARITY_THRESHOLD: float = 0.40  # Default face similarity threshold
    
    # Registration specific settings
    BLUR_THRESHOLD: float = 100.0
    DETECTION_THRESHOLD: float = 0.60
    POSE_DELAY_SECONDS: float = 2.0
    
    # Attendance settings
    LATE_THRESHOLD: str = "09:00"
    HALF_DAY_THRESHOLD: str = "12:00"
    
    # InsightFace Model Configuration
    # 'buffalo_l' is the standard model. You can also use 'buffalo_m' or 'buffalo_s'
    MODEL_NAME: str = "buffalo_l"
    
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    EMBEDDING_PATH: Path = BASE_DIR / "embeddings"
    DATABASE_PATH: Path = BASE_DIR / "face_recognition.db"
    
    # Recognition frequency
    RECOGNITION_INTERVAL_FRAMES: int = 15  # Perform recognition every 15 frames (approx 0.5s at 30fps)
    
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

# Ensure directories exist
settings.EMBEDDING_PATH.mkdir(parents=True, exist_ok=True)
