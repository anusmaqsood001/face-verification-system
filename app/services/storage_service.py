import os
import cv2
import shutil
from datetime import datetime
from typing import Tuple, Optional
from app.constants import STORAGE_BASE_PATH, REFERENCE_DIR, MATCHES_DIR, NON_MATCHES_DIR
from app.utils.logger import logger

class StorageService:
    """
    Manages physical storage of detected faces and result organization.
    """
    @staticmethod
    def initialize_storage():

        """Creates necessary directories if they don't exist."""

        for directory in [REFERENCE_DIR, MATCHES_DIR, NON_MATCHES_DIR]:
            os.makedirs(directory, exist_ok=True)
            logger.info(f"Storage directory ready: {directory}")

    @staticmethod
    def _generate_filename(original_filename: str) -> str:

        """Generates unique filename with timestamp."""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        name_without_ext = os.path.splitext(original_filename)[0]
        # Remove any path separators and clean filename
        clean_name = "".join(c for c in name_without_ext if c.isalnum() or c in "._-")
        return f"{clean_name}_{timestamp}.jpg"

    @staticmethod
    def save_face(image, original_filename: str, category: str) -> Tuple[bool, Optional[str]]:
        """
        Saves a detected face into matching or non-matching folders.
        """
        # Validation
        if image is None or (hasattr(image, 'size') and image.size == 0):
            logger.error("Invalid image provided for saving")
            return False, None
        
        # Select correct directory based on category
        if category == "reference":
            save_dir = REFERENCE_DIR
        elif category == "matches":
            save_dir = MATCHES_DIR
        elif category == "non_matches":
            save_dir = NON_MATCHES_DIR
        else:
            logger.error(f"Invalid category: {category}")
            return False, None
        
        # Generate unique filename
        filename = StorageService._generate_filename(original_filename)
        save_path = os.path.join(save_dir, filename)
        
        try:
            success = cv2.imwrite(save_path, image)
            if success and os.path.exists(save_path):
                logger.info(f"Face saved: {save_path}")
                return True, save_path
            else:
                logger.error(f"Failed to save face: {save_path}")
                return False, None
        except Exception as e:
            logger.error(f"Exception while saving face: {e}")
            return False, None

    @staticmethod
    def clear_storage():

        """Clears all stored faces (useful for testing)."""
        
        try:
            if os.path.exists(STORAGE_BASE_PATH):
                shutil.rmtree(STORAGE_BASE_PATH)
                logger.info(f"Cleared storage: {STORAGE_BASE_PATH}")
        except Exception as e:
            logger.error(f"Failed to clear storage: {e}")