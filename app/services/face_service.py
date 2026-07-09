import numpy as np
import os
from typing import Tuple, Optional
from deepface import DeepFace
from app.constants import FACE_DETECTOR_MODEL, FACE_RECOGNITION_MODEL, DISTANCE_METRIC, VERIFICATION_THRESHOLD
from app.utils.logger import logger

class FaceService:
    
    @staticmethod
    def verify_faces(img1_path: str, img2_path: str) -> Tuple[bool, float]:
        """
        Verifies identity consistency across videos using file paths.
        
        """
        try:
            result = DeepFace.verify(
                img1_path=img1_path,
                img2_path=img2_path,
                model_name=FACE_RECOGNITION_MODEL,
                detector_backend=FACE_DETECTOR_MODEL,
                distance_metric=DISTANCE_METRIC,
                enforce_detection=True,
                align=True
            )
            
            # Distance to similarity conversion based on metric
            # Convert raw distance to a 0-1 similarity scale
            if DISTANCE_METRIC == "cosine":
                similarity = 1 - result["distance"]
            elif DISTANCE_METRIC == "euclidean":
                # Euclidean distance normalized (typical max ~1.5 for same person)
                similarity = max(0, 1 - (result["distance"] / 2))
            else:
                similarity = 1 - result["distance"]
            
            is_match = similarity >= VERIFICATION_THRESHOLD
            
            logger.info(f"Face verification: distance={result['distance']:.4f}, similarity={similarity:.4f}, match={is_match}")
            return is_match, similarity
            
        except Exception as e:
            logger.error(f"Face verification failed: {str(e)}")
            return False, 0.0

    @staticmethod
    def verify_faces_by_embedding(
        embedding1: np.ndarray, 
        embedding2: np.ndarray
    ) -> Tuple[bool, float]:
        """
        Verifies identity consistency using pre-computed embeddings.
        More efficient than loading images again.
        """
        try:
            from scipy.spatial.distance import cosine
            
            if DISTANCE_METRIC == "cosine":
                distance = cosine(embedding1, embedding2)
                similarity = 1 - distance
            else:
                # Default to cosine
                distance = cosine(embedding1, embedding2)
                similarity = 1 - distance
            
            is_match = similarity >= VERIFICATION_THRESHOLD
            
            logger.info(f"Embedding verification: distance={distance:.4f}, similarity={similarity:.4f}, match={is_match}")
            return is_match, similarity
            
        except Exception as e:
            logger.error(f"Embedding verification failed: {str(e)}")
            return False, 0.0

    @staticmethod
    def extract_embedding_from_face(face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extracts 512-dim embedding using a temporary file for DeepFace compatibility.
        """
        try:
            # Save temp file temporarily for DeepFace
            import tempfile
            import cv2
            
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                temp_path = tmp.name
                cv2.imwrite(temp_path, face_image)
            
            try:
                embedding_result = DeepFace.represent(
                    img_path=temp_path,
                    model_name=FACE_RECOGNITION_MODEL,
                    detector_backend=FACE_DETECTOR_MODEL,
                    enforce_detection=True,
                    align=True
                )
                
                if embedding_result and len(embedding_result) > 0:
                    return np.array(embedding_result[0]["embedding"])
                else:
                    logger.warning("No face detected in provided image")
                    return None
                    
            finally:
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
                
        except Exception as e:
            logger.error(f"Embedding extraction from face failed: {str(e)}")
            return None