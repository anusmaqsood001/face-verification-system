import cv2
import numpy as np
import face_recognition
from typing import Tuple, Optional, Dict, List
from app.utils.logger import logger
from app.constants import VERIFICATION_THRESHOLD

class VideoService:
    
    @staticmethod
    def extract_best_frame(video_path: str, output_path: Optional[str] = None) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:

        """Extract reference face from first video and get its encoding"""

        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"Failed to open video: {video_path}")
                return False, None, None

            frame_count = 0
            best_face = None
            best_face_encoding = None
            best_face_area = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Performance: Process only every 15th frame
                if frame_count % 15 == 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    face_locations = face_recognition.face_locations(rgb_frame)
                    
                    if len(face_locations) > 0:
                        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                        
                        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
                            area = (bottom - top) * (right - left)
                            # Keep the face with the largest area (closest/clearest)
                            if area > best_face_area:
                                best_face_area = area
                                best_face = frame[top:bottom, left:right]
                                best_face_encoding = encoding

                            # Early exit if a high-quality face is found
                            if best_face_area > 4000:
                                break
                        
                        if best_face_area > 4000:
                            break
                
                frame_count += 1
            
            cap.release()
            
            if best_face is not None and best_face_encoding is not None:
                if output_path:
                    cv2.imwrite(output_path, best_face)
                    logger.info(f"Reference face saved to: {output_path}")
                
                return True, best_face_encoding, best_face
            else:
                logger.warning(f"No face detected in reference video")
                return False, None, None
                
        except Exception as e:
            logger.error(f"Video processing error: {str(e)}")
            return False, None, None

    @staticmethod
    def is_face_already_seen(encoding: np.ndarray, existing_encodings: List[np.ndarray], threshold: float = 0.55) -> bool:

        """Check if this face already exists in our unique faces list"""
        
        if not existing_encodings:
            return False
        
        for existing_encoding in existing_encodings:
            distance = face_recognition.face_distance([existing_encoding], encoding)[0]
            similarity = 1 - distance
            # If similarity > 0.55, it's the same person
            if similarity > 0.55:
                return True
        return False

    @staticmethod
    def process_video_for_verification(video_path: str, reference_encoding: np.ndarray) -> Dict:
        """
        Process video and detect UNIQUE faces (one per person)
        Each unique face saved only once with best quality
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return {
                    'is_match': False,
                    'has_match': False,
                    'has_non_match': False,
                    'confidence': 0.0,
                    'faces_detected': 0,
                    'matching_faces': 0,
                    'non_matching_faces': 0,
                    'matching_faces_images': [],
                    'non_matching_faces_images': [],
                    'best_match_confidence': 0.0,
                    'best_match_image': None
                }
            
            # Store UNIQUE faces with their best quality
            unique_faces = []  # List of dicts with encoding, image, similarity, area
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % 15 == 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    face_locations = face_recognition.face_locations(rgb_frame)
                    
                    if len(face_locations) > 0:
                        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                        
                        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
                            face_img = frame[top:bottom, left:right]
                            area = (bottom - top) * (right - left)
                            
                            # Compare with reference to determine if match
                            face_distances = face_recognition.face_distance([reference_encoding], encoding)
                            similarity_to_ref = 1 - face_distances[0]
                            
                            # Determine if this face matches reference
                            is_match = similarity_to_ref >= VERIFICATION_THRESHOLD
                            
                            logger.info(f"Face similarity to reference: {similarity_to_ref:.3f} (threshold={VERIFICATION_THRESHOLD}) -> {'MATCH' if is_match else 'NO MATCH'}")
                            
                            # Check if this face is already in our unique list
                            found = False
                            for i, existing in enumerate(unique_faces):
                                distance = face_recognition.face_distance([existing['encoding']], encoding)[0]
                                similarity = 1 - distance
                                # If similarity > 0.55, it's the same person
                                if similarity > 0.55:
                                    found = True
                                    # Update if better quality (larger area)
                                    if area > existing['area']:
                                        unique_faces[i]['image'] = face_img
                                        unique_faces[i]['area'] = area
                                        unique_faces[i]['similarity_to_ref'] = similarity_to_ref
                                        unique_faces[i]['is_match'] = is_match
                                        logger.info(f"Updated existing face with better quality: area={area}")
                                    break
                            
                            if not found:
                                # New unique face
                                unique_faces.append({
                                    'encoding': encoding,
                                    'image': face_img,
                                    'area': area,
                                    'similarity_to_ref': similarity_to_ref,
                                    'is_match': is_match
                                })
                                logger.info(f"NEW UNIQUE face: similarity={similarity_to_ref:.3f}, match={is_match}, area={area}")
                
                frame_count += 1
                if frame_count > 300:
                    break
            
            cap.release()
            
            # Now collect unique faces (one per person)
            matching_faces = 0
            non_matching_faces = 0
            matching_faces_images = []
            non_matching_faces_images = []
            best_similarity = 0.0
            best_match_image = None
            
            for face_info in unique_faces:
                if face_info['is_match']:
                    matching_faces += 1
                    matching_faces_images.append(face_info['image'])
                    if face_info['similarity_to_ref'] > best_similarity:
                        best_similarity = face_info['similarity_to_ref']
                        best_match_image = face_info['image']
                    logger.info(f"✅ MATCH person: similarity={face_info['similarity_to_ref']:.3f}")
                else:
                    non_matching_faces += 1
                    non_matching_faces_images.append(face_info['image'])
                    logger.info(f"❌ NON-MATCH person: similarity={face_info['similarity_to_ref']:.3f}")
            
            total_faces = matching_faces + non_matching_faces
            has_match = matching_faces > 0
            is_match = has_match
            
            logger.info(f"=== FINAL SUMMARY ===")
            logger.info(f"Total unique persons: {total_faces}")
            logger.info(f"Matching persons: {matching_faces}")
            logger.info(f"Non-matching persons: {non_matching_faces}")
            logger.info(f"Reference person found: {is_match}")
            
            return {
                'is_match': is_match,
                'has_match': has_match,
                'has_non_match': non_matching_faces > 0,
                'confidence': best_similarity,
                'faces_detected': total_faces,
                'matching_faces': matching_faces,
                'non_matching_faces': non_matching_faces,
                'matching_faces_images': matching_faces_images,
                'non_matching_faces_images': non_matching_faces_images,
                'best_match_confidence': best_similarity,
                'best_match_image': best_match_image
            }
            
        except Exception as e:
            logger.error(f"Video verification error: {str(e)}")
            return {
                'is_match': False,
                'has_match': False,
                'has_non_match': False,
                'confidence': 0.0,
                'faces_detected': 0,
                'matching_faces': 0,
                'non_matching_faces': 0,
                'matching_faces_images': [],
                'non_matching_faces_images': [],
                'best_match_confidence': 0.0,
                'best_match_image': None
            }