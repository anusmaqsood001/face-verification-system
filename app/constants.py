# Constants for the Face Verification System
# Following Tesseract Coding Standards

import os

# Model Configuration for Best Accuracy
FACE_DETECTOR_MODEL = "opencv"  # Using OpenCV for face detection
FACE_RECOGNITION_MODEL = "Facenet512"  # Most dimensions, best accuracy
DISTANCE_METRIC = "cosine"
VERIFICATION_THRESHOLD = 0.5  # Face recognition threshold (0.5 = 50% similarity)

# Frame processing
FRAME_SKIP_RATE = 15  # Check every 15th frame for performance
DEFAULT_FRAME_SKIP = 15

# Face detection settings
MIN_FACE_SIZE = 50  # Minimum face size in pixels for detection

# Storage paths
STORAGE_BASE_PATH = "static/detected_faces"
REFERENCE_DIR = os.path.join(STORAGE_BASE_PATH, "reference")
MATCHES_DIR = os.path.join(STORAGE_BASE_PATH, "matches")
NON_MATCHES_DIR = os.path.join(STORAGE_BASE_PATH, "non_matches")

# File validation
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_VIDEO_SIZE_MB = 500
MAX_VIDEO_SIZE_BYTES = MAX_VIDEO_SIZE_MB * 1024 * 1024

# Image settings
SAVED_IMAGE_FORMAT = "jpg"