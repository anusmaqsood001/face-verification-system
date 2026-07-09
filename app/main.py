import os
import tempfile
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

from app.constants import ALLOWED_EXTENSIONS, MAX_VIDEO_SIZE_BYTES
from app.services.face_service import FaceService
from app.services.video_service import VideoService
from app.services.storage_service import StorageService
from app.schemas import FinalResponse, VerificationResult
from app.utils.logger import logger

app = FastAPI(title="Face Verification Server", version="1.0.0")

@app.on_event("startup")
async def startup_event():

    """Initialize storage directories on startup."""

    StorageService.initialize_storage()
    logger.info("Face Verification Server started")

def validate_video_file(file: UploadFile) -> tuple[bool, str]:

    """Validate uploaded video file."""

    if not file.filename:
        return False, "Empty filename"
    
    extension = file.filename.split(".")[-1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file type. Allowed: {ALLOWED_EXTENSIONS}"
    
    return True, ""

@app.post("/verify-faces/", response_model=FinalResponse)
async def verify_faces(files: List[UploadFile] = File(..., description="Upload at least 2 video files")):
    """
    Verify if the same person appears across multiple videos.
    
    - First video: Reference face is extracted
    - Subsequent videos: Compared against reference face
    - Multiple faces detected and classified as MATCH or NON-MATCH
    """
    
    # Validation: Minimum files requirement
    if len(files) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 2 videos are required (1 reference + 1 or more to verify)"
        )
    
    # Validation: Check all files have valid extensions
    for file in files:
        is_valid, error_msg = validate_video_file(file)
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file {file.filename}: {error_msg}"
            )
    
    results = []
    reference_embedding = None
    reference_face_image = None
    
    try:
        # ========== STEP 1: Process Reference Video ==========
        logger.info(f"Processing reference video: {files[0].filename}")
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_ref:
            content = await files[0].read()
            
            # Check file size constraints
            if len(content) > MAX_VIDEO_SIZE_BYTES:
                os.unlink(temp_ref.name)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"File too large. Max size: {MAX_VIDEO_SIZE_BYTES / (1024*1024)} MB"
                )
            
            temp_ref.write(content)
            temp_ref_path = temp_ref.name
        
        # Extract reference face and embedding
        success, embedding, face_image = VideoService.extract_best_frame(temp_ref_path, None)
        
        if not success or embedding is None:
            os.unlink(temp_ref_path)
            return FinalResponse(
                overall_status="reference_face_not_found",
                reference_face_captured=False,
                results=[],
                summary="No face detected in the reference video. Please ensure a clear face is visible."
            )
        
        reference_embedding = embedding
        reference_face_image = face_image
        
        # Save reference face
        success, ref_save_path = StorageService.save_face(
            face_image, 
            files[0].filename, 
            "reference"
        )
        if success:
            logger.info(f"Reference face saved at: {ref_save_path}")
        
        os.unlink(temp_ref_path)
        
        # ========== STEP 2: Process Remaining Videos ==========
        for i in range(1, len(files)):
            current_file = files[i]
            logger.info(f"Processing verification video {i}/{len(files)-1}: {current_file.filename}")
            
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_vid:
                content = await current_file.read()
                temp_vid.write(content)
                temp_vid_path = temp_vid.name
            
            try:
                # Process video for verification
                verification_result = VideoService.process_video_for_verification(
                    temp_vid_path, 
                    reference_embedding
                )
                
                is_match = verification_result['is_match']
                confidence = verification_result['confidence']
                faces_detected = verification_result['faces_detected']
                matching_faces = verification_result['matching_faces']
                non_matching_faces = verification_result['non_matching_faces']
                
                # Save MATCHING faces (same person)
                for face_img in verification_result.get('matching_faces_images', []):
                    StorageService.save_face(
                        face_img,
                        f"{current_file.filename}_match",
                        "matches"
                    )
                
                # Save NON-MATCHING faces (different/unique people)
                for face_img in verification_result.get('non_matching_faces_images', []):
                    StorageService.save_face(
                        face_img,
                        f"{current_file.filename}_unique",
                        "non_matches"
                    )
                
                results.append(VerificationResult(
                    video_name=current_file.filename,
                    is_match=is_match,
                    confidence_score=confidence,
                    detected_faces_count=faces_detected,
                    matching_faces_count=matching_faces,
                    non_matching_faces_count=non_matching_faces
                ))
                
                logger.info(f"Result for {current_file.filename}: "
                           f"match={is_match}, confidence={confidence:.4f}, "
                           f"matching_faces={matching_faces}, non_matching={non_matching_faces}")
                
            finally:
                if os.path.exists(temp_vid_path):
                    os.unlink(temp_vid_path)
        
        # ========== STEP 3: Prepare Final Response ==========
        matches_count = sum(1 for r in results if r.is_match)
        total_videos = len(results)
        total_matching_faces = sum(r.matching_faces_count for r in results)
        total_non_matching_faces = sum(r.non_matching_faces_count for r in results)
        
        overall_status = "match_found" if matches_count > 0 else "no_match"
        summary = (f"Processed {total_videos} video(s). "
                  f"Found {total_matching_faces} matching face(s) (same person) "
                  f"and {total_non_matching_faces} unique face(s) (different people).")
        
        return FinalResponse(
            overall_status=overall_status,
            reference_face_captured=True,
            results=results,
            summary=summary
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"System Error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal Server Error: {str(e)}"
        )

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "Face Verification Server"}

@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "service": "Face Verification Server",
        "version": "1.0.0",
        "endpoints": {
            "POST /verify-faces/": "Upload videos for face verification",
            "GET /health": "Health check"
        }
    }