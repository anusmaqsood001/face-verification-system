from pydantic import BaseModel, Field
from typing import List, Literal

class VerificationResult(BaseModel):
    """Schema for individual video processing results."""

    video_name: str   
    is_match: bool 
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    detected_faces_count: int = Field(..., ge=0)
    matching_faces_count: int = Field(default=0, ge=0, description="Faces matching reference person")
    non_matching_faces_count: int = Field(default=0, ge=0, description="Unique/different people in video")

class FinalResponse(BaseModel):
    """Schema for the final response containing all verification results."""

    overall_status: Literal["match_found", "no_match", "reference_face_not_found", "failed"]
    reference_face_captured: bool
    results: List[VerificationResult]
    summary: str