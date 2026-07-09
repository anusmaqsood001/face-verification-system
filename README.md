**Face Verification & Identity Management System**

Overview

A professional FastAPI-based backend designed for automated face verification across multiple video files. The system extracts a Reference Face from a primary video and identifies the same individual in other videos, while also indexing all other unique people detected.

**Project Structure**

main.py: API Gateway that handles video uploads and manages the verification flow.

video_service.py: Handles frame-skipping (performance), face detection, and unique person tracking.

face_service.py: The AI engine using Facenet512 for high-accuracy face embeddings.

storage_service.py: Manages the physical storage for matches, non_matches, and reference images.

schemas.py: Defines Pydantic data models for structured API responses.

logger.py: Tracks system activities and errors for real-time monitoring.

constants.py: Centralized configuration for thresholds and model settings.

**Key Technical Features**

High Accuracy: Uses Facenet512 (512-dimensional embeddings) for deep feature extraction.

Optimized Performance: Processes every 15th frame to balance speed and accuracy.

Smart Selection: Automatically saves only the largest and clearest face image for each unique person.

Automated Categorization: Sorts results into Reference, Matches, and Non-Matches.

How to Run

1. Install Dependencies
Open your terminal in the project folder and run:

pip install -r requirements.txt

2. Start the Server
Run the following command to start the FastAPI server:

uvicorn main:app --reload

The server will start at: http://127.0.0.1:8000

3. Access API Documentation
Once the server is running, you can test the API directly via Swagger UI:

Open your browser and go to: http://127.0.0.1:8000/docs

AND 

You can also access it from POSTMAN

POSTMAN DOCUMENTATION LINK : https://documenter.getpostman.com/view/53298723/2sBXinGqAg

