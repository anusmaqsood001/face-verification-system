import logging
import sys

def setup_logger():
    """
    Initializes a professional logger for the Face Verification API.
    Follows standardized logging formats for easy monitoring. 
    """
    logger = logging.getLogger("FaceVerificationAPI")
    logger.setLevel(logging.INFO)

    # Define log message structure: Timestamp - Name - Level - Message
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Configure Console Handler to output logs to standard stream (stdout)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger

logger = setup_logger()