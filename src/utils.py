"""
Utility functions for the Depression Detection Project
Handles model downloads, file management, and setup tasks
"""

import os
import logging
from typing import Optional, List
import kagglehub
from pathlib import Path

logger = logging.getLogger(__name__)

def download_shape_predictor(force_download: bool = False) -> Optional[str]:
    """
    Download the shape predictor file if not already available
    
    Args:
        force_download: If True, download even if file exists
        
    Returns:
        Path to the shape predictor file, or None if failed
    """
    try:
        # Define the target path
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        shape_predictor_path = models_dir / "shape_predictor_68_face_landmarks.dat"
        
        # Check if file already exists
        if shape_predictor_path.exists() and not force_download:
            logger.info(f"Shape predictor already exists at: {shape_predictor_path}")
            return str(shape_predictor_path)
        
        logger.info("Downloading shape predictor file...")
        
        # Download using kagglehub
        path = kagglehub.dataset_download("sergiovirahonda/shape-predictor-68-face-landmarksdat")
        
        if path and len(path) > 0:
            logger.info(f"Download completed. Path: {path}")
            
            # Handle the path properly - kagglehub returns a list with the full path
            download_path = path[0]
            logger.info(f"Raw download path: {download_path}")
            
            # Use the full path directly
            source_file = Path(download_path) / "shape_predictor_68_face_landmarks.dat"
            logger.info(f"Looking for file: {source_file}")
            
            if source_file.exists():
                logger.info(f"Found shape predictor file: {source_file}")
                # Copy to models directory
                import shutil
                shutil.copy2(source_file, shape_predictor_path)
                logger.info(f"Shape predictor downloaded to: {shape_predictor_path}")
                return str(shape_predictor_path)
            else:
                logger.error(f"Shape predictor file not found at: {source_file}")
                return None
        else:
            logger.error("Failed to download shape predictor")
            return None
            
    except Exception as e:
        logger.error(f"Error downloading shape predictor: {e}")
        return None

def check_model_files() -> dict:
    """
    Check which model files are available and which need to be downloaded
    
    Returns:
        Dictionary with status of each required model file
    """
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    required_files = {
        "shape_predictor": "shape_predictor_68_face_landmarks.dat",
        "trained_model": "depression_detector.pkl",
        "feature_scaler": "feature_scaler.pkl"
    }
    
    status = {}
    
    for file_type, filename in required_files.items():
        file_path = models_dir / filename
        status[file_type] = {
            "exists": file_path.exists(),
            "path": str(file_path),
            "size": file_path.stat().st_size if file_path.exists() else 0
        }
    
    return status

def setup_models() -> dict:
    """
    Set up all required model files
    
    Returns:
        Dictionary with setup results
    """
    logger.info("Setting up model files...")
    
    # Check current status
    status = check_model_files()
    
    # Download shape predictor if needed
    if not status["shape_predictor"]["exists"]:
        logger.info("Shape predictor not found, downloading...")
        shape_predictor_path = download_shape_predictor()
        if shape_predictor_path:
            status["shape_predictor"]["exists"] = True
            status["shape_predictor"]["path"] = shape_predictor_path
            status["shape_predictor"]["size"] = Path(shape_predictor_path).stat().st_size
        else:
            logger.error("Failed to download shape predictor")
    
    # Check if we have the trained model
    if not status["trained_model"]["exists"]:
        logger.warning("Trained depression detection model not found.")
        logger.info("You can train a model using the notebook or main application.")
    
    return status

def get_model_path(model_type: str) -> Optional[str]:
    """
    Get the path to a specific model file
    
    Args:
        model_type: Type of model ('shape_predictor', 'trained_model', 'feature_scaler')
        
    Returns:
        Path to the model file, or None if not found
    """
    models_dir = Path("models")
    
    model_files = {
        "shape_predictor": "shape_predictor_68_face_landmarks.dat",
        "trained_model": "depression_detector.pkl",
        "feature_scaler": "feature_scaler.pkl"
    }
    
    if model_type not in model_files:
        logger.error(f"Unknown model type: {model_type}")
        return None
    
    file_path = models_dir / model_files[model_type]
    
    if file_path.exists():
        return str(file_path)
    else:
        logger.warning(f"Model file not found: {file_path}")
        return None

def cleanup_downloads() -> None:
    """
    Clean up temporary download files
    """
    try:
        # Remove any temporary files created during download
        temp_dirs = [d for d in Path(".").glob("kagglehub_*") if d.is_dir()]
        for temp_dir in temp_dirs:
            import shutil
            shutil.rmtree(temp_dir)
            logger.info(f"Cleaned up temporary directory: {temp_dir}")
    except Exception as e:
        logger.warning(f"Error during cleanup: {e}")

def print_setup_status() -> None:
    """
    Print the current setup status of model files
    """
    status = check_model_files()
    
    print("\n" + "="*50)
    print("MODEL FILES STATUS")
    print("="*50)
    
    for model_type, info in status.items():
        status_symbol = "✅" if info["exists"] else "❌"
        size_mb = info["size"] / (1024 * 1024) if info["size"] > 0 else 0
        
        print(f"{status_symbol} {model_type.replace('_', ' ').title()}:")
        print(f"   Path: {info['path']}")
        print(f"   Size: {size_mb:.2f} MB" if info["exists"] else "   Status: Not found")
        print()
    
    print("="*50)

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Print current status
    print_setup_status()
    
    # Set up models
    setup_models()
    
    # Print updated status
    print_setup_status() 