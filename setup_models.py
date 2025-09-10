#!/usr/bin/env python3
"""
Setup script for Depression Detection Project
Downloads required model files and sets up the environment
"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils import setup_models, print_setup_status, download_shape_predictor

def main():
    """Main setup function"""
    print("="*60)
    print("DEPRESSION DETECTION PROJECT SETUP")
    print("="*60)
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n1. Checking current model files...")
    print_setup_status()
    
    print("\n2. Setting up required model files...")
    try:
        # Set up models (this will download shape predictor if needed)
        status = setup_models()
        
        print("\n3. Setup completed!")
        print_setup_status()
        
        # Check if shape predictor is available
        shape_predictor_path = status.get("shape_predictor", {}).get("path")
        if shape_predictor_path and Path(shape_predictor_path).exists():
            print("\n✅ Shape predictor is ready!")
        else:
            print("\n❌ Shape predictor setup failed.")
            print("You can try downloading manually:")
            print("   python -c \"from src.utils import download_shape_predictor; download_shape_predictor()\"")
        
        # Check if trained model exists
        trained_model_path = status.get("trained_model", {}).get("path")
        if trained_model_path and Path(trained_model_path).exists():
            print("✅ Trained model is available!")
        else:
            print("⚠️  Trained model not found.")
            print("   You can train a model using the notebook or main application.")
        
        print("\n" + "="*60)
        print("SETUP COMPLETE!")
        print("="*60)
        print("\nNext steps:")
        print("1. Run the main application: python src/main.py")
        print("2. Or explore the notebook: jupyter notebook notebooks/analysis_demo.ipynb")
        print("3. Or run tests: python -m pytest tests/")
        
    except Exception as e:
        print(f"\n❌ Setup failed with error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have internet connection")
        print("2. Check if kagglehub is installed: pip install kagglehub")
        print("3. Try downloading manually: python src/utils.py")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 