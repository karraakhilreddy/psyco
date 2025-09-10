"""
Main Launcher for PHQ-9 Depression Assessment System
Starts the application with welcome page and system check
"""

import sys
import os
import logging
from typing import Optional

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Main launcher function"""
    try:
        logger.info("Starting PHQ-9 Depression Assessment System")
        
        # Import and start welcome page
        from welcome_page import WelcomePage
        
        # Create and show welcome page
        welcome = WelcomePage()
        welcome.show_welcome()
        
    except ImportError as e:
        logger.error(f"Import error: {e}")
        print(f"Error: Could not import required modules. {e}")
        print("Please ensure all dependencies are installed.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Application error: {e}")
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 