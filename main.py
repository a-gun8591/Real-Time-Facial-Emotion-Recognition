"""
===========================================================
DeepFER - Main Entry Point
Author: Kaustubh Valanjuwani
===========================================================
"""

import subprocess
import sys
from pathlib import Path


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\n" + "=" * 60)
    print("DeepFER - Facial Emotion Recognition")
    print("=" * 60)

    webcam_path = Path(__file__).parent / "src" / "webcam.py"

    if not webcam_path.exists():

        print(f"\nError: webcam.py not found.\n{webcam_path}")
        sys.exit(1)

    try:

        subprocess.run(

            [sys.executable, str(webcam_path)],

            check=True

        )

    except subprocess.CalledProcessError:

        print("\nWebcam exited with an error.")

    except KeyboardInterrupt:

        print("\nProgram interrupted by user.")

    finally:

        print("\nThank you for using DeepFER!")
        print("=" * 60)


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()