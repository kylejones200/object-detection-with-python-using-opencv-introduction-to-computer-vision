"""Backward-compatible entry point. Prefer: uv run opencv-demos"""

from opencv_demos.runner import main

if __name__ == "__main__":
    main()
