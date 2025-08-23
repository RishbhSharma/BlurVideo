# AI-HEADER
# ==============================================================================
# File: video_reader.py
# Purpose: This module provides a wrapper class for OpenCV's VideoCapture to
#          read frames from a video file with enhanced error handling,
#          utility methods, and documentation.
#
# Annotated by AI on: 2025-08-23
#
# Tagging Scheme:
#   AI-HEADER: Top-of-file header for AI-annotated files.
#   AI-THINKS: Explanatory notes about code blocks.
#   TODO: [A.I.]: Actionable items for future improvements or issues.
#   AI-TRYEXCEPT: Newly added or refined try/except blocks.
#   AI-CHANGE: Non-trivial code edits (bug fixes, safety guards, etc.).
# ==============================================================================

from typing import Any, Optional, Tuple

import cv2
import numpy as np
import logging

from app.utilities.logger import logger

# AI-CHANGE: Using standard logging for consistency.
logger = logging.getLogger(__name__)


# ==============================================================================
# SECTION: VideoFileReader Class
# ==============================================================================
class VideoFileReader(cv2.VideoCapture):
    """A wrapper for OpenCV's VideoCapture, responsible for reading frames.

    This class extends `cv2.VideoCapture` to provide a more robust and
    documented interface for video file operations. It adds methods for
    retrieving video properties and handling frame reading with explicit
    error checks.

    Attributes:
        video_path (str): The path to the video file.
    """

    def __init__(self, file_path: str):
        """Initializes the VideoFileReader with the path to a video file.

        Args:
            file_path: The path to the video file.
        """
        # AI-THINKS
        # The constructor initializes the `video_path` attribute and then
        # calls the parent class's constructor with the file path.
        self.video_path: str = file_path
        super().__init__(file_path)

    # TODO: cache this function by using a pointer-index to current frame
    def get_frame(self, resize: Optional[Tuple[int, int]] = None, flip: bool = False) -> Optional[np.ndarray]:
        """Reads a frame from the video file.

        Args:
            resize: A tuple `(width, height)` to resize the frame to. Defaults
                to None.
            flip: If True, flips the frame horizontally. Defaults to False.

        Returns:
            The read video frame as a NumPy array, or None if no frame was read.
        """
        logger.info("Reading frame...")
        # AI-TRYEXCEPT
        try:
            ret, frame = self.read()
            if not ret or frame is None:
                logger.debug(f"No frame was read. file:{self.video_path}")
                return None

            if resize is not None:
                frame = cv2.resize(src=frame, dsize=resize)

            if flip:
                frame = cv2.flip(frame, 1)

            # todo: implemented preprocess feature for adjusting exposure,
            #  might not be the right place for this.
            #  adjust exposure (increase or decrease pixel values)
            exposure_factor = 1.0  # Adjust this value to control the level of exposure
            img_adjusted = np.clip(frame * exposure_factor, 0, 255).astype(np.uint8)
            return img_adjusted

        except Exception:
            # TODO: [A.I.]: Add more specific exception handling for OpenCV errors.
            logger.exception(f"An unexpected error occurred while reading frame from {self.video_path}")
            return None

    def get_fps(self) -> float:
        """Retrieves the frames per second (FPS) of the video."""
        return self.get(cv2.CAP_PROP_FPS)

    def get_width(self) -> int:
        """Retrieves the width of the video frames."""
        return int(self.get(cv2.CAP_PROP_FRAME_WIDTH))

    def get_height(self) -> int:
        """Retrieves the height of the video frames."""
        return int(self.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def get_dimensions(self) -> Tuple[int, int]:
        """Retrieves the dimensions (width, height) of the video frames."""
        return (self.get_width(), self.get_height())

    def get_frame_count(self) -> int:
        """Retrieves the total number of frames in the video."""
        return int(self.get(cv2.CAP_PROP_FRAME_COUNT))

    def reset_position(self) -> None:
        """Resets the video stream position to the first frame."""
        self.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation of the object."""
        return f"Video Reader for file {self.video_path}"