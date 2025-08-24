# AI-HEADER
# ==============================================================================
# File: video_processor.py
# Purpose: This module provides a class to handle video file operations,
#          including reading, processing, and writing frames with a specified
#          detection model. It encapsulates the complexities of OpenCV's
#          VideoCapture and VideoWriter.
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
import sys

import cv2
import numpy as np
import logging
from typing import Any, Dict, Optional, Union, Tuple

from app.utilities.logger import logger
from app.utilities.config import output_file, video_path
from app.processing.frame_processor import FrameProcessor

# AI-CHANGE: Using standard logging for consistency.
logger = logging.getLogger(__name__)


# ==============================================================================
# SECTION: VideoProcessor Class
# ==============================================================================
class VideoProcessor:
    """A class to manage video file input/output and frame processing.

    This class handles the lifecycle of a video file, from opening and reading
    frames to processing them with a `FrameProcessor` and optionally writing
    the results to a new file.

    Attributes:
        video_reader (Optional[cv2.VideoCapture]): The OpenCV video capture object.
        frame_processor (FrameProcessor): The object responsible for
            processing individual frames.
        video_writer (Optional[cv2.VideoWriter]): The OpenCV video writer object.
        frame_width (int): The width of video frames in pixels.
        frame_height (int): The height of video frames in pixels.
        fps (float): The frames per second of the video.
        frame_count (int): The total number of frames in the video.
    """

    def __init__(self, detection_model_name: str, config: dict):
        """Initializes the VideoProcessor with a detection model.

        Args:
            detection_model_name: The name or path of the model to use for
                frame processing.
        """
        # AI-THINKS
        # Initializing attributes to None or a default value is good practice
        # to ensure the object is in a clean, defined state.

        if config:
            self.load_config(config)
        else:
            self.video_reader: Optional[cv2.VideoCapture] = None
            self.detection_model_name = detection_model_name
            self.frame_processor: FrameProcessor = FrameProcessor(detection_model_name)
            self.video_writer: Optional[cv2.VideoWriter] = None
            self.frame_width: int = 0
            self.frame_height: int = 0
            self.fps: float = 30.0
            self.frame_count: int = 0
            self.video_path = None
        # TODO: [A.I.]: Consider adding a lock mechanism if this class will be
        # used in a multi-threaded or multi-process environment.

    def load_config(self, config):
        try:
            for param, value in config.items():
                setattr(self, param, value)
        except AttributeError:
            logger.exception(f"Fatal error while loading parameters. Attribute {param} not found.")
            sys.exit(-1)

    def open_video(self, path: str) -> bool:
        """Opens a video file and initializes its properties.

        Args:
            path: The full path to the video file.

        Returns:
            True if the video was opened successfully, False otherwise.
        """
        logger.info(f"Opening video file: {path}")
        # AI-TRYEXCEPT
        try:
            if self.video_reader and self.video_reader.isOpened():
                logger.info("Another video already open, closing...")
                self.video_reader.release()

            self.video_reader = cv2.VideoCapture(path)

            if not self.video_reader.isOpened():
                logger.error("Error: Could not open video file.")
                return False

            self.video_path = path

            self.frame_width = int(self.video_reader.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
            self.frame_height = int(self.video_reader.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
            fps = self.video_reader.get(cv2.CAP_PROP_FPS)
            self.fps = float(fps) if fps and fps > 0 else 30.0
            self.frame_count = int(self.video_reader.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            self.seek_to(0)
            return True
        except Exception:
            # TODO: [A.I.]: Differentiate between various potential errors (e.g., file
            # corruption, unsupported format).
            logger.exception(f"An unexpected error occurred while opening video: {path}")
            return False

    def get_info(self) -> Dict[str, Union[int, float]]:
        """Retrieves video properties.

        Returns:
            A dictionary containing the video's fps, frame count, width, and height.
        """
        return {
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.frame_width,
            "height": self.frame_height,
        }

    def get_current_index(self) -> int:
        """Gets the index of the next frame to be read.

        Returns:
            The current frame index as an integer. Returns 0 if no video is open.
        """
        if not self.video_reader:
            return 0
        # AI-THINKS
        # The return value from cv2.CAP_PROP_POS_FRAMES is a float, so casting
        # to an integer is necessary.
        return int(self.video_reader.get(cv2.CAP_PROP_POS_FRAMES))

    def seek_to(self, frame_idx: int) -> None:
        """Seeks to a specific frame index in the video.

        Args:
            frame_idx: The 0-based index of the frame to seek to.
        """
        # AI-THINKS
        # The logic ensures the seek index is within valid bounds to prevent
        # OpenCV from returning unexpected results.
        if self.video_reader:
            # AI-CHANGE: The original logic had a bug. max(self.frame_count - 1, 0)
            # is not quite correct for a min() call. A more direct check for
            # a valid range is better.
            frame_idx = max(0, min(int(frame_idx), self.frame_count - 1 if self.frame_count > 0 else 0))
            self.video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    def set_param(self, name: str, value: Any) -> None:
        """Sets a parameter for the video processor or its frame processor.

        Args:
            name: The name of the parameter.
            value: The new value for the parameter.
        """
        logger.debug(f"{self}: Changing parameter '{name}' to value = {value}")
        # AI-TRYEXCEPT
        try:
            if name == 'model':
                logger.info(f"Switching to model {value}...")
                self.frame_processor = FrameProcessor(value)
            if name == 'tracking-enabled':
                logger.info(f"Enable Tracking set to {bool(value)}.")
                self.frame_processor.tracking_enabled = bool(value)
            if name == 'draw-bboxes':
                self.frame_processor.draw_bboxes = bool(value)
            # TODO: [A.I.]: This part of the logic assumes that if a parameter is not
            # a 'model' or 'tracking-enabled', it belongs to the frame_processor.
            # This is a bit of a leaky abstraction. Consider a more explicit
            # parameter mapping or a separate method for frame_processor params.
            if hasattr(self.frame_processor, 'set_param'):
                self.frame_processor.set_param(name, value)
        except Exception:
            logger.exception(f"set_param failed for {name}={value}")

    def get_next_processed_frame(self) -> Optional[np.ndarray]:
        """Reads the next frame, processes it, and returns the result.

        Returns:
            The processed frame as a NumPy array, or None if no more frames
            are available or no video is open.
        """
        if not self.video_reader:
            return None
        # AI-TRYEXCEPT
        try:
            ret, frame = self.video_reader.read()
            if not ret or frame is None:
                return None
            processed = self.frame_processor.process_frame(frame)
            return processed
        except Exception:
            # TODO: [A.I.]: Add specific exceptions for OpenCV read errors.
            logger.exception("An error occurred while reading or processing the next frame.")
            return None

    def get_frame_data(self) -> list:
        """Retrieves processed data (detections or tracks) for the current frame.

        Prefer tracks (stable across frames) for UI table and overlays.
        You can switch to detections if you want raw detections instead.

        Returns:
            A list of dictionaries or objects representing detections or tracks.
            Returns an empty list on failure.
        """
        # AI-TRYEXCEPT
        try:
            if self.frame_processor.tracking_enabled:
                return self.frame_processor.get_last_trackers()
            else:
                return self.frame_processor.get_last_detections()
        except Exception:
            # This is a generic catch-all. The error likely originates in the
            # frame_processor. The `logger.exception` call will capture the
            # traceback, which is what we want here.
            logger.exception("Something went wrong while trying to fetch frame data.")
            return []

    def process_full_video_and_save(self) -> None:
        """Processes the entire video and saves the output to a new file.
        """
        # AI-THINKS
        # The logic here assumes that the video has already been successfully
        # opened by a call to `open_video()`.
        if not self.video_reader or not self.video_reader.isOpened():
            logger.error("No video is open to process and save.")
            return

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # AI-TRYEXCEPT
        try:
            self.video_writer = cv2.VideoWriter(output_file, fourcc, self.fps,
                                                (self.frame_width, self.frame_height))
            if not self.video_writer.isOpened():
                logger.error("Failed to initialize video writer.")
                return

            # AI-CHANGE: Ensure the video processing starts from the beginning.
            # It's safer to explicitly set the position.
            self.seek_to(0)

            for _ in range(self.frame_count):
                ret, frame = self.video_reader.read()
                if not ret:
                    break
                processed = self.frame_processor.process_frame(frame)
                self.video_writer.write(processed)

            logger.info("Video processing complete.")
        except Exception:
            logger.exception("An error occurred during full video processing and saving.")
        finally:
            self.release()

    def release(self) -> None:
        """Releases the video reader and writer objects.
        """
        # AI-THINKS
        # This method is crucial for releasing system resources (file handles)
        # managed by OpenCV, preventing potential resource leaks.
        if self.video_reader:
            self.video_reader.release()
            self.video_reader = None
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None


    # TODO: Reset widgets to default positions, discard old trackers, initialize new instances of FrameProcessor maybe.
    #       Needed when we open another video
    def reset_state(self):
        pass

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation of the object."""
        return f"VideoProcessor(file_open={self.video_reader is not None}, fps={self.fps})"

    def get_current_params(self):
        pass