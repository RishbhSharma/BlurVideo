# AI-HEADER
# ==============================================================================
# File: frame_processor.py
# Purpose: This module defines the core FrameProcessor class, responsible for
#          detecting objects, tracking them across frames, and anonymizing
#          the detected areas by applying a blur filter. It acts as the central
#          processing unit for each video frame.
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

import cv2
import numpy as np
from typing import List, Dict, Any, Union, Tuple
import logging

from app.components.models import model_loader
from app.components.detections import Detection

from app.processing.tracking import TrackerHandler

from app.utilities.procedures import timeit
from app.utilities.config import blur_kernel

logger = logging.getLogger(__name__)


# ==============================================================================
# SECTION: FrameProcessor Class
# ==============================================================================
# TODO: [A.I.]: Update usages of Frame Processor to include chosen_labels (and upward calls, i.e. TTK UI)
class FrameProcessor:
    """Processes a single frame: detection, (optional) tracking, anonymization.

    This class orchestrates the pipeline for a single video frame. It uses a
    detection model to find objects, an optional tracker to maintain their
    identity across frames, and a method to apply a blurring filter for
    anonymization. It also provides data for a user interface.
    """

    @timeit
    def __init__(self, model_name: str, chosen_labels: List[str] = []):
        """Initializes the FrameProcessor.

        Args:
            model_name: The name or path of the detection model to use.
            chosen_labels: A list of labels to filter detections by.
                Defaults to an empty list, meaning all labels are considered.
        """
        # AI-THINKS
        # The constructor sets up the core components: the detection model and
        # the tracking handler. It also initializes runtime parameters and
        # data structures to store the results of processing.
        # AI-TRYEXCEPT
        try:
            self.model = model_loader(model_name)
        except Exception:
            # TODO: [A.I.]: This should be more specific. A custom exception for
            # model loading failures would be ideal.
            logger.exception(f"Failed to load model: {model_name}")
            self.model = None

        self.tracking_handler = TrackerHandler()
        self.tracking_enabled: bool = True
        self.chosen_labels: List[str] = chosen_labels

        # Runtime-tunable parameters
        self.blur_kernel: Tuple[int, int] = blur_kernel  # tuple of two odd ints

        # Data exposed to UI after each call
        self.last_detections: List[Detection] = []
        # Tracks as list of dicts: {id, conf, bbox=(x1,y1,x2,y2)}
        self.tracker_data: List[Dict[str, Any]] = []

    # ==============================================================================
    # SUBSECTION: Public API used by VideoProcessor/UI
    # ==============================================================================
    def set_blur_kernel(self, k: Union[int, Tuple[int, int]]):
        """Sets the size of the blurring kernel.

        Args:
            k: An integer (applies to both dimensions) or a (kx, ky) tuple.
               The values will be automatically adjusted to be odd and >= 1.
        """
        if isinstance(k, int):
            kx = ky = self._to_odd(k)
        elif isinstance(k, tuple) and len(k) == 2:
            kx, ky = map(self._to_odd, k)
        else:
            # TODO: [A.I.]: A ValueError would be more appropriate here.
            logger.warning(f"Invalid type for blur kernel: {type(k)}. Using default.")
            return

        self.blur_kernel = (kx, ky)

    def set_tracking_enabled(self, enabled: bool):
        """Enables or disables object tracking."""
        self.tracking_enabled = bool(enabled)

    def set_model(self, model_name: str):
        """Swaps the detection model on the fly.

        Args:
            model_name: The name or path of the new model.
        """
        # AI-TRYEXCEPT
        try:
            self.model = model_loader(model_name)
            logger.info(f"Switched model to: {model_name}")
            # TODO: [A.I.]: Reset tracking handler when model is changed?
            # A new model might have different detection characteristics.
            # self.tracking_handler.reset_defaults()
        except Exception:
            logger.exception(f"Failed to switch model to {model_name}.")

    def get_last_detections(self) -> List[Dict[str, Any]]:
        """Returns a simplified list of detections for UI display.

        Returns:
            A list of dictionaries, where each dictionary represents a detection
            and contains 'id', 'label', 'conf', and 'bbox' keys.
        """
        out: List[Dict[str, Any]] = []
        for i, det in enumerate(self.last_detections):
            # AI-TRYEXCEPT
            try:
                x1, y1, x2, y2 = det.xyxy_int()
            except AttributeError:
                # Fallback for older Detection objects or different structures.
                try:
                    x1, y1, x2, y2 = det.bbox
                except AttributeError:
                    logger.warning("Detection object lacks a recognized bbox attribute.")
                    continue
                except Exception:
                    logger.exception("An unexpected error occurred while getting bbox.")
                    continue
            except Exception:
                logger.exception("An unexpected error occurred while getting detection bbox.")
                continue

            out.append({
                "id": getattr(det, "id", i),
                "label": getattr(det, "label", "face"),
                "conf": float(getattr(det, "conf", getattr(det, "confidence", 1.0))),
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
            })
        return out

    def get_last_trackers(self) -> List[Dict[str, Any]]:
        """Returns the last processed tracker data for UI display.

        Returns:
            A list of dictionaries, where each dictionary represents a tracker
            and contains 'id', 'conf', 'bbox', etc.
        """
        return self.tracker_data

    # ==============================================================================
    # SUBSECTION: Core processing
    # ==============================================================================
    @timeit
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Processes a single frame through the detection, tracking, and anonymization pipeline.

        Args:
            frame: A NumPy array representing the video frame.

        Returns:
            The processed frame as a NumPy array with anonymized areas.
        """
        # 1) Detect
        # AI-THINKS
        # This call to `self.model.detect_faces` is a critical integration point.
        # It's assumed the model returns a list of `Detection` objects.
        if self.model is None:
            logger.error("Model not loaded. Cannot process frame.")
            return frame.copy()

        detections: List[Detection] = self.model.detect_faces(frame, self.chosen_labels)
        self.last_detections = detections

        # 2) Track (optional)
        if self.tracking_enabled:
            # AI-THINKS
            # The tracking handler is updated with the latest detections.
            # This is where the core tracking logic is executed.
            self.tracking_handler.update_from_detections(detections)

        # Prepare last_tracks for UI
        self._get_data_for_ui(dtype="tracker", min_confidence=0.0)

        # 3) Anonymize (uses trackers)
        processed_frame = self._anonymize_faces(frame.copy())
        return processed_frame

    def _get_data_for_ui(self, dtype: str = "tracker", min_confidence: float = 0.0) -> None:
        """Helper method to format tracker data for the UI.

        Args:
            dtype: The type of data to prepare ('tracker' or 'detection').
            min_confidence: The minimum confidence score to include the item.
        """
        data: List[Dict[str, Any]] = []
        if dtype == "tracker":
            # AI-THINKS
            # The original code's `try...except` block was too broad. This is
            # a potential point of failure if the `Tracker` object's methods
            # change.
            for tracker_id, tracker in self.tracking_handler.trackers.items():
                # AI-TRYEXCEPT
                try:
                    # Your tracker returns (x1, x2, y1, y2)
                    x1, x2, y1, y2 = tracker.get_xyxy_as_int(min_confidence=0.8, integer=True)
                    # Convert to (x1, y1, x2, y2) for UI
                    bbox = (int(x1), int(y1), int(x2), int(y2))
                    conf = float(getattr(tracker, "confidence", 1.0))
                    label = tracker.detection.label
                    color = getattr(tracker, "color")
                    if conf >= min_confidence:
                        data.append({
                            "id": tracker_id,
                            "label": label,
                            "conf": conf,
                            "bbox": bbox,
                            "color": color
                        })
                except AttributeError:
                    logger.warning("Tracker object missing required attributes (e.g., 'get_xyxy_as_int').")
                    continue
                except Exception:
                    logger.exception("An unexpected error occurred while collecting Tracker data for UI.")
                    continue
        else:
            # TODO: [A.I.]: Implement logic to get detection data directly if needed.
            logger.warning(f"Data type '{dtype}' not yet supported for UI data collection.")

        self.tracker_data = data

    @timeit
    def _anonymize_faces(self, frame: np.ndarray) -> np.ndarray:
        """Applies a blurring filter to areas of the frame covered by active trackers.

        Args:
            frame: The original frame as a NumPy array.

        Returns:
            The anonymized frame as a NumPy array.
        """
        # Mask blurred areas covered by active trackers
        # AI-THINKS
        # The mask is used to combine the original frame and the blurred frame,
        # ensuring only the regions of interest are anonymized.
        mask = np.zeros_like(frame, dtype=np.uint8)

        for tracker_id, tracker in self.tracking_handler.get_all_trackers():
            # AI-TRYEXCEPT
            try:
                # TODO: [A.I.]: min_confidence can use some value; it's currently 0.0.
                # It's better to use a specific confidence threshold from config.
                x1, x2, y1, y2 = tracker.get_xyxy_as_int(min_confidence=0.0, integer=True)
                mask[y1:y2, x1:x2, 0:3] = 1
            except Exception:
                logger.exception(f"Failed to get bounding box for tracker {tracker_id}.")
                continue

        blurred_frame = cv2.GaussianBlur(frame, self.blur_kernel, 0)
        # AI-THINKS
        # This line cleverly uses NumPy array operations to apply the mask.
        result = mask * blurred_frame + (1 - mask) * frame
        return result

    # ==============================================================================
    # SUBSECTION: Utilities and Parameters
    # ==============================================================================
    @staticmethod
    def _to_odd(k: int) -> int:
        """Ensures an integer is odd and at least 1, for use in a blur kernel.

        Args:
            k: The integer value.

        Returns:
            The nearest odd integer >= 1.
        """
        k = max(int(k), 1)
        if k % 2 == 0:
            k += 1
        return k

    def set_param(self, name: str, value: Any) -> None:
        """Sets a configurable parameter for the FrameProcessor or its sub-components.

        Args:
            name: The name of the parameter to set.
            value: The new value for the parameter.
        """
        logger.debug(f"{self}: Changing parameter '{name}' to value: {value}")

        # AI-TRYEXCEPT
        try:
            if name == "blur":
                self.set_blur_kernel(value)
            # TODO: [A.I.]: This part of the logic assumes that any other parameter
            # belongs to the tracking handler. This is a fragile design and
            # should be refactored into a more explicit mapping.
            elif name in ("tracker_decay_rate",
                          "min_bbox_iou,",
                          "min_tracker_conf",
                          "max_trackers",):
                self.tracking_handler.set_param(name, value)
            else:
                logger.warning(f"Attempted to set an unknown parameter: '{name}'")
        except Exception:
            logger.exception(f"An unexpected error occurred while setting parameter '{name}'.")

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation of the object."""
        return f"FrameProcessor(model={self.model.__class__.__name__}, tracking_enabled={self.tracking_enabled})"