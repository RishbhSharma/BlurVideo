# AI-HEADER
# ==============================================================================
# File: detections.py
# Purpose: This module defines a standardized dataclass for representing
#          object detections. It ensures consistent data handling and provides
#          a foundation for passing detection information between different
#          components of the application.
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

from dataclasses import dataclass
from typing import Union, Tuple, Any
import torch
import logging

logger = logging.getLogger(__name__)


# ==============================================================================
# SECTION: Data Classes
# ==============================================================================
@dataclass
class Detection:
    """A standardized data container for a single object detection.

    This dataclass provides a consistent structure for representing detections
    from a model, including a bounding box, confidence score, and a label.
    It automatically converts bounding box tuples to PyTorch tensors for
    compatibility with tensor-based operations like IoU calculation.

    Attributes:
        bbox (Union[Tuple[int, int, int, int], torch.Tensor]): The bounding box
            coordinates in (x1, y1, x2, y2) format. Can be a tuple or a tensor.
        confidence (float): The confidence score of the detection, ranging from 0.0 to 1.0.
        label (str): The class label of the detected object (e.g., 'face').
    """
    bbox: Union[Tuple[int, int, int, int], torch.Tensor]
    confidence: float
    label: str = ''

    def __post_init__(self) -> None:
        """Converts the bounding box tuple into a PyTorch tensor after initialization.

        This ensures the data is in the correct format for subsequent operations.
        """
        # AI-THINKS
        # The __post_init__ method is a good place to perform type
        # conversions and validation after the initial dataclass attributes
        # have been assigned. This ensures the `bbox` attribute is always a
        # `torch.Tensor` for consistent use in downstream functions.
        # AI-TRYEXCEPT
        try:
            if isinstance(self.bbox, tuple):
                self.bbox = torch.tensor(self.bbox, dtype=torch.float32)
        except Exception:
            # TODO: [A.I.]: Consider a more specific exception like `TypeError` or
            # `ValueError` if the tuple conversion fails.
            logger.exception("Failed to convert bounding box tuple to tensor.")
            # AI-CHANGE: Ensure `self.bbox` is set to a safe default if conversion fails.
            self.bbox = torch.tensor((0, 0, 0, 0), dtype=torch.float32)

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation of the object.

        Returns:
            A string containing the bbox, confidence, and label.
        """
        return f"Detection. bbox: {self.bbox}, conf: {self.confidence}, label: {self.label}."