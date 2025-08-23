# AI-HEADER
# ==============================================================================
# File: procedures.py
# Purpose: Provides a collection of utility functions for the Privacy Tool,
#          including operations for bounding box calculations, drawing on frames,
#          and logging/timing.
#
# Annotated by AI on: 2025-08-24
#
# Tagging Scheme:
#   AI-HEADER: Top-of-file header for AI-annotated files.
#   AI-THINKS: Explanatory notes about code blocks.
#   TODO: [A.I.]: Actionable items for future improvements or issues.
#   AI-TRYEXCEPT: Newly added or refined try/except blocks.
#   AI-CHANGE: Non-trivial code edits (bug fixes, safety guards, etc.).
# ==============================================================================

from timeit import timeit

import cv2
import numpy as np
import torch

from app.utilities.config import font, font_scale, thickness, line_type
from app.utilities.logger import logger

# ==============================================================================
# SECTION: Bounding Box and Frame Operations
# ==============================================================================

def calculate_iou(box1, box2):
    """Calculates the Intersection over Union (IOU) between two bounding boxes.

    Args:
        box1 (torch.Tensor): Bounding box 1 in XYXY format.
        box2 (torch.Tensor): Bounding box 2 in XYXY format.

    Returns:
        float: The IOU between the two bounding boxes.
    """

    # AI-THINKS:
    # This function is a standard implementation of IOU. It correctly handles the case
    # where there is no intersection by clamping the intersection dimensions to zero.
    # It uses PyTorch tensors, which is consistent with the rest of the application's
    # use of PyTorch models. The calculation ensures that the IOU is between 0 and 1.

    # Extract coordinates
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2

    # Calculate intersection area
    w_intersection = torch.max(torch.tensor(0), torch.min(x2, x4) - torch.max(x1, x3))
    h_intersection = torch.max(torch.tensor(0), torch.min(y2, y4) - torch.max(y1, y3))
    intersection_area = w_intersection * h_intersection

    # Calculate union area
    union_area = (x2 - x1) * (y2 - y1) + (x4 - x3) * (y4 - y3) - intersection_area

    # Calculate IOU
    iou = intersection_area / union_area

    return iou


def xywh_to_xyxy(x: torch.Tensor | np.ndarray):
    """
    Convert bounding box coordinates from (x, y, width, height) format to (x1, y1, x2, y2) format where (x1, y1) is the
    top-left corner and (x2, y2) is the bottom-right corner. Note: ops per 2 channels faster than per channel.

    Args:
        x (np.ndarray | torch.Tensor): The input bounding box coordinates in (x, y, width, height) format.

    Returns:
        y (np.ndarray | torch.Tensor): The bounding box coordinates in (x1, y1, x2, y2) format.
    """
    assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
    y = torch.empty_like(x) if isinstance(x, torch.Tensor) else np.empty_like(x)  # faster than clone/copy
    xy = x[..., :2]  # centers
    wh = x[..., 2:]  # width-height
    y[..., :2] = xy   # top left xy
    y[..., 2:] = xy + wh  # bottom right xy

    return y


def write_text_on_frame(frame, text, position, color = (127, 127, 127)):
    """Writes text on a video frame using OpenCV."""
    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.putText(frame, text, position, font,
                font_scale, color, thickness, line_type)


def update_mask_by_bbox(mask, xyxy):
    """Updates a mask by setting the region defined by a bounding box to 1."""
    x1, x2, y1, y2 = xyxy
    mask[y1:y2, x1:x2, 0:3] = 1


def draw_bbox_label_for_tracker(frame, t_id, tracker, x, y):
    """Draws a bounding box and label on a frame for a specific tracker."""
    label_text = f"ID:{t_id}, Confidence:{int(tracker.confidence * 100)}"
    text_size, _ = cv2.getTextSize(label_text, font, font_scale, thickness)
    position = (x - text_size[0] - 10, y + 10)
    write_text_on_frame(frame=frame, text=label_text, position=position, color=tracker.color)

# ==============================================================================
# SECTION: Decorators
# ==============================================================================

def log_function(func):
    """A decorator to log function calls. Currently disabled."""
    # AI-THINKS:
    # This decorator is commented out with a TODO. It seems the original
    # developer was trying to log function calls but encountered an issue
    # where only the wrapper name was being logged. A better implementation
    # would use `functools.wraps` to preserve the original function metadata.
    def wrapper(*args, **kwargs):
        # TODO: disabled to see why only 'wrapper' name gets logged
        #logger.info(f"{func.__name__} called with {len(args)} args ")
        result = func(*args, **kwargs)
        return result
    return wrapper

import time

def timeit(func):
    """
    A decorator to time a function's execution and print the duration.
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{args[0]} -> {func.__name__} \t=\t {(end_time - start_time)*1000:.1f} ms")
        return result
    return wrapper