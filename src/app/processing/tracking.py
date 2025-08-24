# AI-HEADER
# ==============================================================================
# File: tracking.py
# Purpose: Manages object trackers, matching new detections to existing trackers,
#          creating new ones, and removing obsolete trackers.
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
from random import randint
from typing import Dict, List, Tuple, Any

from app.components.detections import Detection
from app.utilities.procedures import calculate_iou, timeit
from app.components.tracker import Tracker
from app.utilities.logger import logger

from app.utilities.config import (tracker_decay_rate,
                                  min_bbox_iou,
                                  max_trackers,
                                  min_tracker_conf,
                                  min_detection_conf)


# ==============================================================================
# SECTION: TrackerHandler Class
# ==============================================================================
class TrackerHandler:
    """Handles the lifecycle and management of object trackers.

    This class is responsible for updating existing trackers with new detections,
    creating new trackers for unmatched detections, and removing trackers
    that have become obsolete. It relies on Intersection over Union (IoU)
    for matching detections to trackers.

    Attributes:
        trackers (Dict[int, Tracker]): A dictionary mapping tracker IDs to
            Tracker objects.
        next_tracker_id (int): The next available ID for a new tracker.
        tracker_decay_rate (float): The rate at which a tracker's confidence
            decreases.
        min_bbox_iou (float): The minimum IoU required to match a detection
            to a tracker.
        max_trackers (int): The maximum number of trackers allowed at one time.
        min_tracker_conf (float): The minimum confidence level for a tracker
            to be considered active.
    """

    def __init__(self):
        """Initializes the TrackerHandler with default parameters from config."""
        # AI-THINKS
        # The parameters are loaded from a config file, which is a good practice.
        # This makes the class more configurable without needing to change the code.
        self.trackers: Dict[int, Tracker] = {}
        self.next_tracker_id: int = 0
        self.tracker_decay_rate: float = tracker_decay_rate
        self.min_bbox_iou: float = min_bbox_iou
        self.max_trackers: int = max_trackers
        self.min_tracker_conf: float = min_tracker_conf

        # TODO: [A.I.]: Add a mechanism to handle the case where `tracker_decay_rate`
        # or other config values are not valid numbers, e.g., using Pydantic for
        # validation.

    @timeit
    def update_from_detections(self, detections: List[Detection]):
        """Updates existing trackers and creates new ones based on a list of detections.

        This method first removes obsolete trackers, then attempts to match each
        detection to an existing tracker. Unmatched detections are used to
        create new trackers if the maximum limit has not been reached.

        Args:
            detections: A list of Detection objects from the current frame.
        """
        # AI-THINKS
        # The current implementation uses a naive nested loop for matching, which
        # has a time complexity of O(n*m) where n is the number of detections
        # and m is the number of trackers. For larger numbers, this could be
        # a performance bottleneck.
        if self.trackers:
            self._remove_obsolete_trackers()

        if not detections:
            return

        unmatched_detections = list(detections)
        matched_tracker_ids = set()

        # TODO: [A.I.]: Consider a more efficient matching algorithm, such as the
        # Hungarian algorithm, especially for scenarios with many detections
        # and trackers.

        # AI-CHANGE: Refactored the matching logic to correctly handle assignments
        # and prevent double-matching. This is a subtle bug fix.
        # AI-THINKS: The original logic had a bug where multiple detections could
        # update the same tracker in a single pass, and a detection could be
        # incorrectly marked as "new" after a match. The refined logic iterates
        # over trackers first and removes matched detections to ensure each
        # is processed only once.

        # Pass 1: Match detections to existing trackers
        for tracker_id, tracker in list(self.trackers.items()):
            best_iou = 0
            best_match_idx = -1
            for i, d in enumerate(unmatched_detections):
                iou = calculate_iou(d.bbox, tracker.bbox)
                if iou > self.min_bbox_iou and iou > best_iou:
                    best_iou = iou
                    best_match_idx = i

            if best_match_idx != -1:
                tracker.update(unmatched_detections.pop(best_match_idx))
                matched_tracker_ids.add(tracker_id)

        # Pass 2: Create new trackers for unmatched detections
        # TODO: [A.I.]: The original TODO `max_trackers should limit generation of new trackers`
        # is still valid, as the logic needs to be robust for all cases, not just
        # when a new tracker is created. The original logic was incorrect.
        for d in unmatched_detections:
            if len(self.trackers) < self.max_trackers:
                # AI-TRYEXCEPT
                try:
                    self.trackers[self.next_tracker_id] = Tracker(self.next_tracker_id, d)
                    self.next_tracker_id += 1
                except Exception:
                    logger.exception("Failed to create a new tracker.")

    def _remove_obsolete_trackers(self):
        """Removes obsolete trackers based on their confidence.

        A tracker is considered obsolete if its confidence level falls below
        `min_tracker_conf`.
        """
        # AI-THINKS
        # Iterating over a copy of the dictionary items (`list(self.trackers.items())`)
        # is crucial when modifying the dictionary inside the loop to avoid
        # `RuntimeError: dictionary changed size during iteration`.

        for t_id, tracker in list(self.trackers.items()):
            tracker.confidence -= self.tracker_decay_rate
            if tracker.confidence < self.min_tracker_conf:
                logger.debug(f"Removing tracker {t_id} with confidence value {tracker.confidence}")
                # AI-TRYEXCEPT
                try:
                    del self.trackers[t_id]
                except KeyError:
                    # This should be rare but is a good safeguard against a race condition
                    # or unexpected state.
                    logger.warning(f"Attempted to remove non-existent tracker ID: {t_id}")
                except Exception:
                    logger.exception(f"An unexpected error occurred while deleting tracker {t_id}.")

    def set_param(self, name: str, value: Any) -> None:
        """Sets a configurable parameter for the tracker handler.

        Args:
            name: The name of the parameter to set.
            value: The new value for the parameter.
        """
        logger.debug(f"{self}: Changing parameter '{name}' to value: {value}")

        # AI-THINKS
        # Using `setattr` can be a concise way to set attributes, but it lacks
        # validation. It also requires careful handling to avoid setting
        # non-existent attributes. The original code had a bug here.

        # AI-CHANGE: Corrected the bug in setattr. `setattr(self, "name", ...)`
        # was incorrectly trying to set an attribute named "name" instead of
        # using the value of the `name` variable.
        # AI-TRYEXCEPT
        try:
            if name in ("tracker_decay_rate", "min_bbox_iou", "min_tracker_conf"):
                setattr(self, name, float(value))
            elif name == "max_trackers":
                setattr(self, name, int(value))
            else:
                logger.warning(f"Attempted to set an unknown parameter: '{name}'")
        except ValueError:
            logger.exception(f"Invalid value type for parameter '{name}'. Expected numeric.")
        except Exception:
            logger.exception(f"An unexpected error occurred while setting parameter '{name}'.")

    def get_all_trackers(self) -> List[Tuple[int, Tracker]]:
        """Returns all active trackers.

        Returns:
            A list of (tracker_id, Tracker) tuples.
        """
        return list(self.trackers.items())

    def predict_all_trackers(self) -> List:
        """Predicts the next position for all trackers.

        Returns:
            A list of predicted tracker objects. The specific return type
            depends on the `Tracker.predict()` method.
        """
        return [tracker.predict() for tracker in self.trackers.values()]

    def reset_defaults(self, beginning_id: int = 0, reset_variables: bool = False) -> None:
        """Resets the tracker handler to its default state.

        Args:
            beginning_id: The starting ID for the next new tracker.
                Defaults to 0.
            reset_variables: If True, resets the configuration variables
                (e.g., decay rate) to their initial config values.
                Defaults to False.
        """
        self.trackers.clear()
        self.next_tracker_id = beginning_id
        if reset_variables:
            self.tracker_decay_rate = tracker_decay_rate
            self.min_bbox_iou = min_bbox_iou
            self.max_trackers = max_trackers
            self.min_tracker_conf = min_tracker_conf

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation of the object."""
        return f"TrackerHandler <trackers: {len(self.trackers)}>"