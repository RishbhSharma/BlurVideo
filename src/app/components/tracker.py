import numpy as np
import torch
from random import randint

from torch import Tensor

from app.utilities.logger import logger

class Tracker:
    """
    Tracker class for tracking objects (e.g., faces) across video frames.

    Attributes:
        id (int): Unique identifier for the tracker.
        confidence (float): Confidence score for the tracker (1.0 = high confidence).
        bbox (Tensor): Last known state/measurement (e.g., bounding box coordinates).
        color (tuple): Random color assigned to the tracker for visualization.
        variance (Tensor): Variance used for prediction (simple motion model).
    """

    def __init__(self, t_id, detection):
        """
        Initialize a new Tracker instance.

        Args:
            t_id (int): Unique tracker ID.
            bbox (Tensor): Initial state (e.g., bounding box as [x1, y1, x2, y2]).
        """
        self.id = t_id
        self.confidence = 1.0
        self.bbox = detection.bbox
        self.detection = detection
        # Assign a random color for visualization
        self.color = "#{:06x}".format(randint(0, 0xFFFFFF))

        # Use GPU if available, else CPU
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        self.variance = torch.Tensor([1.0,1.0,1.0,1.0], device=device)

    def update(self, detection):
        bbox = detection.bbox
        self.detection = detection
        logger.debug(f"Updating tracker ID:{self.id} with {bbox}")
        try:
            assert type(bbox) == Tensor
        except AssertionError:
            logger.debug(f"'{type(bbox)}' object used to update Tracker #{self.id}, "
                         f"converting to 'ndarray'")
            try:
                bbox = np.array(bbox)
            except TypeError:
                # If measurement is a tensor on GPU, move to CPU and convert
                logger.exception("Tracker.update(bbox) given a GPU tensor, converting to CPU tensor...")
                bbox = np.array(bbox.cpu())
        # Update variance (simple model: ratio of new to previous measurement)
        self.variance = bbox / (self.bbox + 1)
        self.confidence = 1.0  # Reset confidence on update
        self.bbox = bbox

    def predict(self):
        """
        Predict the next state based on the last measurement and variance.

        Returns:
            Tensor: Predicted state.
        """
        prediction = self.bbox * self.variance
        logger.debug(f"Prediction for tracker ID: {self.id} = {prediction}")
        return prediction

    def get_xyxy_as_int(self, min_confidence, integer=False):
        """
        Get the bounding box coordinates as a list.

        Args:
            min_confidence (float): Minimum confidence threshold to use last measurement.
            integer (bool): If True, return coordinates as integers.

        Returns:
            list: [x1, y1, x2, y2] coordinates (int or float).
        """
        if self.confidence > min_confidence:
            x1, y1, x2, y2 = self.bbox
        else:
            x1, y1, x2, y2 = self.predict()

        if integer:
            return [int(x1), int(x2), int(y1), int(y2)]
        else:
            return [x1, y1, x2, y2]

    def __repr__(self):
        """
        String representation of the Tracker.

        Returns:
            str: Tracker summary.
        """
        return f"Tracker <ID: {self.id}, Conf: {self.confidence}, Label: {self.detection.label}>"