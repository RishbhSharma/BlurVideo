# AI-HEADER
# ==============================================================================
# File: models.py
# Purpose: This module defines an abstract base class for object detection
#          models and provides concrete implementations for various models,
#          including YOLO and several TorchVision models. It also includes a
#          factory function to load the correct model instance based on a
#          given name.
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
from abc import ABC, abstractmethod
from typing import List, Optional, Any

import torch
from torchvision.transforms import functional
import logging

from app.components.detections import Detection
from app.utilities.logger import logger

# AI-CHANGE: Using standard logging for consistency.
logger = logging.getLogger(__name__)


# ==============================================================================
# SECTION: Abstract Base Model
# ==============================================================================
class BaseModel(ABC):
    """
    Abstract base class for all object detection models.

    All concrete model classes must inherit from this and implement the
    `detect_faces` method, ensuring a consistent interface for the
    `FrameProcessor`.
    """

    @abstractmethod
    def detect_faces(self, frame: np.ndarray, chosen_labels: Optional[List[str]] = None) -> List[Detection]:
        """
        Abstract method to be implemented by all subclasses.

        Args:
            frame: The input video frame as a NumPy array.
            chosen_labels: A list of labels to filter detections by.

        Returns:
            A list of `Detection` objects.
        """
        pass


# ==============================================================================
# SECTION: Concrete Model Implementations
# ==============================================================================
class YOLOModel(BaseModel):
    """A concrete class that wraps the YOLO model for object detection."""

    def __init__(self, model_path: str):
        """Initializes the YOLOModel by loading the model from a file.

        Args:
            model_path: The file path to the YOLO model weights.
        """
        # AI-THINKS
        # The import of `ultralytics` is placed inside the `__init__` method
        # to ensure it's only loaded when a YOLO model is explicitly requested.
        # This prevents unnecessary dependencies from being imported.
        from ultralytics import YOLO
        logger.info(f"Loading Ultralytics YOLO Model {model_path}...")
        # AI-TRYEXCEPT
        try:
            self.model = YOLO(model_path)
            logger.info("Model loaded successfully.")
        except Exception:
            # TODO: [A.I.]: This should be a more specific exception for model loading failures.
            logger.exception(f"Failed to load YOLO model from {model_path}.")
            self.model = None

    def detect_faces(self, frame: np.ndarray, chosen_labels: Optional[List[str]] = None) -> List[Detection]:
        """
        Detects objects in a given frame and returns a list of Detection objects.

        Args:
            frame: The input video frame as a NumPy array.
            chosen_labels: An optional list of labels to filter detections by.

        Returns:
            A list of `Detection` objects.
        """
        if self.model is None:
            logger.error("YOLO model is not loaded. Skipping detection.")
            return []

        # AI-TRYEXCEPT
        try:
            results = self.model(frame, verbose=False)
        except Exception:
            logger.exception("An error occurred during YOLO model inference.")
            return []

        detections: List[Detection] = []
        labels: dict = results[0].names

        # AI-THINKS
        # The code iterates through the results to extract bounding boxes,
        # confidence scores, and labels, then filters by `chosen_labels`.
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # AI-TRYEXCEPT
                try:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = labels[cls]
                except Exception:
                    logger.exception("Failed to parse box data from YOLO results.")
                    continue

                if not chosen_labels or label in chosen_labels:
                    detections.append(Detection(bbox=(x1, y1, x2, y2), confidence=confidence, label=label))

        return detections


class TorchModel(BaseModel):
    """An abstract base class for all TorchVision-based object detection models."""

    def __init__(self):
        """Initializes common attributes for Torch models."""
        self.labels: Optional[List[str]] = None
        self.model: Optional[torch.nn.Module] = None

    def _load_model(self, torch_model: Any, model_weights: Any):
        """
        Loads the model and its weights, and sets up the labels.

        Args:
            torch_model: The TorchVision model class.
            model_weights: The weights to be applied to the model.

        Returns:
            A tuple containing the list of labels and the loaded model.
        """
        # AI-THINKS
        # This method centralizes the logic for loading TorchVision models,
        # which reduces code duplication in the subclasses.
        # AI-TRYEXCEPT
        try:
            labels: list = model_weights.meta['categories']
            model = torch_model(weights=model_weights)
            model.eval()
            return labels, model
        except Exception:
            logger.exception("Failed to load a TorchVision model.")
            # TODO: [A.I.]: Return specific exceptions instead of a generic one.
            raise

    def detect_faces(self, frame: np.ndarray, chosen_labels: Optional[List[str]] = None) -> List[Detection]:
        """
        Detects objects in a given frame using a TorchVision model.

        Args:
            frame: The input video frame as a NumPy array.
            chosen_labels: An optional list of labels to filter detections by.

        Returns:
            A list of `Detection` objects.
        """
        detections: List[Detection] = []
        if self.model is None or self.labels is None:
            logger.error("Torch model not loaded. Skipping detection.")
            return []

        # AI-TRYEXCEPT
        try:
            img_tensor = functional.to_tensor(frame)
        except TypeError:
            # AI-CHANGE: The original logic had `if not frame and type(frame) == list:`
            # and `exit(-1)`. This is not good practice. A better approach is to
            # log the error and return an empty list to allow the application
            # to continue gracefully.
            logger.error("Type mismatch: Frame is not a valid image format.")
            return []
        except Exception:
            logger.exception("An unexpected error occurred during frame-to-tensor conversion.")
            return []

        # Run the model
        # AI-THINKS
        # `torch.no_grad()` is used here to disable gradient calculation,
        # which is crucial for inference to improve performance and reduce memory usage.
        with torch.no_grad():
            results = self.model([img_tensor, ])
            results = results[0]

        num_boxes = len(results['boxes'])

        for i in range(num_boxes):
            # AI-TRYEXCEPT
            try:
                bbox = results['boxes'][i]
                confidence = results['scores'][i]
                label_index = results['labels'][i]
                label = self.labels[label_index]
            except Exception:
                logger.exception("Failed to parse box data from TorchVision results.")
                continue

            detection = Detection(bbox=bbox, confidence=float(confidence), label=label)
            if not chosen_labels or label in chosen_labels:
                detections.append(detection)

        return detections


# ==============================================================================
# SUBSECTION: Concrete TorchVision Model Classes
# ==============================================================================
# AI-THINKS
# Each of these classes inherits from `TorchModel` and specializes it by
# providing the correct model and weights for the `_load_model` method.
class FCOS_ResNet50_FPN(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info("Loading Torch FCOS ResNet50 FPN Model...")
        from torchvision.models.detection import fcos_resnet50_fpn, FCOS_ResNet50_FPN_Weights
        self.labels, self.model = self._load_model(fcos_resnet50_fpn,
                                                   FCOS_ResNet50_FPN_Weights.DEFAULT)


class FasterRCNN_MobileNet_V3_Large_320_FPN(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info(f"Loading Torch Faster R-CNN Model...")
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
        self.labels, self.model = self._load_model(fasterrcnn_resnet50_fpn,
                                                   FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)


class FasterRCNN_MobileNet_V3_Large_FPN(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info(f"Loading Torch Faster R-CNN Model...")
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
        self.labels, self.model = self._load_model(fasterrcnn_resnet50_fpn,
                                                   FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)


class FasterRCNN_ResNet50_FPN(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info(f"Loading Torch Faster R-CNN Model...")
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
        self.labels, self.model = self._load_model(fasterrcnn_resnet50_fpn,
                                                   FasterRCNN_ResNet50_FPN_Weights.DEFAULT)


class FasterRCNN_ResNet50_FPN_V2(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info(f"Loading Torch Faster R-CNN Model...")
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_V2_Weights
        self.labels, self.model = self._load_model(fasterrcnn_resnet50_fpn,
                                                   FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)


class RetinaNet_ResNet50_FPN(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info("Loading Torch RetinaNet Model...")
        from torchvision.models.detection import retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights
        self.labels, self.model = self._load_model(retinanet_resnet50_fpn,
                                                   RetinaNet_ResNet50_FPN_Weights.DEFAULT)


class RetinaNet_ResNet50_FPN_V2(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info("Loading Torch RetinaNet v2 Model...")
        from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
        self.labels, self.model = self._load_model(retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT)


class SSD300_VGG16(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info("Loading Torch SSD-300 Model...")
        from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
        self.labels, self.model = self._load_model(ssd300_vgg16, SSD300_VGG16_Weights.DEFAULT)


class SSDLite320_MobileNet_V3_Large(TorchModel):
    def __init__(self):
        super().__init__()
        logger.info("Loading Torch SSD Lite Model...")
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        self.labels, self.model = self._load_model(ssdlite320_mobilenet_v3_large,
                                                  SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)


# ==============================================================================
# SECTION: Model Factory
# ==============================================================================
def model_loader(model_name: str) -> BaseModel:
    """
    A factory function to load the correct model instance.

    Args:
        model_name: The name of the model to load (e.g., 'yolo', 'FCOS_ResNet50_FPN').

    Returns:
        An instance of a class that inherits from `BaseModel`.

    Raises:
        ValueError: If an unknown model name is provided.
    """
    lc_model_name = model_name.lower()

    # AI-THINKS
    # This factory pattern is effective for decoupling model selection from
    # the rest of the application. It allows new models to be added simply
    # by adding a new `if` block here.
    # AI-TRYEXCEPT
    try:
        if "yolo" in lc_model_name:
            # The path to your model file inside the assets folder
            model_path = f"assets/models/{lc_model_name}.pt"
            return YOLOModel(model_path)

        if "torch" in lc_model_name:
            # TODO: [A.I.]: This nested if/elif structure can be replaced with a
            # dictionary mapping for better scalability and readability.
            # E.g., `model_map = {"fcos_resnet50_fpn": FCOS_ResNet50_FPN}`.
            if "fcos_resnet50_fpn" in lc_model_name:
                return FCOS_ResNet50_FPN()
            if "fasterrcnn_mobilenet_v3_large_320_fpn" in lc_model_name:
                return FasterRCNN_MobileNet_V3_Large_320_FPN()
            if "fasterrcnn_mobilenet_v3_large_fpn" in lc_model_name:
                return FasterRCNN_MobileNet_V3_Large_FPN()
            if "fasterrcnn_resnet50_fpn_v2" in lc_model_name:
                return FasterRCNN_ResNet50_FPN_V2()
            if "fasterrcnn_resnet50_fpn" in lc_model_name:
                return FasterRCNN_ResNet50_FPN()
            if "retinanet_resnet50_fpn_v2" in lc_model_name:
                return RetinaNet_ResNet50_FPN_V2()
            if "retinanet_resnet50_fpn" in lc_model_name:
                return RetinaNet_ResNet50_FPN()
            if "ssd300_vgg16" in lc_model_name:
                return SSD300_VGG16()
            if "ssdlite320_mobilenet_v3_large" in lc_model_name:
                return SSDLite320_MobileNet_V3_Large()
    except Exception:
        # Catch any exceptions that might occur during model instantiation or loading.
        logger.exception(f"An error occurred while trying to load model: {model_name}")
        # Re-raise the exception to indicate a failure
        raise

    raise ValueError(f"Unknown model name: {model_name}")