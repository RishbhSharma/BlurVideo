# config.py
import cv2

APP_TITLE = "Privacy Tool"
MIN_TARGET_H = 320
MAX_TARGET_H = 960

video_path = '/home/rishbh/Videos/People-Detection/people-detection.mp4'
output_file = '/home/rishbh/Videos/Output.mp4'

available_models = (
    "YOLOv8n",
    "YOLOv8s",
    "YOLOv8m",
    "YOLOv8l",
    "YOLOv8x",
    "YOLOv9t",
    "YOLOv9s",
    "YOLOv9m",
    "YOLOv9c",
    "YOLOv9e",
    "YOLOv10n",
    "YOLOv10s",
    "YOLOv10m",
    "YOLOv10b",
    "YOLOv10l",
    "YOLOv10x",
    "YOLO11s",
    "YOLO11m",
    "YOLO11l",
    "YOLO11x",
    "Torch FCOS_ResNet50_FPN",
    "Torch FasterRCNN_MobileNet_V3_Large_320_FPN",
    "Torch FasterRCNN_MobileNet_V3_Large_FPN",
    "Torch FasterRCNN_ResNet50_FPN_V2",
    "Torch FasterRCNN_ResNet50_FPN",
    "Torch RetinaNet_ResNet50_FPN_V2",
    "Torch RetinaNet_ResNet50_FPN",
    "Torch SSD300_VGG16",
    "Torch SSDLite320_MobileNet_V3_Large"
)

# Variables used in VideoProcessor
min_detection_conf = 0.25

#   Intersection over union for two bounding boxes
#   I = area of Intersection
#   U = area of Union
#   IOU = I/O
#
#   value of 1 indicates I = U i.e. the boxes are completely identical
#   value of 0.9 indicates the boxes overlap quite-alot
#   value of 0.5 indicates 2 * I = U    i.e. the boxes are close and overlap
#   value of 0.2 indicates a large union but small intersection (very little overlapping)
#   value of 0.0 indicates no overlapping at all
min_bbox_iou = 0.25

#   Tracker confidence threshold
#   The tracker for a detection has confidence = 1.0
#   If associated detection isn't detected in the next frame then,
#   it's confidence begins to decrease by a few points with each frame
#   After the confidence dips below the threshold,
#   the tracker is removed from the list

min_tracker_conf = 0.6

# TODO: replace with tracker persistance in seconds,
#   for decrement of 0.2 , threshold of 0.6,
#   0.4 decrease is required i.e.,
#   0.4 / 0.2 decrease = 2 frames
#   since 1 sec = 60 frames
#   1 frame = 1/60 sec and
#   2 frames = 1/30 sec,
#   therefore,
#   20 frames = 1/3 sec
#   which means,
#   1/3 sec will use 20 frames
#   0.4 decrease in 20 frames
#   = 0.4 / 20
#   = 0.02
tracker_decay_rate = 0.05

#   kernel for Gaussian Blur
#   Is a tuple of two odd integers
#   Higher values indicate stronger blur
blur_kernel = (125, 125)

#   Number of trackers (maximum)
#   should at least be equal to,
#   the number of people in a frame.
max_trackers = 30

mtcnn_min_size = 5

# FONT
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.5
thickness = 1
line_type = cv2.LINE_AA