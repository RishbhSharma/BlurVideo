# AI-HEADER
# ==============================================================================
# File: user_interface.py
# Purpose: Provides a graphical user interface (GUI) for the Privacy Tool,
#          allowing users to interact with video processing and object tracking.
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

"""A Tkinter-based user interface for the Privacy Tool.

This module defines the main application window and its components, including
the video canvas, playback controls, and configuration sliders. It manages the
interaction between the user, the `VideoProcessor` backend, and the display
of processed video frames and data.

The UI class handles all front-end logic, delegating video and frame
processing to the `VideoProcessor` and `FrameProcessor` classes.
"""

import tkinter as tk
from tkinter.ttk import Frame

from src.app.components.application_manager import ApplicationManager
from src.app.ui.ui_builder import UIElements, UIBuilder
from src.app.utilities.config import available_models, APP_TITLE
from src.app.utilities.logger import logger


# AI-CHANGE:
# The constants below were originally defined in the file. They have been moved
# to `app.utilities.config` to centralize configuration, which is a better
# practice for maintainability. The imports now reflect this change.
# APP_TITLE = "Privacy Tool"
# MIN_TARGET_H = 320
# MAX_TARGET_H = 960


# ==============================================================================
# SECTION: Main Application Class
# ==============================================================================
class UI(Frame):
    """The main application class for the Privacy Tool user interface.

    This class initializes and manages the Tkinter GUI, handling all user
    interactions, displaying video frames, and delegating video processing tasks
    to a `VideoProcessor` instance.

    Attributes:
        app_manager (VideoProcessor): The backend video processor.
        root (tk.Tk): The main Tkinter window.
    Public Attributes (via Tk variables):
        speed_var (tk.DoubleVar): Playback speed.
        target_h_var (tk.IntVar): Target height for the video display.
        blur_var (tk.DoubleVar): Blur level.
        model_var (tk.StringVar): Currently selected detection model.
        track_var (tk.BooleanVar): Flag to enable/disable tracking.
        show_overlays_var (tk.BooleanVar): Flag to show/hide bounding box overlays.
        min_detection_conf_var (tk.DoubleVar): Minimum confidence for a detection.
        min_bbox_iou_var (tk.DoubleVar): Minimum Intersection over Union for a
            detection to be associated with a tracker.
        max_trackers_var (tk.IntVar): Maximum number of active trackers.
        min_tracker_conf_var (tk.DoubleVar): Minimum confidence for a tracker to
            remain active.
        tracker_decay_rate_var (tk.DoubleVar): Rate at which tracker confidence
            decays.
    """

    def __init__(self):
        """Initializes the UI class and its components."""
        # AI-THINKS:
        # The VideoProcessor is initialized here with the first available model.
        # This couples the UI to the `available_models` list in the config.
        # It's a reasonable default, but a user could potentially want to
        # load a video first and then choose the model. This design makes
        # the model selection a real-time parameter change

        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        super().__init__(self.root, padding=6)
        self.app_manager = ApplicationManager(main_frame=self.root)


        # NEW: Build UI using the extracted UIBuilder
        self._ui_builder = UIBuilder(root = self.root,
                                     variables=self.app_manager.ui_vars,
                                     available_models=available_models,
                                     callbacks=self.app_manager.callbacks
        )
        # Menu
        self._ui_builder.build()
        # Main UI layout construction (top panel, left/middle/right, bottom merged, bottom-right)
        elements: UIElements = self._ui_builder.build_main_ui(main_frame=self)
        self.app_manager.update_from_elements(elements=elements)

        self._bind_keys()

    def _bind_keys(self):
        """Binds keyboard shortcuts to UI functions."""
        self.root.bind("<space>", lambda e: self.app_manager.on_play_pause())
        self.root.bind("<Right>", lambda e: self.app_manager.on_step_forward())
        self.root.bind("<Left>", lambda e: self.app_manager.on_step_back())
        self.root.bind("<o>", lambda e: self.app_manager.on_open())


    # Public entrypoint
    def run(self):
        """Starts the main Tkinter event loop."""
        try:
            self.root.minsize(900, 600)
            self.root.mainloop()
        except KeyboardInterrupt:
            # TODO: add a messagebox here
            logger.info("User exited via KeyboardInterrupt.")
            exit(0)
        except Exception:
            logger.exception("An unhandled error occurred in the main application loop.")

    def __repr__(self) -> str:
        """Provides a developer-friendly string representation of the object."""
        return "UI"