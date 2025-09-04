# AI-HEADER
# ==============================================================================
# File: application_manager.py
# Purpose: Manages multiple video processing sessions, allowing the UI to switch
#          between them and retain state.
#
# Annotated by AI on: 2025-08-25
#
# Tagging Scheme:
#   AI-HEADER: Top-of-file header for AI-annotated files.
#   AI-THINKS: Explanatory notes about code blocks.
#   TODO: [A.I.]: Actionable items for future improvements or issues.
#   AI-TRYEXCEPT: Newly added or refined try/except blocks.
#   AI-CHANGE: Non-trivial code edits (bug fixes, safety guards, etc.).
# ==============================================================================

"""A central manager for handling multiple video processing sessions.

This module defines the ApplicationManager class, which holds a collection
of VideoProcessor instances, one for each opened video. This allows the
application to manage the state and parameters for each video session
independently.
"""
from tkinter import messagebox
from typing import Dict, Optional, Any
from dataclasses import dataclass, field

from src.app.processing.video_processor import VideoProcessor
from src.app.utilities.logger import logger
#import app.utilities.config as Config


@dataclass
class Session:
    """A container for a single video processing session,
    holding its VideoProcessor and current UI parameter values.
    """
    video_path: str
    video_processor: VideoProcessor
    # Stores the current state of UI parameters for this session
    config_params: Dict = field(default_factory=dict)

    def update_config_from_processor(self):
        """Updates the session's config params from the VideoProcessor's current state."""
        self.config_params = self.video_processor.get_current_params()


class ApplicationManager:
    """
    Manages multiple video processing sessions, allowing
    the UI to switch between them and retain state.
    """

    def __init__(self):
        self.sessions: Dict[str, Session] = {}
        self.current_session: Optional[Session] = None
        logger.info("Application Manager initialized.")

    def add_video_session(self, video_path: str, detection_model_name: str, config: dict) -> bool:
        """Adds a new video session and makes it the current one."""
        if video_path in self.sessions:
            logger.info(f"Session for {video_path} already exists. Switching to it.")
            self.current_session = self.sessions[video_path]
            return True

        logger.info(f"Creating a new session for {video_path}.")
        try:
            processor = VideoProcessor(detection_model_name=detection_model_name)
            if not processor.open_video(video_path):
                return False

            new_session = Session(video_path=video_path, video_processor=processor)
            self.sessions[video_path] = new_session
            self.current_session = new_session

            # Initialize config params from the VideoProcessor
            self.current_session.update_config_from_processor()

            return True
        except FileNotFoundError:
            messagebox.showerror("Error", f"File not found: {video_path}")
            logger.exception(f"File not found: {video_path}")
            return False
        except Exception as e:
            messagebox.showerror(f"Error creating session for {video_path}", str(e))
            logger.error(f"Error creating session for {video_path}: {e}")
            return False

    def get_current_processor(self) -> Optional[VideoProcessor]:
        """Returns the VideoProcessor for the current active session."""
        if self.current_session:
            return self.current_session.video_processor
        return None

    def get_current_params(self) -> Dict[str, Any]:
        """Returns the current UI parameters for the active session."""
        if self.current_session:
            return self.current_session.config_params
        return {}

    def set_param(self, name: str, value: Any):
        """Updates a parameter on the current session and its VideoProcessor."""
        logger.debug(f"{self}: Changing parameter '{name}' to value = {value}")
        if self.current_session:
            # Pass the command to the active VideoProcessor
            self.current_session.video_processor.set_param(name, value)
            # Update the saved state of the session after the processor confirms
            self.current_session.update_config_from_processor()

    def get_all_session_paths(self) -> list[str]:
        """Returns a list of all video paths in the manager."""
        return list(self.sessions.keys())

    def switch_session(self, video_path: str) -> bool:
        """Switches the current active session to a different video."""
        if video_path in self.sessions:
            self.current_session = self.sessions[video_path]
            return True
        return False

    def release(self):
        """Releases resources for all managed sessions."""
        for session in self.sessions.values():
            session.video_processor.release()
