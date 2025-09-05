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


        playing (bool): Flag indicating if video playback is active.
        after_id (Optional[str]): The ID for the `tk.after` callback.
        fps (float): Frames per second of the current video.
        frame_count (int): Total number of frames in the current video.
        _tk_image (Optional[ImageTk.PhotoImage]): Keeps a reference to the
            current frame image to prevent it from being garbage collected.
        _last_scale (float): The last scaling factor used for rendering.


This module defines the ApplicationManager class, which holds a collection
of VideoProcessor instances, one for each opened video. This allows the
application to manage the state and parameters for each video session
independently.
"""
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import filedialog, messagebox
from typing import Dict, Optional, Any

import cv2
from PIL import Image, ImageTk

from src.app.processing.video_processor import VideoProcessor
from src.app.ui.ui_builder import UIVars, UICallbacks, UIElements
from src.app.utilities.config import available_models, MIN_TARGET_H, MAX_TARGET_H
from src.app.utilities.logger import logger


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

    def __init__(self, main_frame: tk.Tk) -> None:
        self.main_frame = main_frame
        # TODO: self.main_frame.protocol("WM_DELETE_WINDOW", self._on_close())
        self.sessions: Dict[str, Session] = {}
        self.current_session: Optional[Session] = None

        # Store references created by UIBuilder
        self.canvas = None
        self.status = None
        self.data_panel_tree = None
        self.bottom_wide_panel = None
        self.files_listbox = None

        logger.info("Application Manager initialized.")

        # ======================================================================
        # SECTION: Internal State Variables
        # ======================================================================

        self.playing: bool = False
        self.after_id: Optional[str] = None
        self.fps: float = 30.0
        self.frame_count: int = 0
        self._tk_image: Optional[ImageTk.PhotoImage] = None
        self._last_scale: float = 1.0
        self._video_paths = None
        self._video_session_config_vars = {}

        # ======================================================================
        # SECTION: Tkinter Variables for UI State
        # ======================================================================

        # Playback speed
        self.speed_var = tk.DoubleVar(value=1.0)

        # Target height
        self.target_h_var = tk.IntVar(value=480)
        self.blur_var = tk.DoubleVar(value=1.0)
        self.model_var = tk.StringVar(value=available_models[0])
        self.track_var = tk.BooleanVar(value=True)
        self.show_trackers_var = tk.BooleanVar(value=True)
        self.show_overlays_var = tk.BooleanVar(value=True)
        self.video_paths_var = tk.StringVar(value=None)

        # Tk variables for dynamic configuration
        self.min_detection_conf_var = tk.DoubleVar(value=0.25)
        self.min_bbox_iou_var = tk.DoubleVar(value=0.2)
        self.max_trackers_var = tk.IntVar(value=30)
        self.min_tracker_conf_var = tk.DoubleVar(value=0.6)
        self.tracker_decay_rate_var = tk.DoubleVar(value=0.05)

        # Config Variables which will be unique for each video
        # these are used for session management
        self.tk_var_names = (
            "speed_var",
            "target_h_var",
            "blur_var",
            "model_var",
            "track_var",
            "show_trackers_var",
            "show_overlays_var",
            "min_detection_conf_var",
            "min_bbox_iou_var",
            "max_trackers_var",
            "min_tracker_conf_var",
            "tracker_decay_rate_var",
        )

        # Build UI
        # Prepare variables and callbacks for the UI builder
        self.ui_vars = UIVars(
            speed_var=self.speed_var,
            target_h_var=self.target_h_var,
            blur_var=self.blur_var,
            model_var=self.model_var,
            track_var=self.track_var,
            show_trackers_var=self.show_trackers_var,
            show_overlays_var = self.show_overlays_var,
            min_detection_conf_var=self.min_detection_conf_var,
            min_bbox_iou_var=self.min_bbox_iou_var,
            max_trackers_var=self.max_trackers_var,
            min_tracker_conf_var=self.min_tracker_conf_var,
            tracker_decay_rate_var=self.tracker_decay_rate_var,
            video_paths_var=self.video_paths_var
        )
        # TODO: move the callbacks (and UI Vars) into app manager, get UICallBacks from ApplicationManager
        self.callbacks = UICallbacks(
            on_open=self.on_open,
            on_play=self.on_play,
            on_pause=self.on_pause,
            on_stop=self.on_stop,
            on_step_back=self.on_step_back,
            on_step_forward=self.on_step_forward,
            send_param=self._send_param,           # TODO: Extract controller logic later
            redraw_if_paused=self._redraw_if_paused,  # TODO: Extract controller logic later
            on_param_change=self._on_param_change,    # TODO: Extract controller logic later
            on_session_change=self.on_session_change,
        )

    def update_from_elements(self, elements: UIElements):
        # Store references created by UIBuilder
        self.canvas = elements.canvas
        self.status = elements.status_label
        self.data_panel_tree = elements.tree
        self.bottom_wide_panel = elements.bottom_wide_panel
        self.files_listbox = elements.files_listbox

    def add_video_session(self, video_path: str, detection_model_name: str, config=None) -> bool:
        """Adds a new video session and makes it the current one."""
        if config is None:
            config = {}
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

    # ==========================================================================
    # SECTION: Functionality
    # ==========================================================================

    def on_open(self) -> None:
        """Handles the 'Open' button action, prompting the user for a video file."""
        # Clear the Listbox before updating
        # Note: If we wish to append videos, we can consider not deleting listbox items
        self.files_listbox.delete(0, tk.END)

        self._video_paths = filedialog.askopenfilenames(
            title="Open MP4",
            filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")],
            initialdir="/home/rishbh/Videos/"
        )
        if not self._video_paths:
            return

        for path in self._video_paths:
            try:
                self.add_video_session(path,
                                       available_models[0])
            except Exception:
                messagebox.showerror("Error", f"Failed to open video file: {path}")
                logger.exception("An unexpected error occurred while opening the video.")
                return

            # Insert the path into the Listbox
            self.files_listbox.insert(tk.END, path)

        self._load_video_metadata(self._video_paths[0])

        # Show first frame paused
        self.on_stop()
        self._seek_to(0)

        try:
            frame = self.get_next_frame()
            if frame is not None:
                self._show_frame(frame)
                self._update_frame_data_panel()
            else:
                messagebox.showwarning("Warning", "Could not read first frame.")
                logger.warning("Could not read the first frame after opening the video.")
        except Exception:
            logger.exception("An error occurred while trying to read and display the first frame.")
            messagebox.showerror("Error", "Failed to load the first frame.")

    def on_play(self) -> None:
        """Starts video playback."""
        if self.playing:
            return
        self.playing = True
        self._schedule_next_frame()

    def on_pause(self) -> None:
        """Pauses video playback."""
        self.playing = False
        self._cancel_after()

    def on_play_pause(self) -> None:
        """Toggles video playback between play and pause."""
        if self.playing:
            self.on_pause()
        else:
            self.on_play()

    def on_stop(self) -> None:
        """Stops playback, rewinds to the first frame, and displays it."""
        self.playing = False
        self._cancel_after()
        # Rewind to first frame and display
        # AI-TRYEXCEPT:
        # Added try/except to handle potential errors during the stop/rewind process.
        try:
            self._seek_to(0)
            frame = self.get_next_frame()
            if frame is not None:
                self._show_frame(frame)
                self._update_frame_data_panel()
        except Exception:
            logger.exception("Something went wrong while trying to stop and rewind the video.")
            messagebox.showerror("Error", "Failed to stop video playback and rewind.")
            pass

    def on_step_forward(self) -> None:
        """Steps forward one frame. Pauses playback if it's currently playing."""
        self.on_pause()
        # AI-TRYEXCEPT:
        # Added try/except for stepping forward.
        try:
            self._update_display_and_ui()
        except Exception:
            logger.exception("An error occurred while stepping forward one frame.")
            messagebox.showerror("Error", "Failed to step forward.")

    def on_step_back(self) -> None:
        """Steps backward one frame. Pauses playback if it's currently playing."""
        self.on_pause()
        # AI-TRYEXCEPT:
        # Added try/except for stepping backward.
        try:
            idx = self._current_index()
            if idx is None:
                return
            prev_idx = max(idx - 2, 0)  # -2 because next read advances by 1
            self._seek_to(prev_idx)
            self._update_display_and_ui()
        except Exception:
            logger.exception("An error occurred while stepping back one frame.")
            messagebox.showerror("Error", "Failed to step back.")

    def on_session_change(self, event):
        # A. GET current video path and variables and store them into session
        self._save_current_session_data()

        # B. GET next video path and toggle session + load variables (if any)
        next_video_path = self._get_selected_video_path()

        if self.switch_session(next_video_path):
            self._load_video_metadata(next_video_path)
            try:
                video_config = self._video_session_config_vars[next_video_path]
                self._set_video_session_variables(video_config)
            except KeyError:
                logger.info(f"No video session variables configured for this video yet. Path: {next_video_path}")
                pass

            # Show first frame paused
            self.on_stop()
            self._seek_to(0)

            try:
                self._update_display_and_ui()
            except Exception:
                logger.exception("An error occurred while trying to read and display the first frame.")
                messagebox.showerror("Error", "Failed to load the first frame.")

    def _on_close(self) -> None:
        """Handles the window closing event, cleaning up resources."""
        self._cancel_after()
        # AI-TRYEXCEPT:
        # Wrapped the `release` method in a try/except block to ensure the
        # application can still close even if the video processor fails to release.
        try:
            self.get_current_processor().release()
        except Exception as e:
            logger.exception("Error occured while closing")
            pass
        self.main_frame.destroy()


    def _get_selected_video_path(self):
        index = self.files_listbox.curselection()[0]
        next_video_path = self.files_listbox.get(index)
        return next_video_path

    def _save_current_session_data(self):
        # TODO: Maybe @property decorated is suited for get_current_processor()
        current_video_path = self.get_current_processor().video_path
        current_session_config = self._get_video_session_variables()
        self._video_session_config_vars[current_video_path] = current_session_config

    def _update_display_and_ui(self):
        frame = self.get_next_frame()
        if frame is not None:
            self._show_frame(frame)
            self._update_frame_data_panel()
            self._update_status()
        else:
            messagebox.showwarning("Warning", "Could not read first frame.")
            logger.warning("Could not read the first frame after opening the video.")

    # ==========================================================================
    # SECTION: Playback Loop and Frame Handling
    # ==========================================================================

    def _schedule_next_frame(self) -> None:
        """Schedules the next frame to be processed based on the FPS and speed."""
        if not self.playing:
            return
        speed = max(self.speed_var.get(), 0.01)
        delay_ms = max(int(1000 / (self.fps * speed)), 1)
        self.after_id = self.main_frame.after(delay_ms, self._loop_step)

    def _loop_step(self) -> None:
        """Processes and displays the next frame in the playback loop."""
        if not self.playing:
            return
        # AI-TRYEXCEPT:
        # Wrapped the core loop logic in a try/except to gracefully handle
        # any unexpected errors during frame processing.
        try:
            frame = self.get_next_frame()
            if frame is None:
                # Loop or stop at end if your backend doesn’t loop; here we just stop
                self.on_pause()
                return
            self._show_frame(frame)
            self._update_frame_data_panel()
            self._update_status()
            self._schedule_next_frame()
        except Exception:
            logger.exception("An error occurred during the playback loop step.")
            self.on_pause()
            messagebox.showerror("Error", "Playback stopped due to an error.")

    # ==========================================================================
    # SECTION: Video Display and Overlays
    # ==========================================================================

    def _load_video_metadata(self, path):
        # AI-TRYEXCEPT:
        # Wrapped the `_get_info` call in a try-except to handle potential
        # failures in retrieving video metadata.
        try:
            info = self._get_info()
            self.fps = info.get("fps", 30.0) or 30.0
            self.frame_count = info.get("frame_count", 0) or 0
            self.status.config(
                text=f"{path.split('/')[-1]} | {self.frame_count} frames @ {self.fps:.2f} fps")
        except Exception:
            logger.exception("Could not retrieve video information.")
            self.status.config(text=f"{path.split('/')[-1]} | Info not available")
            self.fps = 30.0
            self.frame_count = 0

    def _show_frame(self, frame_bgr: Any) -> None:
        """Displays a frame on the canvas, resizing it and adding overlays.

        Args:
            frame_bgr: The BGR frame to be displayed, typically a NumPy array.
        """
        # AI-THINKS:
        # This function handles the core display logic, including resizing the
        # frame to a target height, converting the color space, and drawing
        # any overlays if enabled.
        # TODO: [A.I.]:
        # The `frame_bgr` parameter is typed as `Any`. A more precise type,
        # like `np.ndarray`, would be better for clarity and safety.
        h, w = frame_bgr.shape[:2]
        th = max(MIN_TARGET_H, min(MAX_TARGET_H, int(self.target_h_var.get())))
        scale = th / h
        self._last_scale = scale  # save for overlays
        resized = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        tk_img = ImageTk.PhotoImage(img)
        self._tk_image = tk_img

        self.canvas.config(width=img.width, height=img.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=tk_img)

        if self.show_overlays_var.get():
            self._draw_overlays(scale)

    def _draw_overlays(self, scale: float) -> None:
        """Draws bounding boxes and labels on the canvas based on frame data.

        Args:
            scale: The scaling factor applied to the video frame.
        """
        # AI-THINKS:
        # This function fetches data from the `VideoProcessor` and draws it
        # on the Tkinter canvas. It scales the bounding box coordinates
        # to match the resized video frame.
        # AI-TRYEXCEPT:
        # Wrapped the data fetching and drawing in a try/except to prevent
        # a single bad data point from crashing the overlay rendering.
        try:
            rows = self.get_current_processor().get_frame_data() or []
        except AttributeError:
            rows = []
            logger.exception("The get_frame_data method is not implemented on the VideoProcessor.")
        except Exception:
            rows = []
            logger.exception("An unexpected error occurred while fetching frame data for overlays.")

        for data_row in rows:
            bbox = data_row.get("bbox")
            if not bbox or len(bbox) != 4:
                # TODO: [A.I.]:
                # It's a good idea to add a log message here for malformed data.
                continue

            x1, y1, x2, y2 = [int(v * scale) for v in bbox]
            color = data_row.get("color")
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2)
            label = f'#{data_row.get("id", "")}:{data_row.get("label")}/{data_row.get("conf", 1.0):.2f}'
            self.canvas.create_text(x1 + 4, y1 + 12, anchor="nw", fill=color, text=label)

    def _update_frame_data_panel(self) -> None:
        """Updates the Treeview widget with the latest frame data."""
        rows = []
        # AI-TRYEXCEPT:
        # Wrapped the data fetching in a try/except to prevent the UI from
        # crashing if the backend method fails.
        try:
            rows = self.get_current_processor().get_frame_data() or []
        except AttributeError:
            rows = []
            logger.exception("The get_frame_data method is not implemented on the VideoProcessor.")
        except Exception:
            rows = []
            logger.exception("An unexpected error occurred while updating the data panel.")
        self.data_panel_tree.delete(*self.data_panel_tree.get_children())
        for det in rows:
            bbox = det.get("bbox")
            if bbox and len(bbox) == 4:
                bbox_str = f"({bbox[0]:.0f},{bbox[1]:.0f})-({bbox[2]:.0f},{bbox[3]:.0f})"
            else:
                bbox_str = ""
            self.data_panel_tree.insert("", "end", values=(
                det.get("id", ""),
                det.get("label", ""),
                f'{det.get("conf", 0.0):.2f}' if "conf" in det else "",
                bbox_str,
            ))

    # ==========================================================================
    # SECTION: Helper Methods for VideoProcessor Communication
    # ==========================================================================

    def _update_status(self) -> None:
        """Updates the status label with the current frame information."""
        idx = self._current_index()
        if idx is None:
            return
        self.status.config(text=f"frame {idx+1}/{self.frame_count} @ {self.fps:.2f} fps")

    def _seek_to(self, frame_idx: int) -> None:
        """Seeks the video stream to a specific frame index.

        Args:
            frame_idx: The index of the frame to seek to.
        """
        # AI-TRYEXCEPT:
        # Added a try/except block for the `seek_to` call, as it's an external
        # API call that could fail.
        try:
            self.get_current_processor().seek_to(int(frame_idx))
        except AttributeError:
            logger.warning("seek_to not implemented on application_interface")
        except Exception:
            logger.exception("An unexpected error occurred while seeking to a frame.")

    def _current_index(self) -> Optional[int]:
        """Gets the current frame index from the video processor.

        Returns:
            The current frame index, or None if an error occurs.
        """
        # AI-TRYEXCEPT:
        # Added try/except for a potentially failing method call.
        try:
            current_index = self.get_current_processor().get_current_index()
            # TODO: [A.I.]:
            # The return type of `get_current_index` is not explicitly defined.
            # Assuming it returns a float or int, we need to handle the conversion.
            # The current code assumes it returns a value that can be cast to int.
            return int(current_index)
        except Exception:
            logger.exception("Something went wrong while getting the current frame index.")
            return None

    def _get_info(self) -> Dict[str, Any]:
        """Gets video information (FPS, frame count) from the processor.

        Returns:
            A dictionary containing video information.
        """
        # AI-TRYEXCEPT:
        # Added try/except for the `get_info` call.
        try:
            return dict(self.get_current_processor().get_info())
        except Exception:
            logger.exception("Something went wrong while getting video info.")
            # Return a safe, default dictionary on failure.
            return {"fps": 30.0, "frame_count": 0}

    def _redraw_if_paused(self) -> None:
        """Redraws the current frame if playback is paused."""
        if not self.playing:
            # Redraw current frame at the new scale
            # AI-TRYEXCEPT:
            # Wrapped the redraw logic in a try/except block.
            try:
                idx = self._current_index()
                if idx is None:
                    return
                # TODO: [A.I.]:
                # The logic for `idx-1` is a bit fragile and relies on side effects
                # of the `get_next_processed_frame` call. This could be simplified.
                self._seek_to(max(idx - 1, 0))
                frame = self.get_next_frame()
                if frame is not None:
                    self._show_frame(frame)
                    self._update_frame_data_panel()
            except Exception:
                logger.exception("An error occurred while redrawing the frame.")

    def _send_param(self, name: str, value: Any) -> None:
        """Sends a parameter change to the video processor.

        Args:
            name: The name of the parameter.
            value: The new value of the parameter.
        """
        logger.debug(f"{self}: Changing parameter '{name}' to value = {value}")
        # AI-TRYEXCEPT:
        # Added try/except for the `set_param` call.
        try:
            self.set_param(name, value)
        except AttributeError:
            # This is expected if the method is not implemented.
            pass
        except Exception:
            logger.exception(f"An unexpected error occurred while setting parameter '{name}'.")

    def get_next_frame(self):
        return self.get_current_processor().get_next_processed_frame()

    def _on_param_change(self, name: str, value: Any) -> None:
        """Handles parameter changes from UI widgets.

        Args:
            name: The name of the parameter.
            value: The new value of the parameter.
        """
        # This method is called by the UI widgets (sliders, etc.)
        self._send_param(name, value)
        self._redraw_if_paused()

    def _cancel_after(self) -> None:
        """Safely cancels a scheduled `tk.after` event."""
        if self.after_id is not None:
            # AI-TRYEXCEPT:
            # Wrapped `after_cancel` in a try/except block as it can fail if
            # the ID is no longer valid.
            try:
                self.main_frame.after_cancel(self.after_id)
            except Exception:
                logger.exception("Something went wrong while trying to cancel a scheduled task.")
                pass
            self.after_id = None

    def _on_close(self) -> None:
        """Handles the window closing event, cleaning up resources."""
        self._cancel_after()
        # AI-TRYEXCEPT:
        # Wrapped the `release` method in a try/except block to ensure the
        # application can still close even if the video processor fails to release.
        try:
            self.get_current_processor().release()
        except Exception as e:
            logger.exception("Error occured while closing")
            pass
        self.main_frame.destroy()



    def _get_video_session_variables(self) -> Dict:
        """Correctly gets the values of all Tkinter variables."""
        result = {}
        for variable_name in self.tk_var_names:  # Assuming tk_var_names exists
            tk_var = getattr(self, variable_name)
            result[variable_name] = tk_var.get()
        return result

    def _set_video_session_variables(self, config_variables: Dict):
        """Correctly sets the values of all Tkinter variables."""
        for variable_name, value in config_variables.items():
            tk_var = getattr(self, variable_name)
            tk_var.set(value)
