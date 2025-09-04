#==============================================================================
# TITLE: UI Builder Module
#==============================================================================

from dataclasses import dataclass
from tkinter.ttk import Label
from typing import Any, Callable, List, Tuple, Union, Literal, Optional
import tkinter as tk
from tkinter import ttk

from src.app.utilities.config import MIN_TARGET_H, MAX_TARGET_H
from src.app.ui.tooltip import Tooltip
#==============================================================================
# TITLE: Data Classes for UI State, Callbacks, and Elements
#==============================================================================

@dataclass
class UIVars:
    """
    Container for Tkinter variables used by the UI for two-way data binding.
    """
    speed_var: tk.DoubleVar
    target_h_var: tk.IntVar
    blur_var: tk.DoubleVar
    model_var: tk.StringVar
    track_var: tk.BooleanVar
    show_trackers_var: tk.BooleanVar
    show_overlays_var: tk.BooleanVar
    min_detection_conf_var: tk.DoubleVar
    min_bbox_iou_var: tk.DoubleVar
    max_trackers_var: tk.IntVar
    min_tracker_conf_var: tk.DoubleVar
    tracker_decay_rate_var: tk.DoubleVar
    video_paths_var: tk.StringVar

@dataclass
class UICallbacks:
    """
    Container for UI callbacks (controller handlers) to decouple logic from view.
    """
    on_open: Callable[[], None]
    on_play: Callable[[], None]
    on_pause: Callable[[], None]
    on_stop: Callable[[], None]
    on_step_back: Callable[[], None]
    on_step_forward: Callable[[], None]
    send_param: Callable[[str, Any], None]
    redraw_if_paused: Callable[[], None]
    on_param_change: Callable[[str, Any], None]
    on_session_change: Callable[[Any], None]

@dataclass
class UIElements:
    """
    References to key UI widgets that external code may need to update.
    """
    canvas: tk.Canvas
    status_label: ttk.Label
    tree: ttk.Treeview
    bottom_wide_panel: ttk.Labelframe
    files_listbox: tk.Listbox

#==============================================================================
# TITLE: UI Builder Class
#==============================================================================

class UIBuilder:
    """
    UIBuilder assembles the application UI, keeping UI creation decoupled from
    business logic (SRP). Helpers reduce duplication (DRY) and ensure PEP 8
    compliance and readability.
    """

    # **************************************************************************
    # TITLE: Class-Level Constants (Styling and Layout)
    # **************************************************************************
    PAD_X: int = 5
    PAD_Y: int = 5
    SECTION_PAD_Y: Tuple[int, int] = (0, 6)
    SMALL_PAD_X: int = 2
    SMALL_PAD_Y: int = 2
    DARK_BG: str = "#222"
    LIGHT_BG: str = "#e0e0e0"

    # **************************************************************************
    # 
    # **************************************************************************
    def __init__(self, root: tk.Tk, variables: UIVars, available_models, callbacks:UICallbacks):
        self.root = root
        self.ui_vars = variables
        self.available_models = available_models
        self.callbacks = callbacks

    # **************************************************************************
    # TITLE: Public API - Menu and Main UI Construction
    # **************************************************************************
    def build_menu(self) -> None:
        """
        Build and attach the top menubar with standard menus and commands......
        """
        root: tk.Tk = self.root
        
        menubar = tk.Menu(root)
        root.config(menu=menubar)

        # Define menu specifications for DRY creation of menus and items.
        menu_specs = [
            ("File", [
                {"label": "📄 New", "command": None},
                {"label": "📂 Open", "command": None},
                {"label": "💾 Save", "command": None},
                {"separator": True},
                {"label": "🚪 Exit", "command": root.quit},
            ]),
            ("Edit", [
                {"label": "Preview Size", "command": None},
                {"label": "📋Copy", "command": None},
                {"label": "Paste", "command": None},
            ]),
            ("About", [
                {"label": "About", "command": None},
            ]),
            ("Help", [
                {"label": "Help Index", "command": None},
                {"label": "About...", "command": None},
            ]),
            ("More", [
                {"label": "Option 1", "command": None},
                {"label": "Option 2", "command": None},
            ]),
        ]

        for menu_name, items in menu_specs:
            self._add_menu(menubar, menu_name, items)

    def build_main_ui(
            self,
            main_frame: ttk.Frame
    ) -> UIElements:
        """
        Construct the main UI layout and return references to key widgets.
        """
        root:tk.Tk = self.root

        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # TITLE: Root Grid Configuration
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=0)
        root.rowconfigure(1, weight=1)

        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # TITLE: Top Panel (Transport Icons and Placeholder Content)
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        self._build_top_panel()

        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # TITLE: Main Frame Layout (3 columns: Left, Middle, Right)
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        main_frame.grid(row=1, column=0, sticky="nsew")
        main_frame.rowconfigure(0, weight=3)
        main_frame.rowconfigure(1, weight=1)
        main_frame.columnconfigure(0, weight=4)
        main_frame.columnconfigure(1, weight=1)
        main_frame.columnconfigure(2, weight=1)

        # Left area (video canvas + sub-panel)
        canvas = self._build_left_area(main_frame)

        # Middle and right panels
        status_label, tree = self._build_middle_panel(main_frame)
        self._build_right_panel(main_frame)

        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # TITLE: Bottom Panels (Merged and Right-Bottom)
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        files_listbox, merged_bottom = self._build_bottom_left_panel(main_frame)

        self._build_bottom_right_panel(main_frame)

        return UIElements(canvas=canvas,
                          status_label=status_label,
                          tree=tree,
                          bottom_wide_panel=merged_bottom,
                          files_listbox=files_listbox,
                          )

    def _build_bottom_right_panel(self, main_frame):
        right_bottom = ttk.LabelFrame(main_frame, text="Bottom-Right Panel")
        right_bottom.grid(row=1, column=2, sticky="nsew", padx=(6, 0))
        ttk.Label(
            right_bottom, text="Content for later use."
        ).pack(padx=self.PAD_X, pady=self.PAD_Y)

    def _build_bottom_left_panel(self, main_frame):
        merged_bottom = ttk.LabelFrame(main_frame, text="Merged Bottom Panel")
        merged_bottom.grid(
            row=1, column=0, columnspan=2, sticky="nsew", padx=(0, 6)
        )
        # TODO: Wire this files_listbox to the UI via Application Manager
        # TODO: On a second thought, set params of Video Processor via Application manager
        files_listbox = tk.Listbox(
            merged_bottom,
            listvariable=self.ui_vars.video_paths_var,
            height=6,
        )
        # Use grid for the Listbox to allow stretching
        files_listbox.grid(row=1, column=0, sticky="ew", padx=10, pady=10)
        files_listbox.bind("<<ListboxSelect>>", self.callbacks.on_session_change)
        # Configure the grid to allow the Listbox to stretch
        merged_bottom.columnconfigure(0, weight=1)  # Allow the Listbox to expand
        return files_listbox, merged_bottom

    # **************************************************************************
    # TITLE: Private Helpers - Top, Left, Middle, Right Panels
    # **************************************************************************

    # --------------------------------------------------------------------------
    # TITLE: Top Panel
    # --------------------------------------------------------------------------
    def _build_top_panel(self) -> None:
        """
        Build the top bar with quick action icons and an expandable area.
        """
        root:tk.Tk = self.root
        callbacks: UICallbacks = self.callbacks

        top_frame = ttk.Frame(root)
        top_frame.grid(
            row=0, column=0, sticky="ew", padx=self.PAD_X, pady=(self.PAD_Y, 0)
        )
        top_frame.columnconfigure(0, weight=0)
        top_frame.columnconfigure(1, weight=1)

        # Left: Icon actions
        icon_panel = ttk.Frame(top_frame)
        icon_panel.grid(row=0, column=0, sticky="w")

        ttk.Button(
            icon_panel, text="📂", command=callbacks.on_open
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            icon_panel, text="👁"
        ).pack(side="left", padx=(0, 6))  # Placeholder, no-op
        ttk.Button(
            icon_panel, text="▶", command=callbacks.on_play
        ).pack(side="left", padx=(0, 6))

        # Right: Additional content placeholder
        content_frame = ttk.Frame(top_frame)
        content_frame.grid(row=0, column=1, sticky="ew", padx=self.PAD_X)
        tk.Label(
            content_frame, text="Additional Content Area", bg=self.LIGHT_BG
        ).pack(fill="x", expand=True, padx=10, pady=self.PAD_Y)

    # --------------------------------------------------------------------------
    # TITLE: Left Panel (Video Canvas and Sub-Panel)
    # --------------------------------------------------------------------------
    def _build_left_area(self, parent: ttk.Frame) -> tk.Canvas:
        """
        Build the left area containing the main video canvas and a sub-panel.
        """
        left = ttk.Frame(parent)
        left.grid(
            row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 6)
        )
        left.rowconfigure(0, weight=5)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        canvas = tk.Canvas(left, bg=self.DARK_BG, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew", pady=(0, 6))

        video_sub_panel = ttk.LabelFrame(left, text="Video Sub-Panel")
        video_sub_panel.grid(row=1, column=0, sticky="nsew")
        # TODO: Add listbox here
        ttk.Label(
            video_sub_panel, text="Additional video-related content."
        ).pack(padx=self.PAD_X, pady=self.PAD_Y)

        return canvas

    # --------------------------------------------------------------------------
    # TITLE: Middle Panel (Transport, Playback, Config, Data)
    # --------------------------------------------------------------------------
    def _build_middle_panel(
            self,
            parent: ttk.Frame
    ) -> Tuple[ttk.Label, ttk.Treeview]:
        """
        Build the middle column with transport controls, playback/config panels,
        and a data tree showing frame annotations.
        """
        ui_vars: UIVars = self.ui_vars
        available_models: List[str] = self.available_models
        callbacks: UICallbacks = self.callbacks
        ui_vars: UIVars = self.ui_vars
        
        middle = ttk.Frame(parent)
        middle.grid(row=0, column=1, sticky="nsew")
        middle.columnconfigure(0, weight=1)

        # ......................................................................
        # TITLE: Transport Controls
        # ......................................................................
        transport = ttk.LabelFrame(middle, text="Transport")
        transport.grid(row=0, column=0, sticky="ew", pady=self.SECTION_PAD_Y)
        for i in range(7):
            transport.columnconfigure(i, weight=1)

        buttons = [
            {"text": "Open 🎬", "cmd": callbacks.on_open},
            {"text": "Play ▶️", "cmd": callbacks.on_play},
            {"text": "Pause ⏸️", "cmd": callbacks.on_pause},
            {"text": "Stop ⏹️", "cmd": callbacks.on_stop},
            {"text": "⏪", "cmd": callbacks.on_step_back},
            {"text": "⏩", "cmd": callbacks.on_step_forward},
        ]
        for idx, spec in enumerate(buttons):
            ttk.Button(
                transport, text=spec["text"], command=spec["cmd"]
            ).grid(row=0, column=idx, padx=self.SMALL_PAD_X, pady=self.SMALL_PAD_Y)

        status_label = ttk.Label(transport, text="No video")
        status_label.grid(
            row=1, column=0, columnspan=len(buttons), sticky="ew", padx=self.SMALL_PAD_X
        )

        # ......................................................................
        # TITLE: Playback Settings
        # ......................................................................
        playback = ttk.LabelFrame(middle, text="Playback")
        playback.grid(row=1, column=0, sticky="ew", pady=self.SECTION_PAD_Y)
        playback.columnconfigure(1, weight=1)

        self._add_labeled_scale_grid(
            parent=playback,
            label_text="Speed",
            from_=0.25,
            to=2.0,
            variable=ui_vars.speed_var,
            row=0,
            col_label=0,
            col_scale=1,
            command=None,
        )

        self._add_labeled_scale_grid(
            parent=playback,
            label_text="Target height",
            from_=MIN_TARGET_H,
            to=MAX_TARGET_H,
            variable=ui_vars.target_h_var,
            row=1,
            col_label=0,
            col_scale=1,
            command=lambda _val=None: callbacks.redraw_if_paused(),
        )

        # ......................................................................
        # TITLE: Configuration Settings
        # ......................................................................
        config = ttk.LabelFrame(middle, text="Config")
        config.grid(row=2, column=0, sticky="ew", pady=self.SECTION_PAD_Y)
        config.columnconfigure(2, weight=1)

        self._add_labeled_scale_grid(
            parent=config,
            label_text="Blur",
            from_=1.0,
            to=100.0,
            variable=ui_vars.blur_var,
            row=0,
            col_label=0,
            col_scale=1,
            command=lambda _val=None: callbacks.send_param(
                "blur", int(ui_vars.blur_var.get())
            ),
        )

        ttk.Label(config, text="Detection Model").grid(row=1, column=0, sticky="w")
        model_dropdown = ttk.Combobox(
            config,
            textvariable=ui_vars.model_var,
            values=available_models,
            state="readonly",
        )
        model_dropdown.grid(row=1, column=1, sticky="ew", padx=4, pady=2)

        def on_model_selected(_event: tk.Event) -> None:
            callbacks.send_param("model", ui_vars.model_var.get())

        model_dropdown.bind("<<ComboboxSelected>>", on_model_selected)

        enable_tracking_checkbox = ttk.Checkbutton(
            config,
            text="Enable Tracking",
            variable=ui_vars.track_var,
            command=lambda: callbacks.send_param(
                "tracking-enabled", bool(ui_vars.track_var.get())
            ),
        )
        enable_tracking_checkbox.grid(row=2, column=0, columnspan=1, sticky="ew", padx=2, pady=2)

        draw_bounding_boxes_checkbox = ttk.Checkbutton(config,
                                                       text="Draw Bounding Boxes",
                                                       variable=ui_vars.show_overlays_var,
                                                       command=lambda: callbacks.send_param(
                                                           "draw-bboxes",
                                                           bool(ui_vars.show_overlays_var.get())
                                                       ),
        )
        draw_bounding_boxes_checkbox.grid(row=2, column=1, columnspan=1, sticky="ew", padx=2, pady=2)

        # ......................................................................
        # TITLE: Frame Data (Treeview)
        # ......................................................................
        data = ttk.LabelFrame(middle, text="Frame Data")
        data.grid(row=3, column=0, sticky="nsew")
        middle.rowconfigure(3, weight=1)

        tree = self._create_treeview(
            parent=data,
            columns=["id", "label", "conf", "bbox"],
            column_widths={"id": 50, "label": 80, "conf": 60, "bbox": 180},
            height=12,
        )

        return status_label, tree

    # --------------------------------------------------------------------------
    # TITLE: Right Panel (Dynamic Parameters)
    # --------------------------------------------------------------------------

    def _build_right_panel(
            self, parent: ttk.Frame
    ) -> None:
        """
        Build the right column for dynamic parameters with live value labels.
        """
        ui_vars: UIVars = self.ui_vars
        callbacks: UICallbacks = self.callbacks

        right = ttk.LabelFrame(parent, text="Dynamic Parameters")
        right.grid(row=0, column=2, sticky="nsew", padx=(6, 0))

        # Min. Detection Confidence
        self._add_labeled_scale_pack(
            parent=right,
            label_text="Min. Detection Confidence:",
            from_=0.0,
            to=1.0,
            variable=ui_vars.min_detection_conf_var,
            value_anchor="e",
            command=lambda val: callbacks.on_param_change(
                "min_detection_conf", float(val)
            ),
            # ADD TOOLTIP TEXT
            tooltip_text="Minimum confidence score required for a detection to be considered valid."
        )

        # Min. BBox IOU
        self._add_labeled_scale_pack(
            parent=right,
            label_text="Min. BBox IOU:",
            from_=0.0,
            to=1.0,
            variable=ui_vars.min_bbox_iou_var,
            value_anchor="e",
            command=lambda val: callbacks.on_param_change("min_bbox_iou", float(val)),
            # ADD TOOLTIP TEXT
            tooltip_text="Intersection Over Union (IOU) value. It determines if a new detection belongs to an existing tracker."
        )

        # Max Trackers
        self._add_labeled_scale_pack(
            parent=right,
            label_text="Max Trackers:",
            from_=1.0,
            to=100.0,
            variable=ui_vars.max_trackers_var,
            value_anchor="e",
            command=lambda val: callbacks.on_param_change(
                "max_trackers", int(float(val))
            ),
            # ADD TOOLTIP TEXT
            tooltip_text="The maximum number of objects the tracker can follow at any one time."
        )

        # Min. Tracker Confidence
        self._add_labeled_scale_pack(
            parent=right,
            label_text="Min. Tracker Confidence:",
            from_=0.0,
            to=1.0,
            variable=ui_vars.min_tracker_conf_var,
            value_anchor="e",
            command=lambda val: callbacks.on_param_change(
                "min_tracker_conf", float(val)
            ),
            # ADD TOOLTIP TEXT
            tooltip_text="A tracker is removed if its confidence drops below this value. Confidence decreases when an object is not detected in subsequent frames."
        )

        # Tracker Decay Rate
        self._add_labeled_scale_pack(
            parent=right,
            label_text="Tracker Decay Rate:",
            from_=0.0,
            to=0.2,
            variable=ui_vars.tracker_decay_rate_var,
            value_anchor="e",
            command=lambda val: callbacks.on_param_change(
                "tracker_decay_rate", float(val)
            ),
            # ADD TOOLTIP TEXT
            tooltip_text="The rate at which a tracker's confidence decreases when its object is not detected in a frame."
        )

    # **************************************************************************
    # TITLE: Private Utility Methods (DRY Helpers)
    # **************************************************************************

    # --------------------------------------------------------------------------
    # TITLE: Menu Helper
    # --------------------------------------------------------------------------
    def _add_menu(
            self,
            menubar: tk.Menu,
            menu_label: str,
            items: List[dict],
    ) -> None:
        """
        Add a menu with items to the menubar.

        items entry structure:
            - {"label": str, "command": Optional[Callable]}
            - {"separator": True}
        """
        menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label=menu_label, menu=menu)

        for item in items:
            if item.get("separator"):
                menu.add_separator()
                continue
            label = item.get("label", "")
            command = item.get("command")
            menu.add_command(label=label, command=command)

    # --------------------------------------------------------------------------
    # TITLE: Grid-Based Labeled Scale Helper
    # --------------------------------------------------------------------------
    def _add_labeled_scale_grid(
            self,
            parent: ttk.LabelFrame,
            label_text: str,
            from_: float,
            to: float,
            variable: Union[tk.DoubleVar, tk.IntVar],
            row: int,
            col_label: int,
            col_scale: int,
            col_value: Optional[int] = None,  # New parameter for value label
            command: Optional[Callable[[str], None]] = None,
    ) -> ttk.Scale:
        """
        Create a label, scale, and mirrored value label using the grid manager.
        """
        # Create and place label
        label = ttk.Label(parent, text=label_text)
        label.grid(row=row, column=col_label, sticky="w", padx=4, pady=2)

        # Create and place scale
        scale = ttk.Scale(
            parent,
            from_=from_,
            to=to,
            variable=variable,
            orient="horizontal",
            command=command,
        )
        scale.grid(row=row, column=col_scale, sticky="ew", padx=4, pady=2)

        # Create and place value label (optional but recommended)
        if col_value is not None:
            value_label = ttk.Label(parent, textvariable=variable)
            value_label.grid(row=row, column=col_value, sticky="e", padx=4, pady=2)

        return scale

    # --------------------------------------------------------------------------
    # TITLE: Pack-Based Labeled Scale Helper (with live value label)
    # --------------------------------------------------------------------------
    def _add_labeled_scale_pack(
            self,
            parent: ttk.LabelFrame,
            label_text: str,
            from_: float,
            to: float,
            variable: Union[tk.Variable, tk.StringVar, tk.IntVar, tk.DoubleVar, tk.DoubleVar],
            value_anchor: Literal["nw", "n", "ne", "w", "center", "e", "sw", "s", "se"] = "e",
            command: Optional[Callable[[str], None]] = None,
            tooltip_text: Optional[str] = None,  # <--- ADD NEW PARAMETER
    ) -> ttk.Scale:
        """
        Create a label, scale, and mirrored value label using the pack manager.
        """
        # --- MODIFICATION START ---
        # Create a frame to hold the label and the optional info icon
        label_frame = ttk.Frame(parent)
        label_frame.pack(padx=self.PAD_X, pady=(self.PAD_Y - 3, 2), anchor="w")

        ttk.Label(label_frame, text=label_text).pack(side="left")

        # If tooltip text is provided, create the info icon and attach the tooltip
        if tooltip_text:
            info_label = ttk.Label(label_frame, text=" 🛈 ", foreground="blue", cursor="hand2")
            info_label.pack(side="left", padx=(2, 0))
            Tooltip(info_label, text=tooltip_text)
        # --- MODIFICATION END ---

        scale = ttk.Scale(
            parent,
            from_=from_,
            to=to,
            orient="horizontal",
            variable=variable,
            command=command,
        )
        scale.pack(fill="x", padx=self.PAD_X, pady=(0, 2))
        ttk.Label(parent, textvariable=variable).pack(
            padx=self.PAD_X, pady=(0, self.PAD_Y), anchor=value_anchor
        )
        return scale

    # --------------------------------------------------------------------------
    # TITLE: Treeview Creation Helper
    # --------------------------------------------------------------------------
    def _create_treeview(
            self,
            parent: ttk.LabelFrame,
            columns: List[str],
            column_widths: dict,
            height: int = 10,
    ) -> ttk.Treeview:
        """
        Create and configure a Treeview with given columns and widths.
        """
        tree = ttk.Treeview(
            parent, columns=tuple(columns), show="headings", height=height
        )
        for col in columns:
            width = column_widths.get(col, 100)
            tree.heading(col, text=col)
            tree.column(col, width=width, anchor="center")
        tree.pack(fill="both", expand=True)
        return tree