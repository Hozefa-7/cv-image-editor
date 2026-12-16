"""
CV Image Editor - real-time image, webcam and video editor built with OpenCV + Tkinter.

No PIL/Pillow: frames are converted for display with cv2.imencode('.ppm').
Run:  python app.py  [optional image path]
"""
import json
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np

import cv_ops as ops

APP_NAME = "CV Image Editor"
PREVIEW_MAX = 1280
UNDO_LIMIT = 15
SNAP_DIR = os.path.join(os.path.expanduser("~"), "Pictures", "CV Image Editor")

BG = "#16181d"
PANEL = "#1f2229"
PANEL2 = "#2a2e37"
FG = "#e8e8ea"
MUTED = "#9aa0ab"
ACCENT = "#4f9dff"
DANGER = "#ff5c5c"

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
IMG_TYPES = [("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")]
VID_TYPES = [("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv *.webm"), ("All files", "*.*")]

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

# Control specification for every section.
#   ('slider', key, label, lo, hi, step) | ('combo', key, label, values) | ('entry', key, label)
#   ('check', key, label) | ('button', label, method) | ('hint', text) | ('presets',)
SECTIONS = [
    ("Presets", [
        ("presets",),
        ("hint", "One-click filters. A preset just sets the sliders in the other sections, so "
                 "you can fine-tune it afterwards. Works live on the camera too. Geometry, "
                 "text and border settings are kept."),
    ]),
    ("Adjust", [
        ("slider", "brightness", "Brightness", -100, 100, 1),
        ("slider", "contrast", "Contrast %", 0, 300, 1),
        ("slider", "gamma", "Gamma", 0.1, 3.0, 0.05),
        ("slider", "saturation", "Saturation %", 0, 300, 1),
        ("slider", "hue", "Hue shift", -90, 90, 1),
        ("slider", "warmth", "Warmth (temperature)", -60, 60, 1),
        ("combo", "equalize", "Histogram equalisation", ops.EQ_TYPES),
        ("slider", "clahe_clip", "CLAHE clip limit", 1, 10, 0.5),
        ("check", "auto_wb", "Auto white balance (gray world)"),
        ("check", "grayscale", "Grayscale"),
        ("check", "invert", "Invert (negative)"),
        ("hint", "Point operations: g(x) = α·f(x) + β, gamma look-up table, "
                 "HSV colour shifts, histogram equalisation and CLAHE, gray-world white balance."),
    ]),
    ("Filters", [
        ("combo", "blur", "Blur / denoise filter", ops.BLUR_TYPES),
        ("slider", "blur_k", "Kernel size (odd)", 1, 51, 1),
        ("slider", "sharpen", "Sharpen (unsharp mask) %", 0, 300, 1),
        ("combo", "edges", "Edge detection", ops.EDGE_TYPES),
        ("slider", "canny_lo", "Canny low threshold", 0, 255, 1),
        ("slider", "canny_hi", "Canny high threshold", 0, 255, 1),
        ("hint", "Lab 4: Mean, Gaussian and Median filters. Median removes salt-and-pepper "
                 "noise best, Gaussian suits Gaussian noise, and Bilateral keeps edges."),
    ]),
    ("Noise", [
        ("slider", "sp_amount", "Salt & pepper amount %", 0, 50, 0.5),
        ("slider", "gauss_sigma", "Gaussian noise σ", 0, 100, 1),
        ("hint", "Lab 4: add noise here, then remove it with the Filters section "
                 "and compare the filters."),
    ]),
    ("Geometry", [
        ("slider", "rotate", "Rotate (degrees)", -180, 180, 1),
        ("slider", "scale", "Scale %", 10, 300, 1),
        ("slider", "tx", "Translate X %", -100, 100, 1),
        ("slider", "ty", "Translate Y %", -100, 100, 1),
        ("slider", "shear", "Shear X %", -100, 100, 1),
        ("check", "flip_h", "Flip horizontal"),
        ("check", "flip_v", "Flip vertical"),
        ("check", "expand", "Expand canvas to fit"),
        ("combo", "border", "Border fill", ops.BORDER_TYPES),
        ("button", "Rotate 90° left", "rot_left"),
        ("button", "Rotate 90° right", "rot_right"),
        ("button", "Crop (drag a box)", "start_crop"),
        ("button", "Perspective fix (click 4 corners)", "start_persp"),
        ("hint", "Lab 3: resize, flip, rotation + translation (warpAffine), shear, and "
                 "4-point perspective correction (getPerspectiveTransform + warpPerspective)."),
    ]),
    ("Effects", [
        ("combo", "effect", "Artistic effect", ops.EFFECT_TYPES),
        ("slider", "pixel_size", "Pixelate block size", 2, 60, 1),
        ("combo", "splash", "Colour splash (keep one colour)", ops.SPLASH_TYPES),
        ("slider", "vignette", "Vignette %", 0, 100, 1),
        ("hint", "Sepia colour matrix (cv2.transform), pencil sketch (dodge blend), cartoon/comic "
                 "(bilateral or posterize + adaptive-threshold edges), watercolor (stylization), "
                 "emboss (filter2D), thermal (applyColorMap), neon (Canny + glow), colour splash "
                 "(HSV inRange mask), Gaussian vignette."),
    ]),
    ("Overlay", [
        ("entry", "text", "Text / watermark"),
        ("slider", "text_size", "Text height (px)", 8, 200, 1),
        ("combo", "text_pos", "Text position", ops.TEXT_POSITIONS),
        ("combo", "text_color", "Text colour", ops.COLOR_NAMES),
        ("slider", "border_px", "Photo border (px)", 0, 150, 1),
        ("combo", "border_color", "Border colour", ops.COLOR_NAMES),
        ("hint", "Text drawn with cv2.putText (English letters/numbers only) and a frame added "
                 "with cv2.copyMakeBorder. Works on the live camera as well."),
    ]),
    ("Threshold", [
        ("combo", "thresh", "Threshold method", ops.THRESH_TYPES),
        ("slider", "thresh_T", "Global T", 0, 255, 1),
        ("slider", "block", "Adaptive block size (odd)", 3, 151, 2),
        ("slider", "C", "Adaptive constant C", -30, 30, 1),
        ("hint", "Week 7: manual global T vs Otsu's automatic T, and adaptive mean/gaussian "
                 "thresholding for uneven lighting (e.g. documents)."),
    ]),
    ("Morphology", [
        ("combo", "morph", "Operation", ops.MORPH_TYPES),
        ("combo", "morph_shape", "Structuring element", ops.MORPH_SHAPES),
        ("slider", "morph_k", "Kernel size", 1, 41, 1),
        ("slider", "morph_iter", "Iterations", 1, 10, 1),
        ("hint", "Week 6: erosion, dilation, opening (removes specks), closing (fills holes), "
                 "gradient (outlines), top-hat and black-hat. Works best after a threshold."),
    ]),
    ("Detect", [
        ("combo", "detect", "Detection mode", ops.DETECT_TYPES),
        ("slider", "min_area", "Minimum object area (px)", 0, 5000, 10),
        ("slider", "ws_ratio", "Watershed: sure-foreground ratio", 0.05, 0.95, 0.05),
        ("check", "dark_objects", "Objects are darker than background"),
        ("check", "overlay", "Draw on colour image"),
        ("check", "motion", "Motion detection (camera / video only)"),
        ("slider", "motion_sens", "Motion threshold (lower = more sensitive)", 5, 100, 1),
        ("hint", "Weeks 6-7: contours, connected components object counting, and "
                 "distance transform + watershed to split touching objects. Uses the "
                 "Threshold/Morphology result as a mask, or Otsu if none is set. Motion "
                 "detection uses frame differencing (absdiff) between live frames."),
    ]),
]

HELP_TEXT = """Keyboard shortcuts
  Ctrl+O   Open image          Ctrl+S   Export image
  Ctrl+Z   Undo                Ctrl+Y   Redo
  Ctrl+R   Reset all settings  Enter    Apply (make edits permanent)
  Space    Capture frame (camera / video)
  T        3-second self-timer snapshot
  F11      Full screen         Esc      Cancel crop/perspective, leave full screen

Mouse
  • Double-click any slider to reset it.
  • Hold "Compare" to see the original.
  • Move over the picture to read pixel RGB / HSV values (bottom right).

Live sources
  • Camera box: "Auto" scans all cameras, or pick 0-3.
  • Phone as webcam: type the stream URL in the Camera box,
    e.g. http://192.168.1.5:8080/video  (Android "IP Webcam" app).
  • Open Video plays a video file through the same live pipeline.

Snapshots from the timer go to:  Pictures\\CV Image Editor"""


def to_photo(img):
    """Convert a BGR/gray numpy image to a tk.PhotoImage using only OpenCV."""
    ok, buf = cv2.imencode(".ppm", ops.to_bgr(img))
    return tk.PhotoImage(data=buf.tobytes())


# ---------------------------------------------------------------------------
# Live sources: webcams, phone/IP streams, video files
# ---------------------------------------------------------------------------
def _first_frame(cap, tries=15):
    if not cap.isOpened():
        return False
    for _ in range(tries):
        ok, fr = cap.read()
        if ok and fr is not None and fr.size:
            return True
        time.sleep(0.05)
    return False


def open_source(source):
    """Open a camera index, 'Auto', a stream URL or a video file.
    Returns (VideoCapture, description, is_file) or (None, None, False)."""
    s = str(source).strip()
    if os.path.isfile(s):
        cap = cv2.VideoCapture(s)
        if _first_frame(cap, 3):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return cap, "video " + os.path.basename(s), True
        cap.release()
        return None, None, False
    if s.lower() in ("", "auto") or s.isdigit():
        indices = range(5) if not s.isdigit() else [int(s)]
        backends = [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"),
                    (cv2.CAP_ANY, "default")]
        for i in indices:
            for be, name in backends:
                cap = cv2.VideoCapture(i, be)
                if _first_frame(cap):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    return cap, f"camera #{i} ({name})", False
                cap.release()
        return None, None, False
    for be in (cv2.CAP_FFMPEG, cv2.CAP_ANY):  # network stream URL
        cap = cv2.VideoCapture(s, be)
        if _first_frame(cap):
            return cap, "stream " + s, False
        cap.release()
    return None, None, False


class SourceThread(threading.Thread):
    """Reads frames in the background so the GUI never blocks on cap.read()."""

    def __init__(self, cap, desc, is_file):
        super().__init__(daemon=True)
        self.cap, self.desc, self.is_file = cap, desc, is_file
        fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
        self.delay = 1.0 / fps if fps and 1 < fps < 121 else (1 / 30 if is_file else 0)
        self.frame, self.frame_id, self.fails = None, 0, 0
        self.running = True
        self.lock = threading.Lock()

    def run(self):
        while self.running:
            t0 = time.perf_counter()
            ok, fr = self.cap.read()
            if not ok or fr is None:
                if self.is_file:  # loop the video
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.fails += 1
                time.sleep(0.03)
                continue
            self.fails = 0
            with self.lock:
                self.frame = fr
                self.frame_id += 1
            if self.delay:
                time.sleep(max(0.0, self.delay - (time.perf_counter() - t0)))

    def latest(self):
        with self.lock:
            return self.frame_id, (None if self.frame is None else self.frame.copy())

    def stop(self):
        self.running = False
        self.join(timeout=1.5)
        self.cap.release()


class App:
    def __init__(self, root):
        self.root = root
        root.title(APP_NAME)
        root.geometry("1440x880")
        root.minsize(1050, 660)
        root.configure(bg=BG)
        try:
            root.state("zoomed")  # open maximised so nothing hides behind the taskbar
        except tk.TclError:
            pass

        self.full = None          # full-resolution source image (BGR)
        self.proxy = None         # downscaled copy for real-time preview
        self.pscale = 1.0         # proxy_width / full_width
        self.path = None
        self.undo_stack, self.redo_stack = [], []
        self.last_out = None
        self.comparing = False
        self._pending = None
        self._suspend = False

        self.cam = None
        self.cam_last_id = -1
        self.cam_frame = None
        self.prev_frame = None
        self._opening = False
        self.writer = None
        self.rec_path = None
        self.rec_size = None
        self.fps_t, self.fps_n, self.fps = time.time(), 0, 0.0
        self.timer_left = 0

        self.tool = None          # None | 'crop' | 'persp'
        self.tool_pts = []
        self.view = (0, 0, 1.0)   # canvas offset x, y and display scale
        self.fullscreen = False

        self.vars = {}
        self.preset_btns = {}
        self._style()
        self._build()
        self._bind_keys()
        self.show_placeholder()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------ UI
    def _style(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", background=PANEL, foreground=FG, fieldbackground=PANEL2,
                     bordercolor=PANEL2, lightcolor=PANEL2, darkcolor=PANEL2, font=("Segoe UI", 9))
        st.configure("TFrame", background=PANEL)
        st.configure("TLabel", background=PANEL, foreground=FG)
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("Head.TLabel", font=("Segoe UI Semibold", 12))
        st.configure("TCheckbutton", background=PANEL, foreground=FG)
        st.map("TCheckbutton", background=[("active", PANEL)], indicatorcolor=[("selected", ACCENT)])
        st.configure("TCombobox", arrowcolor=FG, foreground=FG)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)],
               selectbackground=[("readonly", PANEL2)], selectforeground=[("readonly", FG)])
        st.configure("TEntry", foreground=FG, insertcolor=FG)
        st.configure("Vertical.TScrollbar", background=PANEL2, troughcolor=PANEL, arrowcolor=MUTED)
        self.root.option_add("*TCombobox*Listbox.background", PANEL2)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    def _btn(self, parent, text, cmd, accent=False, **kw):
        return tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, padx=9, pady=5,
                         bg=ACCENT if accent else PANEL2, fg="white" if accent else FG,
                         activebackground="#3a7fd6" if accent else "#3a3f4b",
                         activeforeground="white", font=("Segoe UI", 9), cursor="hand2", **kw)

    def _build(self):
        # ---- toolbar
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(side="top", fill="x", padx=8, pady=(8, 4))
        self._btn(bar, "📂 Open", self.open_image).pack(side="left", padx=2)
        self._btn(bar, "🎞 Video", self.open_video).pack(side="left", padx=2)
        self.cam_btn = self._btn(bar, "📷 Start Camera", self.toggle_camera)
        self.cam_btn.pack(side="left", padx=2)
        self.cam_src = tk.StringVar(value="Auto")
        ttk.Combobox(bar, textvariable=self.cam_src, values=["Auto", "0", "1", "2", "3"],
                     width=9).pack(side="left", padx=2)
        self.mirror = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Mirror", variable=self.mirror).pack(side="left", padx=4)
        self._btn(bar, "📸 Capture", self.capture).pack(side="left", padx=2)
        self._btn(bar, "⏱ 3s Snap", self.start_timer).pack(side="left", padx=2)
        self.rec_btn = self._btn(bar, "⏺ Record", self.toggle_record)
        self.rec_btn.pack(side="left", padx=2)
        tk.Frame(bar, bg=PANEL2, width=2, height=24).pack(side="left", padx=6)
        self._btn(bar, "↶", self.undo).pack(side="left", padx=1)
        self._btn(bar, "↷", self.redo).pack(side="left", padx=1)
        self._btn(bar, "✔ Apply", self.bake).pack(side="left", padx=2)
        self._btn(bar, "⟲ Reset", self.reset_all).pack(side="left", padx=2)
        cmp_btn = self._btn(bar, "◐ Compare", None)
        cmp_btn.pack(side="left", padx=2)
        cmp_btn.bind("<ButtonPress-1>", lambda e: self.set_compare(True))
        cmp_btn.bind("<ButtonRelease-1>", lambda e: self.set_compare(False))

        self._btn(bar, "💾 Export", self.export, accent=True).pack(side="right", padx=2)
        more = tk.Menubutton(bar, text="☰ More", relief="flat", bg=PANEL2, fg=FG, padx=9, pady=5,
                             activebackground="#3a3f4b", activeforeground="white", cursor="hand2",
                             font=("Segoe UI", 9))
        menu = tk.Menu(more, tearoff=0, bg=PANEL2, fg=FG, activebackground=ACCENT,
                       activeforeground="white")
        menu.add_command(label="Batch process a folder…", command=self.batch_process)
        menu.add_separator()
        menu.add_command(label="Save settings…", command=self.save_settings)
        menu.add_command(label="Load settings…", command=self.load_settings)
        menu.add_separator()
        menu.add_command(label="Open snapshots folder", command=self.open_snap_dir)
        menu.add_command(label="Full screen (F11)", command=self.toggle_fullscreen)
        menu.add_command(label="Shortcuts & help", command=self.show_help)
        more.configure(menu=menu)
        more.pack(side="right", padx=2)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=4)

        # ---- left: section nav + scrollable controls
        left = tk.Frame(body, bg=PANEL, width=350)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        nav = tk.Frame(left, bg=PANEL)
        nav.pack(fill="x", padx=6, pady=6)
        self.nav_btns = {}
        for i, (name, _) in enumerate(SECTIONS):
            b = tk.Button(nav, text=name, relief="flat", bd=0, pady=5, bg=PANEL2, fg=FG,
                          activebackground=ACCENT, activeforeground="white", cursor="hand2",
                          font=("Segoe UI", 9), command=lambda n=name: self.select_section(n))
            b.grid(row=i // 4, column=i % 4, sticky="ew", padx=2, pady=2)
            nav.columnconfigure(i % 4, weight=1)
            self.nav_btns[name] = b

        holder = tk.Frame(left, bg=PANEL)
        holder.pack(fill="both", expand=True)
        self.ctrl_canvas = tk.Canvas(holder, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=self.ctrl_canvas.yview)
        self.ctrl_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.ctrl_canvas.pack(side="left", fill="both", expand=True)
        self.ctrl_frame = ttk.Frame(self.ctrl_canvas)
        win = self.ctrl_canvas.create_window((0, 0), window=self.ctrl_frame, anchor="nw")
        self.ctrl_frame.bind("<Configure>", lambda e: self.ctrl_canvas.configure(
            scrollregion=self.ctrl_canvas.bbox("all")))
        self.ctrl_canvas.bind("<Configure>", lambda e: self.ctrl_canvas.itemconfigure(win, width=e.width))
        left.bind("<Enter>", lambda e: self.root.bind_all("<MouseWheel>", self._wheel))
        left.bind("<Leave>", lambda e: self.root.unbind_all("<MouseWheel>"))

        for key, val in ops.DEFAULTS.items():
            if isinstance(val, bool):
                v = tk.BooleanVar(value=val)
            elif isinstance(val, str):
                v = tk.StringVar(value=val)
            else:
                v = tk.DoubleVar(value=val)
            v.trace_add("write", lambda *a: self.schedule_render())
            self.vars[key] = v

        self.section_frames = {}
        for name, spec in SECTIONS:
            self.section_frames[name] = self._build_section(name, spec)

        # ---- right: histogram + info
        right = tk.Frame(body, bg=PANEL, width=290)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        ttk.Label(right, text="Histogram", style="Head.TLabel").pack(anchor="w", padx=12, pady=(10, 4))
        self.hist_label = tk.Label(right, bg=PANEL)
        self.hist_label.pack(padx=12)
        ttk.Label(right, text="Image", style="Head.TLabel").pack(anchor="w", padx=12, pady=(12, 2))
        self.info_var = tk.StringVar(value="No image loaded")
        ttk.Label(right, textvariable=self.info_var, wraplength=260, justify="left").pack(
            anchor="w", padx=12)
        ttk.Label(right, text="Active pipeline", style="Head.TLabel").pack(anchor="w", padx=12, pady=(12, 2))
        self.steps_var = tk.StringVar(value="(no edits)")
        ttk.Label(right, textvariable=self.steps_var, wraplength=260, justify="left",
                  style="Muted.TLabel").pack(anchor="w", padx=12)

        # ---- status bar (packed before canvas so it is always visible)
        sbar = tk.Frame(self.root, bg=BG)
        sbar.pack(side="bottom", fill="x", padx=12, pady=(0, 6))
        self.status = tk.StringVar(value="Open an image (Ctrl+O), a video, or start the camera.")
        tk.Label(sbar, textvariable=self.status, bg=BG, fg=MUTED, anchor="w",
                 font=("Segoe UI", 9)).pack(side="left", fill="x", expand=True)
        self.pix_var = tk.StringVar(value="")
        tk.Label(sbar, textvariable=self.pix_var, bg=BG, fg=FG, anchor="e",
                 font=("Consolas", 9)).pack(side="right")

        # ---- centre canvas
        self.canvas = tk.Canvas(body, bg="#0f1014", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True, padx=8)
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.redisplay())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<Leave>", lambda e: self.pix_var.set(""))

        self.select_section(SECTIONS[0][0])

    def _build_section(self, name, spec):
        fr = ttk.Frame(self.ctrl_frame)
        head = ttk.Frame(fr)
        head.pack(fill="x", padx=10, pady=(6, 8))
        ttk.Label(head, text=name, style="Head.TLabel").pack(side="left")
        keys = [c[1] for c in spec if c[0] in ("slider", "combo", "check", "entry")]
        if keys:
            self._btn(head, "Reset section", lambda k=keys: self.reset_keys(k)).pack(side="right")
        for c in spec:
            kind = c[0]
            if kind == "slider":
                _, key, label, lo, hi, step = c
                self._slider(fr, key, label, lo, hi, step)
            elif kind == "combo":
                _, key, label, values = c
                ttk.Label(fr, text=label).pack(anchor="w", padx=12, pady=(6, 1))
                ttk.Combobox(fr, textvariable=self.vars[key], values=values,
                             state="readonly").pack(fill="x", padx=12, pady=(0, 4))
            elif kind == "entry":
                ttk.Label(fr, text=c[2]).pack(anchor="w", padx=12, pady=(6, 1))
                tk.Entry(fr, textvariable=self.vars[c[1]], bg=PANEL2, fg=FG, insertbackground=FG,
                         relief="flat", font=("Segoe UI", 10)).pack(fill="x", padx=12, pady=(0, 4), ipady=4)
            elif kind == "check":
                ttk.Checkbutton(fr, text=c[2], variable=self.vars[c[1]]).pack(anchor="w", padx=12, pady=3)
            elif kind == "button":
                self._btn(fr, c[1], getattr(self, c[2])).pack(fill="x", padx=12, pady=3)
            elif kind == "presets":
                grid = ttk.Frame(fr)
                grid.pack(fill="x", padx=10)
                for i, pname in enumerate(ops.PRESETS):
                    b = tk.Button(grid, text=pname, relief="flat", bd=0, pady=7, bg=PANEL2, fg=FG,
                                  activebackground=ACCENT, activeforeground="white", cursor="hand2",
                                  font=("Segoe UI", 9), command=lambda n=pname: self.apply_preset(n))
                    b.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
                    self.preset_btns[pname] = b
                grid.columnconfigure(0, weight=1)
                grid.columnconfigure(1, weight=1)
            elif kind == "hint":
                tk.Label(fr, text="ℹ " + c[1], bg=PANEL, fg=MUTED, wraplength=300, justify="left",
                         font=("Segoe UI", 8)).pack(anchor="w", padx=12, pady=(12, 8))
        return fr

    def _slider(self, parent, key, label, lo, hi, step):
        var = self.vars[key]
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=12, pady=(4, 0))
        ttk.Label(row, text=label).pack(side="left")
        val_lbl = ttk.Label(row, text="", style="Muted.TLabel")
        val_lbl.pack(side="right")
        fmt = "{:.2f}" if step < 1 else "{:.0f}"

        def upd(*_):
            try:
                val_lbl.configure(text=fmt.format(var.get()))
            except (tk.TclError, ValueError):
                pass
        var.trace_add("write", upd)
        upd()
        sc = tk.Scale(parent, from_=lo, to=hi, resolution=step, orient="horizontal", variable=var,
                      showvalue=0, bg=ACCENT, troughcolor=PANEL2, activebackground="#8cc0ff",
                      highlightthickness=0, bd=0, sliderrelief="flat", sliderlength=16, width=10)
        sc.pack(fill="x", padx=12, pady=(0, 2))
        default = ops.DEFAULTS[key]
        sc.bind("<Double-Button-1>", lambda e: self.root.after_idle(lambda: var.set(default)))

    def _wheel(self, e):
        self.ctrl_canvas.yview_scroll(int(-e.delta / 120), "units")

    def select_section(self, name):
        for n, fr in self.section_frames.items():
            fr.pack_forget()
            self.nav_btns[n].configure(bg=ACCENT if n == name else PANEL2,
                                       fg="white" if n == name else FG)
        self.section_frames[name].pack(fill="both", expand=True)
        self.ctrl_canvas.yview_moveto(0)

    def _bind_keys(self):
        r = self.root

        def typing():
            return isinstance(r.focus_get(), (tk.Entry, ttk.Entry, ttk.Combobox))

        r.bind("<Control-o>", lambda e: self.open_image())
        r.bind("<Control-s>", lambda e: self.export())
        r.bind("<Control-z>", lambda e: None if typing() else self.undo())
        r.bind("<Control-y>", lambda e: None if typing() else self.redo())
        r.bind("<Control-r>", lambda e: self.reset_all())
        r.bind("<Return>", lambda e: None if typing() else self.bake())
        r.bind("<Escape>", lambda e: self.on_escape())
        r.bind("<space>", lambda e: None if typing() or not self.cam else self.capture())
        r.bind("<KeyPress-t>", lambda e: None if typing() else self.start_timer())
        r.bind("<F11>", lambda e: self.toggle_fullscreen())
        r.bind("<F1>", lambda e: self.show_help())

    # ------------------------------------------------------------ params
    def params(self):
        p = {}
        for k, v in self.vars.items():
            try:
                p[k] = v.get()
            except (tk.TclError, ValueError):
                p[k] = ops.DEFAULTS[k]
        return p

    def is_dirty(self):
        return self.params() != ops.DEFAULTS

    def set_values(self, values):
        self._suspend = True
        try:
            for k, v in values.items():
                if k in self.vars:
                    self.vars[k].set(v)
        finally:
            self._suspend = False
        self.schedule_render()

    def reset_keys(self, keys):
        self.set_values({k: ops.DEFAULTS[k] for k in keys})
        self.highlight_preset(None)

    def reset_all(self):
        self.reset_keys(list(ops.DEFAULTS))
        self.status.set("All settings reset.")

    def apply_preset(self, name):
        vals = {k: v for k, v in ops.DEFAULTS.items() if k not in ops.PRESET_KEEP}
        vals.update(ops.PRESETS[name])
        self.set_values(vals)
        self.highlight_preset(name)
        self.status.set(f"Preset: {name}" + ("  (live)" if self.cam else ""))

    def highlight_preset(self, name):
        for n, b in self.preset_btns.items():
            b.configure(bg=ACCENT if n == name else PANEL2, fg="white" if n == name else FG)

    # ----------------------------------------------------------- loading
    def set_source(self, img, push_undo=True, keep_params=False):
        if push_undo and self.full is not None:
            self.undo_stack.append(self.full)
            del self.undo_stack[:-UNDO_LIMIT]
            self.redo_stack.clear()
        self.full = img
        self.proxy, self.pscale = ops.make_preview(img, PREVIEW_MAX)
        if not keep_params:
            self.reset_keys(list(ops.DEFAULTS))
        self.schedule_render()

    def load_image_path(self, path):
        img = ops.imread_any(path)
        if img is None:
            messagebox.showerror(APP_NAME, "Could not read that image.")
            return False
        if self.cam:
            self.stop_camera()
        self.cancel_tool()
        self.path = path
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.full = None
        self.set_source(img, push_undo=False)
        self.status.set(f"Opened {os.path.basename(path)}  ({img.shape[1]}×{img.shape[0]})")
        return True

    def open_image(self):
        path = filedialog.askopenfilename(title="Open image", filetypes=IMG_TYPES)
        if path:
            self.load_image_path(path)

    def undo(self):
        if not self.undo_stack:
            self.status.set("Nothing to undo.")
            return
        self.redo_stack.append(self.full)
        self.full = self.undo_stack.pop()
        self.proxy, self.pscale = ops.make_preview(self.full, PREVIEW_MAX)
        self.schedule_render()
        self.status.set("Undo.")

    def redo(self):
        if not self.redo_stack:
            self.status.set("Nothing to redo.")
            return
        self.undo_stack.append(self.full)
        self.full = self.redo_stack.pop()
        self.proxy, self.pscale = ops.make_preview(self.full, PREVIEW_MAX)
        self.schedule_render()
        self.status.set("Redo.")

    def render_full(self, img=None, params=None):
        """Run the pipeline at full resolution (for export / apply / batch)."""
        if img is None:
            img, s = self.full, self.pscale
        else:
            _, s = ops.make_preview(img, PREVIEW_MAX)
        out, _ = ops.pipeline(img, params or self.params(), f=1.0 / s)
        return out

    def bake(self):
        """Apply current settings permanently so further edits stack on top."""
        if self.cam or self.full is None:
            return
        if not self.is_dirty():
            self.status.set("Nothing to apply.")
            return
        self.status.set("Applying at full resolution…")
        self.root.update_idletasks()
        self.set_source(self.render_full())
        self.status.set("Applied. Settings reset so you can keep stacking edits (Ctrl+Z to undo).")

    def rot_left(self):
        self._rot(cv2.ROTATE_90_COUNTERCLOCKWISE)

    def rot_right(self):
        self._rot(cv2.ROTATE_90_CLOCKWISE)

    def _rot(self, code):
        if self.full is None or self.cam:
            return
        self.set_source(cv2.rotate(self.full, code), keep_params=True)

    # ------------------------------------------------------------ render
    def schedule_render(self):
        if self._suspend or self.cam:
            return
        if self._pending is None:
            self._pending = self.root.after(15, self.render)

    def render(self):
        self._pending = None
        if self.proxy is None or self.cam:
            return
        t0 = time.perf_counter()
        try:
            out, info = ops.pipeline(self.proxy, self.params(), f=1.0)
        except Exception as ex:  # keep the GUI alive on odd parameter combos
            self.status.set(f"Error: {ex}")
            return
        dt = (time.perf_counter() - t0) * 1000
        self.last_out = out
        self.redisplay()
        self.update_info(out, info, dt)

    def update_info(self, out, info, dt):
        if self.cam:
            h, w = out.shape[:2]
            src = self.cam.desc
            if self.cam_frame is not None:
                src += f"  {self.cam_frame.shape[1]}×{self.cam_frame.shape[0]}"
            lines = [src, f"Output: {w}×{h}", f"{self.fps:.1f} FPS · {dt:.0f} ms/frame"]
            if self.writer is not None:
                lines.append("● RECORDING")
        else:
            fh, fw = self.full.shape[:2]
            oh, ow = out.shape[:2]
            ph, pw = self.proxy.shape[:2]
            ow, oh = int(round(ow * fw / pw)), int(round(oh * fh / ph))
            name = os.path.basename(self.path) if self.path else "captured frame"
            lines = [name, f"Source: {fw}×{fh}", f"Export size: ≈{ow}×{oh}",
                     f"Preview processing: {dt:.0f} ms",
                     f"Undo levels: {len(self.undo_stack)}"]
        if "otsu_T" in info:
            lines.append(f"Automatic threshold T = {info['otsu_T']:.0f}")
        if "count" in info:
            lines.append(f"Objects detected: {info['count']}")
        if "motion" in info:
            lines.append(f"Moving regions: {info['motion']}")
        self.info_var.set("\n".join(lines))
        steps = info.get("steps", [])
        self.steps_var.set("\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)) or "(no edits)")
        small, _ = ops.make_preview(out, 400)
        self.hist_photo = to_photo(ops.histogram_image(small, 262, 120))
        self.hist_label.configure(image=self.hist_photo)

    def redisplay(self):
        if self.comparing:
            img = self.cam_frame if self.cam else self.proxy
        else:
            img = self.last_out
        if img is None:
            self.show_placeholder()
            return
        cw = max(50, self.canvas.winfo_width())
        ch = max(50, self.canvas.winfo_height())
        h, w = img.shape[:2]
        sc = min(cw / w, ch / h, 4.0)
        nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
        disp = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
        self.photo = to_photo(disp)
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        self.canvas.delete("placeholder")
        self.canvas.itemconfigure(self.img_item, image=self.photo)
        self.canvas.coords(self.img_item, ox, oy)
        self.view = (ox, oy, sc)
        self.canvas.delete("cmp")
        if self.comparing:
            self.canvas.create_text(ox + 10, oy + 10, anchor="nw", text="ORIGINAL", fill="white",
                                    font=("Segoe UI Semibold", 11), tags="cmp")
        self.draw_timer()

    def show_placeholder(self):
        self.canvas.delete("placeholder")
        cw = max(50, self.canvas.winfo_width())
        ch = max(50, self.canvas.winfo_height())
        self.canvas.create_text(cw // 2, ch // 2, fill=MUTED, font=("Segoe UI", 14), tags="placeholder",
                                justify="center",
                                text="Open an image (Ctrl+O),  🎞 a video,  or  📷 Start Camera\n\n"
                                     "Every slider and preset updates the picture in real time.\n"
                                     "Press F1 for shortcuts.")

    def set_compare(self, on):
        self.comparing = on
        self.redisplay()

    def on_hover(self, e):
        img = self.last_out
        if img is None or self.comparing:
            return
        ox, oy, sc = self.view
        x, y = int((e.x - ox) / sc), int((e.y - oy) / sc)
        h, w = img.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            self.pix_var.set("")
            return
        b, g, r = (int(v) for v in img[y, x])
        hh, ss, vv = (int(v) for v in cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0])
        if not self.cam and self.proxy is not None:
            k = self.full.shape[1] / self.proxy.shape[1]
            x, y = int(x * k), int(y * k)
        self.pix_var.set(f"x={x} y={y}   RGB({r},{g},{b})   HSV({hh},{ss},{vv})   #{r:02X}{g:02X}{b:02X}")

    # ------------------------------------------------------- live sources
    def toggle_camera(self):
        if self.cam:
            self.stop_camera()
            return
        self.start_source(self.cam_src.get())

    def open_video(self):
        path = filedialog.askopenfilename(title="Open video", filetypes=VID_TYPES)
        if path:
            if self.cam:
                self.stop_camera()
            self.start_source(path)

    def start_source(self, source):
        if self._opening:
            return
        self.cancel_tool()
        self._opening = True
        self.cam_btn.configure(state="disabled", text="⏳ Searching…")
        is_cam = not os.path.isfile(str(source))
        self.status.set("Looking for a camera…" if is_cam else "Opening video…")
        result = {}

        def worker():
            result["r"] = open_source(source)

        th = threading.Thread(target=worker, daemon=True)
        th.start()

        def poll():
            if th.is_alive():
                self.root.after(100, poll)
                return
            self._opening = False
            self.cam_btn.configure(state="normal", text="📷 Start Camera")
            cap, desc, is_file = result.get("r", (None, None, False))
            if cap is None:
                self.status.set("No live source found.")
                if is_cam:
                    messagebox.showerror(APP_NAME, (
                        f"No working camera was found (source: {source}).\n\n"
                        "• Check that a webcam is connected/enabled. Some laptops have a camera "
                        "privacy switch or Fn-key, and some models have no built-in webcam at all.\n"
                        "• Windows Settings ▸ Privacy & security ▸ Camera: allow desktop apps.\n"
                        "• Close other apps that may be using the camera (Teams, Zoom, browser).\n"
                        "• Use your phone as a camera: install an IP-camera app (e.g. 'IP Webcam' "
                        "on Android), then type its URL into the camera box, e.g.\n"
                        "      http://192.168.1.5:8080/video\n"
                        "• Or use 🎞 Video to edit a video file live."))
                else:
                    messagebox.showerror(APP_NAME, "Could not open that video file.")
                return
            self.cam = SourceThread(cap, desc, is_file)
            self.cam.start()
            self.cam_last_id = -1
            self.prev_frame = None
            self.fps_t, self.fps_n = time.time(), 0
            self.cam_btn.configure(text="⏹ Stop", bg=DANGER, fg="white")
            self.status.set(f"Live: {desc}. Every setting and preset is applied in real time. "
                            "Space = capture, T = 3s snapshot, Export = save this frame.")
            self.camera_tick()

        poll()

    def stop_camera(self):
        if self.writer is not None:
            self.toggle_record()
        if self.cam:
            self.cam.stop()
        self.cam = None
        self.cam_btn.configure(text="📷 Start Camera", bg=PANEL2, fg=FG)
        self.last_out = None
        self.prev_frame = None
        if self.full is not None:
            self.schedule_render()
        else:
            self.canvas.itemconfigure(self.img_item, image="")
            self.show_placeholder()
        self.status.set("Live source stopped.")

    def process_live(self, frame):
        p = self.params()
        out, info = ops.pipeline(frame, p, f=1.0, seed=None)
        if p["motion"]:
            out, n = ops.motion_detect(self.prev_frame, frame, out, p["motion_sens"], p["min_area"])
            info["motion"] = n
            info["steps"].append(f"Motion detection: {n} region(s)")
        self.prev_frame = frame
        return out, info

    def camera_tick(self):
        if not self.cam:
            return
        fid, frame = self.cam.latest()
        if frame is not None and fid != self.cam_last_id:
            self.cam_last_id = fid
            if self.mirror.get() and not self.cam.is_file:
                frame = cv2.flip(frame, 1)
            self.cam_frame = frame
            t0 = time.perf_counter()
            try:
                out, info = self.process_live(frame)
            except Exception as ex:
                self.status.set(f"Error: {ex}")
                out, info = frame, {}
            dt = (time.perf_counter() - t0) * 1000
            self.last_out = out
            if self.writer is not None:
                self.writer.write(out if out.shape[1::-1] == self.rec_size
                                  else cv2.resize(out, self.rec_size))
            self.fps_n += 1
            now = time.time()
            if now - self.fps_t >= 1.0:
                self.fps = self.fps_n / (now - self.fps_t)
                self.fps_t, self.fps_n = now, 0
            self.redisplay()
            self.update_info(out, info, dt)
        elif self.cam.fails > 60:
            self.stop_camera()
            messagebox.showwarning(APP_NAME, "The camera stopped sending frames (disconnected?).")
            return
        self.root.after(10, self.camera_tick)

    def capture(self):
        if not self.cam or self.cam_frame is None:
            self.status.set("Start the camera or a video first to capture a frame.")
            return
        frame = self.cam_frame.copy()
        self.stop_camera()
        self.path = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.full = None
        self.set_source(frame, push_undo=False, keep_params=True)
        self.status.set("Frame captured — your live settings are kept; keep editing, then Export.")

    # ------------------------------------------------------- self timer
    def start_timer(self):
        if self.timer_left:
            return
        if not self.cam and self.full is None:
            self.status.set("Open an image or start the camera first.")
            return
        self.timer_left = 3
        self._timer_tick()

    def _timer_tick(self):
        if self.timer_left <= 0:
            self.canvas.delete("timer")
            self.root.after(50, self.save_snapshot)
            return
        self.draw_timer()
        self.timer_left -= 1
        self.root.after(1000, self._timer_tick)

    def draw_timer(self):
        self.canvas.delete("timer")
        if self.timer_left > 0:
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.canvas.create_text(cw // 2 + 3, ch // 2 + 3, text=str(self.timer_left), fill="black",
                                    font=("Segoe UI Black", 120), tags="timer")
            self.canvas.create_text(cw // 2, ch // 2, text=str(self.timer_left), fill="white",
                                    font=("Segoe UI Black", 120), tags="timer")

    def save_snapshot(self):
        try:
            os.makedirs(SNAP_DIR, exist_ok=True)
            out = self.last_out if self.cam else self.render_full()
            path = os.path.join(SNAP_DIR, time.strftime("snap_%Y%m%d_%H%M%S.png"))
            ops.imwrite_any(path, out)
        except Exception as ex:
            messagebox.showerror(APP_NAME, f"Snapshot failed:\n{ex}")
            return
        self.canvas.create_rectangle(0, 0, self.canvas.winfo_width(), self.canvas.winfo_height(),
                                     fill="white", outline="", tags="flash")
        self.root.after(120, lambda: self.canvas.delete("flash"))
        self.status.set(f"📸 Snapshot saved → {path}")

    def open_snap_dir(self):
        os.makedirs(SNAP_DIR, exist_ok=True)
        os.startfile(SNAP_DIR)

    # ------------------------------------------------------------ record
    def toggle_record(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            self.rec_btn.configure(text="⏺ Record", bg=PANEL2, fg=FG)
            self.status.set(f"Video saved: {self.rec_path}")
            return
        if not self.cam or self.last_out is None:
            messagebox.showinfo(APP_NAME, "Start the camera or a video first, then record the "
                                          "edited live video.")
            return
        path = filedialog.asksaveasfilename(title="Save edited video", defaultextension=".mp4",
                                            filetypes=[("MP4 video", "*.mp4"), ("AVI video", "*.avi")])
        if not path:
            return
        fourcc = cv2.VideoWriter_fourcc(*("XVID" if path.lower().endswith(".avi") else "mp4v"))
        h, w = self.last_out.shape[:2]
        self.rec_size = (w, h)
        self.writer = cv2.VideoWriter(path, fourcc, max(10.0, min(30.0, self.fps or 20.0)), (w, h))
        if not self.writer.isOpened():
            self.writer = None
            messagebox.showerror(APP_NAME, "Could not create the video file.")
            return
        self.rec_path = path
        self.rec_btn.configure(text="⏹ Stop Rec", bg=DANGER, fg="white")
        self.status.set(f"Recording edited video → {path}")

    # ------------------------------------------------------------ export
    def export(self):
        if self.cam:
            out = self.last_out
            if out is None:
                return
        elif self.full is None:
            messagebox.showinfo(APP_NAME, "Open an image or start the camera first.")
            return
        else:
            out = None
        base = os.path.splitext(os.path.basename(self.path))[0] + "_edited" if self.path else "edited"
        path = filedialog.asksaveasfilename(
            title="Export image", initialfile=base, defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp"),
                       ("TIFF", "*.tif"), ("WebP", "*.webp")])
        if not path:
            return
        try:
            if out is None:
                self.status.set("Rendering at full resolution…")
                self.root.update_idletasks()
                out = self.render_full()
            ops.imwrite_any(path, out)
        except Exception as ex:
            messagebox.showerror(APP_NAME, f"Export failed:\n{ex}")
            return
        self.status.set(f"Exported {out.shape[1]}×{out.shape[0]} → {path}")

    # ------------------------------------------------- batch & settings
    def batch_process(self, src_dir=None, dst_dir=None):
        src_dir = src_dir or filedialog.askdirectory(title="Folder with images to process")
        if not src_dir:
            return 0
        dst_dir = dst_dir or filedialog.askdirectory(title="Folder to save the edited images")
        if not dst_dir:
            return 0
        files = [f for f in sorted(os.listdir(src_dir)) if f.lower().endswith(IMG_EXT)]
        if not files:
            messagebox.showinfo(APP_NAME, "No images found in that folder.")
            return 0
        p = self.params()
        done = 0
        for i, fn in enumerate(files, 1):
            self.status.set(f"Batch: {i}/{len(files)}  {fn}")
            self.root.update()
            img = ops.imread_any(os.path.join(src_dir, fn))
            if img is None:
                continue
            out = self.render_full(img, p)
            name, ext = os.path.splitext(fn)
            ops.imwrite_any(os.path.join(dst_dir, f"{name}_edited{ext.lower()}"), out)
            done += 1
        self.status.set(f"Batch finished: {done}/{len(files)} images saved to {dst_dir}")
        return done

    def save_settings(self):
        path = filedialog.asksaveasfilename(title="Save settings", defaultextension=".json",
                                            filetypes=[("Editor settings", "*.json")])
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.params(), fh, indent=2)
            self.status.set(f"Settings saved → {path}")

    def load_settings(self, path=None):
        path = path or filedialog.askopenfilename(title="Load settings",
                                                  filetypes=[("Editor settings", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            vals = {k: type(ops.DEFAULTS[k])(v) for k, v in data.items() if k in ops.DEFAULTS}
        except Exception as ex:
            messagebox.showerror(APP_NAME, f"Could not load settings:\n{ex}")
            return
        self.set_values(vals)
        self.highlight_preset(None)
        self.status.set(f"Settings loaded from {os.path.basename(path)}")

    def show_help(self):
        messagebox.showinfo(f"{APP_NAME} — help", HELP_TEXT)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)

    def on_escape(self):
        if self.tool:
            self.cancel_tool()
        elif self.fullscreen:
            self.toggle_fullscreen()

    # ------------------------------------------------------ crop / persp
    def _prepare_tool(self, tool):
        if self.cam or self.full is None:
            messagebox.showinfo(APP_NAME, "Open or capture an image first.")
            return False
        if self.is_dirty():
            self.bake()
            self.render()
        self.tool, self.tool_pts = tool, []
        self.canvas.delete("tool")
        return True

    def start_crop(self):
        if self._prepare_tool("crop"):
            self.status.set("CROP: drag a rectangle on the image (Esc to cancel).")

    def start_persp(self):
        if self._prepare_tool("persp"):
            self.status.set("PERSPECTIVE: click the 4 corners of the document/object (Esc to cancel).")

    def cancel_tool(self):
        if self.tool:
            self.status.set("Tool cancelled.")
        self.tool, self.tool_pts = None, []
        self.canvas.delete("tool")

    def canvas_to_full(self, x, y):
        ox, oy, sc = self.view
        h, w = self.full.shape[:2]
        fx = (x - ox) / sc / self.pscale
        fy = (y - oy) / sc / self.pscale
        return min(max(fx, 0), w - 1), min(max(fy, 0), h - 1)

    def on_press(self, e):
        if self.tool == "crop":
            self.tool_pts = [(e.x, e.y)]
            self.canvas.delete("tool")
            self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=ACCENT, width=2, dash=(4, 2),
                                         tags=("tool", "croprect"))
        elif self.tool == "persp":
            self.tool_pts.append((e.x, e.y))
            r = 5
            self.canvas.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, fill=ACCENT, outline="white",
                                    tags="tool")
            if len(self.tool_pts) > 1:
                self.canvas.create_line(*self.tool_pts[-2], *self.tool_pts[-1], fill=ACCENT, width=2,
                                        tags="tool")
            if len(self.tool_pts) == 4:
                self.canvas.create_line(*self.tool_pts[-1], *self.tool_pts[0], fill=ACCENT, width=2,
                                        tags="tool")
                self.root.after(150, self.finish_persp)
            else:
                self.status.set(f"PERSPECTIVE: {len(self.tool_pts)}/4 corners selected.")

    def on_drag(self, e):
        if self.tool == "crop" and self.tool_pts:
            x0, y0 = self.tool_pts[0]
            self.canvas.coords("croprect", x0, y0, e.x, e.y)

    def on_release(self, e):
        if self.tool != "crop" or not self.tool_pts:
            return
        (x0, y0), (x1, y1) = self.canvas_to_full(*self.tool_pts[0]), self.canvas_to_full(e.x, e.y)
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        self.cancel_tool()
        if x1 - x0 < 4 or y1 - y0 < 4:
            self.status.set("Crop area too small — try again.")
            return
        self.set_source(self.full[y0:y1 + 1, x0:x1 + 1].copy(), keep_params=True)
        self.status.set(f"Cropped to {x1 - x0 + 1}×{y1 - y0 + 1}.")

    def finish_persp(self):
        pts = [self.canvas_to_full(x, y) for x, y in self.tool_pts]
        self.cancel_tool()
        out = ops.perspective_correct(self.full, pts)
        self.set_source(out, keep_params=True)
        self.status.set(f"Perspective corrected → {out.shape[1]}×{out.shape[0]}.")

    # -------------------------------------------------------------- exit
    def on_close(self):
        try:
            if self.writer is not None:
                self.writer.release()
            if self.cam:
                self.cam.stop()
        finally:
            self.root.destroy()


def main():
    try:  # crisp rendering on high-DPI Windows displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    app = App(root)
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):   # "Open with…" / drag onto .exe
        arg = sys.argv[1]
        if arg.lower().endswith(IMG_EXT):
            root.after(200, lambda: app.load_image_path(arg))
        else:
            root.after(200, lambda: app.start_source(arg))
    root.mainloop()


if __name__ == "__main__":
    main()
