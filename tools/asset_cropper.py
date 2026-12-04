"""Asset Cropper & Normalizer for NIKKE PC Automation (Zoom + Pixel Grid + Self-Check)."""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.window_capture import WindowCapturer, normalize_resolution, slice_roi
from core.config_loader import ConfigManager
from core.vision.matcher import match_template

ASSET_CATEGORIES = ("anchors", "buttons", "indicators", "buffs_icons")


def build_asset_filename(feature: str, kind: str, detail: str) -> str:
    """Format asset filename as [tinh_nang]_[loai]_[ten_mo_ta].png."""
    parts = [p.strip().lower().replace(" ", "_") for p in (feature, kind, detail) if p.strip()]
    stem = "_".join(parts) or "unnamed_asset"
    return f"{stem}.png"


def save_and_verify_asset(
    source_frame: np.ndarray,
    crop_box: list[int],
    dest_path: Path,
    self_check_threshold: float = 0.95,
) -> tuple[bool, float]:
    """Crop, save PNG asset, and verify via template matching against the source frame."""
    crop = slice_roi(source_frame, crop_box)
    if crop.size == 0:
        raise ValueError("Crop region is empty.")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_path), crop)

    saved_tmpl = cv2.imread(str(dest_path))
    res = match_template(source_frame, saved_tmpl, threshold=self_check_threshold)
    return res.found, res.score


class AssetCropperApp:
    """Tkinter GUI for cropping clean template assets with 6x pixel-grid zoom & self-check."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("NIKKE PC - Asset Cropper & Normalizer")

        self.cfg = ConfigManager(ROOT_DIR)
        self.settings = self.cfg.load_settings()
        self.selectors = self.cfg.load_selectors_roi()

        self.target_w = int(self.settings["window"]["target_resolution"]["width"])
        self.target_h = int(self.settings["window"]["target_resolution"]["height"])
        self.assets_root = ROOT_DIR / "assets" / f"resolution_{self.target_w}x{self.target_h}"
        self.capturer = WindowCapturer(
            title_pattern=self.settings["window"]["title_pattern"],
            target_width=self.target_w,
            target_height=self.target_h,
        )

        self.current_frame: np.ndarray = np.zeros((self.target_h, self.target_w, 3), dtype=np.uint8)
        self.display_scale = 0.75
        self.crop_box: list[int] = [100, 100, 180, 160]
        self.drag_start: tuple[int, int] | None = None
        self.main_photo: ImageTk.PhotoImage | None = None
        self.zoom_photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._load_initial_frame()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        cw = int(self.target_w * self.display_scale)
        ch = int(self.target_h * self.display_scale)
        self.canvas = tk.Canvas(main, width=cw, height=ch, bg="#181818", cursor="crosshair")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        panel = ttk.Frame(main, padding=(10, 0, 0, 0), width=360)
        panel.pack(side=tk.RIGHT, fill=tk.Y)

        src_frame = ttk.LabelFrame(panel, text="Source Frame", padding=6)
        src_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(src_frame, text="Grab NIKKE (WGC)", command=self._grab_live).pack(side=tk.LEFT, padx=2)
        ttk.Button(src_frame, text="Open PNG", command=self._load_png).pack(side=tk.LEFT, padx=2)

        roi_frame = ttk.LabelFrame(panel, text="Snap to Existing ROI", padding=6)
        roi_frame.pack(fill=tk.X, pady=(0, 6))
        self.roi_snap_var = tk.StringVar()
        self.roi_combo = ttk.Combobox(roi_frame, textvariable=self.roi_snap_var, state="readonly")
        self.roi_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._populate_roi_choices()
        ttk.Button(roi_frame, text="Snap", command=self._snap_to_roi).pack(side=tk.LEFT, padx=(4, 0))

        zoom_frame = ttk.LabelFrame(panel, text="Zoom Preview (6x Pixel Grid)", padding=6)
        zoom_frame.pack(fill=tk.X, pady=(0, 6))
        self.zoom_canvas = tk.Canvas(zoom_frame, width=260, height=200, bg="#101010")
        self.zoom_canvas.pack()

        meta_frame = ttk.LabelFrame(panel, text="Asset Metadata", padding=6)
        meta_frame.pack(fill=tk.X, pady=(0, 6))
        self.cat_var = tk.StringVar(value=ASSET_CATEGORIES[1])
        self.feat_var = tk.StringVar(value="lobby")
        self.kind_var = tk.StringVar(value="btn")
        self.detail_var = tk.StringVar(value="ark")
        self.box_var = tk.StringVar(value="100, 100, 180, 160")

        ttk.Label(meta_frame, text="Category:").grid(row=0, column=0, sticky=tk.W)
        ttk.Combobox(meta_frame, textvariable=self.cat_var, values=ASSET_CATEGORIES, state="readonly").grid(
            row=0, column=1, sticky=tk.EW, pady=1
        )
        ttk.Label(meta_frame, text="Feature:").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(meta_frame, textvariable=self.feat_var).grid(row=1, column=1, sticky=tk.EW, pady=1)
        ttk.Label(meta_frame, text="Type (btn/anchor):").grid(row=2, column=0, sticky=tk.W)
        ttk.Entry(meta_frame, textvariable=self.kind_var).grid(row=2, column=1, sticky=tk.EW, pady=1)
        ttk.Label(meta_frame, text="Detail:").grid(row=3, column=0, sticky=tk.W)
        ttk.Entry(meta_frame, textvariable=self.detail_var).grid(row=3, column=1, sticky=tk.EW, pady=1)
        ttk.Label(meta_frame, text="Crop Box:").grid(row=4, column=0, sticky=tk.W)
        ttk.Entry(meta_frame, textvariable=self.box_var).grid(row=4, column=1, sticky=tk.EW, pady=1)
        meta_frame.columnconfigure(1, weight=1)

        ttk.Button(panel, text="Save Asset & Self-Check (>=0.95)", command=self._save_asset).pack(
            fill=tk.X, pady=(4, 4)
        )
        self.status_lbl = tk.Label(panel, text="Ready.", anchor=tk.W, justify=tk.LEFT, wraplength=330)
        self.status_lbl.pack(fill=tk.X)

    def _populate_roi_choices(self) -> None:
        choices: list[str] = []
        for sname, sdata in self.selectors.get("screens", {}).items():
            for anc in sdata.get("anchors", []):
                choices.append(f"{sname} :: anchor :: {anc['name']}")
            for rname in sdata.get("rois", {}):
                choices.append(f"{sname} :: roi :: {rname}")
        self.roi_combo["values"] = choices

    def _snap_to_roi(self) -> None:
        val = self.roi_snap_var.get()
        if " :: " not in val:
            return
        sname, kind, name = val.split(" :: ", 2)
        sdata = self.selectors["screens"][sname]
        if kind == "anchor":
            for anc in sdata["anchors"]:
                if anc["name"] == name:
                    self.crop_box = list(anc["box"])
                    break
        else:
            self.crop_box = list(sdata["rois"][name]["box"])
        self.box_var.set(", ".join(map(str, self.crop_box)))
        self._redraw()

    def _load_initial_frame(self) -> None:
        sample = ROOT_DIR / "logs" / "spike_test_capture.png"
        if sample.exists():
            img = cv2.imread(str(sample))
            if img is not None:
                self.current_frame = normalize_resolution(img, self.target_w, self.target_h)
        self._redraw()

    def _grab_live(self) -> None:
        try:
            self.current_frame = self.capturer.grab_frame()
            self._redraw()
            self.status_lbl.config(text="Grabbed live frame via WGC.")
        except Exception as exc:
            messagebox.showerror("Capture Error", str(exc))

    def _load_png(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("PNG Images", "*.png"), ("All Files", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is not None:
            self.current_frame = normalize_resolution(img, self.target_w, self.target_h)
            self._redraw()

    def _on_mouse_down(self, event: tk.Event) -> None:
        self.drag_start = (int(event.x / self.display_scale), int(event.y / self.display_scale))

    def _on_mouse_drag(self, event: tk.Event) -> None:
        if not self.drag_start:
            return
        x1, y1 = self.drag_start
        x2 = max(0, min(self.target_w, int(event.x / self.display_scale)))
        y2 = max(0, min(self.target_h, int(event.y / self.display_scale)))
        nx1, nx2 = sorted((max(0, x1), x2))
        ny1, ny2 = sorted((max(0, y1), y2))
        if nx2 - nx1 >= 4 and ny2 - ny1 >= 4:
            self.crop_box = [nx1, ny1, nx2, ny2]
            self.box_var.set(", ".join(map(str, self.crop_box)))
            self._redraw()

    def _on_mouse_up(self, _event: tk.Event) -> None:
        self.drag_start = None

    def _redraw(self) -> None:
        vis = self.current_frame.copy()
        x1, y1, x2, y2 = self.crop_box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        cw = int(self.target_w * self.display_scale)
        ch = int(self.target_h * self.display_scale)
        self.main_photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((cw, ch), Image.Resampling.BILINEAR))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.main_photo)

        # Draw 6x zoom preview
        crop = slice_roi(self.current_frame, self.crop_box)
        self.zoom_canvas.delete("all")
        if crop.size > 0:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            zw, zh = min(260, crop.shape[1] * 6), min(200, crop.shape[0] * 6)
            zoomed = Image.fromarray(crop_rgb).resize((zw, zh), Image.Resampling.NEAREST)
            self.zoom_photo = ImageTk.PhotoImage(zoomed)
            self.zoom_canvas.create_image(0, 0, anchor=tk.NW, image=self.zoom_photo)

    def _save_asset(self) -> None:
        try:
            box = [int(v.strip()) for v in self.box_var.get().split(",")]
        except ValueError:
            messagebox.showwarning("Invalid Box", "Crop box must be 4 integers.")
            return
        fname = build_asset_filename(self.feat_var.get(), self.kind_var.get(), self.detail_var.get())
        dest = self.assets_root / self.cat_var.get() / fname
        if dest.exists():
            if not messagebox.askyesno("Overwrite?", f"{dest.name} already exists. Overwrite?"):
                return
        ok, score = save_and_verify_asset(self.current_frame, box, dest)
        self.status_lbl.config(text=f"Saved {dest.relative_to(ROOT_DIR)} | Self-Check={ok} (score={score:.4f})")


def main() -> int:
    root = tk.Tk()
    AssetCropperApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
