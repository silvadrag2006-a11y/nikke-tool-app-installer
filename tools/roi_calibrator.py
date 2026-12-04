"""Visual ROI Calibrator & Live Test Bench for NIKKE PC Automation."""

from __future__ import annotations

import json
import shutil
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.window_capture import WindowCapturer, normalize_resolution, slice_roi
from core.config_loader import ConfigManager
from core.ocr.ocr_engine import OcrEngine
from core.vision.matcher import check_button_active, check_red_dot, match_template


def validate_roi_box(box: list[int], width: int = 1280, height: int = 720) -> tuple[bool, str]:
    """Validate [x1, y1, x2, y2] bounds against target resolution."""
    if len(box) != 4:
        return False, "Box must have 4 integers [x1, y1, x2, y2]."
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return False, f"Box {box} exceeds target resolution {width}x{height}."
    if x2 <= x1 or y2 <= y1:
        return False, f"Box {box} has non-positive width or height."
    return True, "OK"


def save_selectors_with_backup(
    selectors_data: dict[str, Any],
    target_path: Path,
    backup_dir: Path | None = None,
) -> Path | None:
    """Save selectors_roi.json after creating a timestamped backup if the file exists."""
    backup_path: Path | None = None
    if target_path.exists():
        b_dir = backup_dir or target_path.parent
        b_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = b_dir / f"{target_path.stem}.{stamp}.bak.json"
        shutil.copy2(target_path, backup_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as fh:
        json.dump(selectors_data, fh, ensure_ascii=False, indent=2)
    return backup_path


class RoiCalibratorApp:
    """Tkinter GUI for inspecting, drawing, nudging, and live-testing ROIs."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("NIKKE PC - ROI Calibrator & Live Test Bench")

        self.cfg = ConfigManager(ROOT_DIR)
        self.settings = self.cfg.load_settings()
        self.selectors_path = ROOT_DIR / "config" / "selectors_roi.json"
        self.selectors = self.cfg.load_selectors_roi()

        self.target_w = int(self.settings["window"]["target_resolution"]["width"])
        self.target_h = int(self.settings["window"]["target_resolution"]["height"])
        self.capturer = WindowCapturer(
            title_pattern=self.settings["window"]["title_pattern"],
            target_width=self.target_w,
            target_height=self.target_h,
        )
        self.ocr_engine = OcrEngine()

        self.current_frame: np.ndarray = np.zeros((self.target_h, self.target_w, 3), dtype=np.uint8)
        self.display_scale = 0.75  # 1280x720 -> 960x540 canvas
        self.photo_image: ImageTk.PhotoImage | None = None
        self.drag_start: tuple[int, int] | None = None
        self.selected_kind: str = "roi"  # "anchor" or "roi"
        self.selected_key: str | None = None

        self._build_ui()
        self._load_initial_frame()
        self._refresh_screen_list()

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

        # Frame controls
        frame_btns = ttk.LabelFrame(panel, text="Frame Source", padding=6)
        frame_btns.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(frame_btns, text="Grab NIKKE (WGC)", command=self._grab_live).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame_btns, text="Load PNG", command=self._load_png).pack(side=tk.LEFT, padx=2)

        # Screen selector
        scr_frame = ttk.LabelFrame(panel, text="Screen", padding=6)
        scr_frame.pack(fill=tk.X, pady=(0, 6))
        self.screen_var = tk.StringVar()
        self.screen_combo = ttk.Combobox(scr_frame, textvariable=self.screen_var, state="readonly")
        self.screen_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.screen_combo.bind("<<ComboboxSelected>>", lambda _: self._refresh_item_list())
        ttk.Button(scr_frame, text="+ Screen", command=self._add_screen).pack(side=tk.LEFT, padx=(4, 0))

        # Items list
        list_frame = ttk.LabelFrame(panel, text="Anchors & ROIs", padding=6)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.item_list = tk.Listbox(list_frame, height=10)
        self.item_list.pack(fill=tk.BOTH, expand=True)
        self.item_list.bind("<<ListboxSelect>>", self._on_select_item)

        btn_row = ttk.Frame(list_frame)
        btn_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(btn_row, text="+ Anchor", command=lambda: self._add_item("anchor")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="+ ROI", command=lambda: self._add_item("roi")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Delete", command=self._delete_item).pack(side=tk.RIGHT, padx=2)

        # Properties
        prop_frame = ttk.LabelFrame(panel, text="Selected Properties (Arrow=Move 1px)", padding=6)
        prop_frame.pack(fill=tk.X, pady=(0, 6))
        self.name_var = tk.StringVar()
        self.purpose_var = tk.StringVar(value="template_search")
        self.asset_var = tk.StringVar()
        self.box_var = tk.StringVar(value="100, 100, 220, 160")

        ttk.Label(prop_frame, text="Name:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(prop_frame, textvariable=self.name_var).grid(row=0, column=1, sticky=tk.EW, pady=1)
        ttk.Label(prop_frame, text="Purpose:").grid(row=1, column=0, sticky=tk.W)
        ttk.Combobox(
            prop_frame,
            textvariable=self.purpose_var,
            values=["ocr_text", "ocr_number", "template_search", "red_dot_check", "gem_icon_check"],
            state="readonly",
        ).grid(row=1, column=1, sticky=tk.EW, pady=1)
        ttk.Label(prop_frame, text="Asset Key:").grid(row=2, column=0, sticky=tk.W)
        ttk.Entry(prop_frame, textvariable=self.asset_var).grid(row=2, column=1, sticky=tk.EW, pady=1)
        ttk.Label(prop_frame, text="Box [x1,y1,x2,y2]:").grid(row=3, column=0, sticky=tk.W)
        ttk.Entry(prop_frame, textvariable=self.box_var).grid(row=3, column=1, sticky=tk.EW, pady=1)
        prop_frame.columnconfigure(1, weight=1)
        ttk.Button(prop_frame, text="Apply Changes", command=self._apply_item_changes).grid(
            row=4, column=0, columnspan=2, sticky=tk.EW, pady=(4, 0)
        )

        # Live Test Bench
        test_frame = ttk.LabelFrame(panel, text="Live Test Bench", padding=6)
        test_frame.pack(fill=tk.X, pady=(0, 6))
        t_btns = ttk.Frame(test_frame)
        t_btns.pack(fill=tk.X)
        ttk.Button(t_btns, text="Test Template", command=self._test_template).pack(side=tk.LEFT, padx=2)
        ttk.Button(t_btns, text="Test OCR", command=self._test_ocr).pack(side=tk.LEFT, padx=2)
        ttk.Button(t_btns, text="Test RedDot/Btn", command=self._test_indicators).pack(side=tk.LEFT, padx=2)
        self.test_out = tk.Label(test_frame, text="Ready.", anchor=tk.W, justify=tk.LEFT, wraplength=330)
        self.test_out.pack(fill=tk.X, pady=(4, 0))

        ttk.Button(panel, text="Save selectors_roi.json (with Backup)", command=self._save_all).pack(
            fill=tk.X, pady=(4, 0)
        )

        # Keyboard nudging
        for key, dx, dy in [("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)]:
            self.root.bind(f"<{key}>", lambda _e, x=dx, y=dy: self._nudge(x, y, resize=False))
            self.root.bind(f"<Shift-{key}>", lambda _e, x=dx, y=dy: self._nudge(x, y, resize=True))

    def _load_initial_frame(self) -> None:
        sample = ROOT_DIR / "logs" / "spike_test_capture.png"
        if sample.exists():
            img = cv2.imread(str(sample))
            if img is not None:
                self.current_frame = normalize_resolution(img, self.target_w, self.target_h)
        self._redraw_canvas()

    def _grab_live(self) -> None:
        try:
            self.current_frame = self.capturer.grab_frame()
            self._redraw_canvas()
            self.test_out.config(text="Grabbed live frame via WGC.")
        except Exception as exc:
            messagebox.showerror("Capture Error", str(exc))

    def _load_png(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("PNG Images", "*.png"), ("All Files", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Load Error", "Failed to read selected image.")
            return
        self.current_frame = normalize_resolution(img, self.target_w, self.target_h)
        self._redraw_canvas()

    def _refresh_screen_list(self) -> None:
        screens = list(self.selectors.get("screens", {}).keys())
        self.screen_combo["values"] = screens
        if screens and not self.screen_var.get():
            self.screen_var.set(screens[0])
        self._refresh_item_list()

    def _add_screen(self) -> None:
        name = tk.simpledialog.askstring("New Screen", "Enter screen_name (e.g. advise, simulation_room):")
        if not name:
            return
        name = name.strip()
        self.selectors.setdefault("screens", {}).setdefault(name, {"anchors": [], "rois": {}})
        self.screen_var.set(name)
        self._refresh_screen_list()

    def _refresh_item_list(self) -> None:
        self.item_list.delete(0, tk.END)
        scr = self.selectors.get("screens", {}).get(self.screen_var.get(), {})
        for anc in scr.get("anchors", []):
            self.item_list.insert(tk.END, f"[ANCHOR] {anc['name']}")
        for rname in scr.get("rois", {}):
            self.item_list.insert(tk.END, f"[ROI] {rname}")
        self._redraw_canvas()

    def _parse_box(self) -> list[int] | None:
        try:
            parts = [int(p.strip()) for p in self.box_var.get().split(",")]
            ok, msg = validate_roi_box(parts, self.target_w, self.target_h)
            if not ok:
                messagebox.showwarning("Invalid Box", msg)
                return None
            return parts
        except ValueError:
            messagebox.showwarning("Invalid Box", "Box must be 4 comma-separated integers.")
            return None

    def _on_select_item(self, _event: object = None) -> None:
        sel = self.item_list.curselection()
        if not sel:
            return
        label = self.item_list.get(sel[0])
        scr = self.selectors["screens"][self.screen_var.get()]
        if label.startswith("[ANCHOR] "):
            self.selected_kind = "anchor"
            self.selected_key = label.replace("[ANCHOR] ", "", 1)
            for anc in scr["anchors"]:
                if anc["name"] == self.selected_key:
                    self.name_var.set(anc["name"])
                    self.asset_var.set(anc["asset_key"])
                    self.box_var.set(", ".join(map(str, anc["box"])))
                    break
        else:
            self.selected_kind = "roi"
            self.selected_key = label.replace("[ROI] ", "", 1)
            roi = scr["rois"][self.selected_key]
            self.name_var.set(self.selected_key)
            self.purpose_var.set(roi["purpose"])
            self.asset_var.set(roi.get("asset_key", ""))
            self.box_var.set(", ".join(map(str, roi["box"])))
        self._redraw_canvas()

    def _add_item(self, kind: str) -> None:
        scr_name = self.screen_var.get()
        if not scr_name:
            return
        scr = self.selectors["screens"][scr_name]
        if kind == "anchor":
            idx = len(scr["anchors"]) + 1
            scr["anchors"].append(
                {"name": f"anchor_{idx}", "asset_key": "anchors/sample.png", "box": [100, 100, 200, 160]}
            )
        else:
            idx = len(scr["rois"]) + 1
            scr["rois"][f"roi_{idx}"] = {"box": [300, 300, 500, 360], "purpose": "ocr_text"}
        self._refresh_item_list()

    def _delete_item(self) -> None:
        if not self.selected_key:
            return
        scr = self.selectors["screens"][self.screen_var.get()]
        if self.selected_kind == "anchor":
            scr["anchors"] = [a for a in scr["anchors"] if a["name"] != self.selected_key]
        else:
            scr["rois"].pop(self.selected_key, None)
        self.selected_key = None
        self._refresh_item_list()

    def _apply_item_changes(self) -> None:
        if not self.selected_key:
            return
        box = self._parse_box()
        if box is None:
            return
        scr = self.selectors["screens"][self.screen_var.get()]
        new_name = self.name_var.get().strip()
        if self.selected_kind == "anchor":
            for anc in scr["anchors"]:
                if anc["name"] == self.selected_key:
                    anc["name"] = new_name
                    anc["asset_key"] = self.asset_var.get().strip()
                    anc["box"] = box
                    self.selected_key = new_name
                    break
        else:
            scr["rois"].pop(self.selected_key, None)
            entry: dict[str, Any] = {"box": box, "purpose": self.purpose_var.get()}
            if self.asset_var.get().strip():
                entry["asset_key"] = self.asset_var.get().strip()
            scr["rois"][new_name] = entry
            self.selected_key = new_name
        self._refresh_item_list()

    def _nudge(self, dx: int, dy: int, resize: bool) -> None:
        if not self.selected_key:
            return
        box = self._parse_box()
        if box is None:
            return
        if resize:
            box[2] = max(box[0] + 4, min(self.target_w, box[2] + dx))
            box[3] = max(box[1] + 4, min(self.target_h, box[3] + dy))
        else:
            w, h = box[2] - box[0], box[3] - box[1]
            nx1 = max(0, min(self.target_w - w, box[0] + dx))
            ny1 = max(0, min(self.target_h - h, box[1] + dy))
            box = [nx1, ny1, nx1 + w, ny1 + h]
        self.box_var.set(", ".join(map(str, box)))
        self._apply_item_changes()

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
            self.box_var.set(f"{nx1}, {ny1}, {nx2}, {ny2}")
            self._redraw_canvas(preview_box=[nx1, ny1, nx2, ny2])

    def _on_mouse_up(self, _event: tk.Event) -> None:
        self.drag_start = None
        if self.selected_key:
            self._apply_item_changes()

    def _redraw_canvas(self, preview_box: list[int] | None = None) -> None:
        vis = self.current_frame.copy()
        scr = self.selectors.get("screens", {}).get(self.screen_var.get(), {})
        for anc in scr.get("anchors", []):
            x1, y1, x2, y2 = anc["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, anc["name"], (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for rname, roi in scr.get("rois", {}).items():
            x1, y1, x2, y2 = roi["box"]
            color = (0, 255, 255) if rname == self.selected_key else (255, 200, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, rname, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if preview_box:
            x1, y1, x2, y2 = preview_box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        cw = int(self.target_w * self.display_scale)
        ch = int(self.target_h * self.display_scale)
        pil_img = Image.fromarray(rgb).resize((cw, ch), Image.Resampling.BILINEAR)
        self.photo_image = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)

    def _test_template(self) -> None:
        box = self._parse_box()
        if box is None:
            return
        asset_rel = self.asset_var.get().strip()
        asset_path = ROOT_DIR / "assets" / f"resolution_{self.target_w}x{self.target_h}" / asset_rel
        if not asset_rel or not asset_path.exists():
            self.test_out.config(text=f"Asset not found: {asset_path}")
            return
        tmpl = cv2.imread(str(asset_path))
        roi_img = slice_roi(self.current_frame, box)
        res = match_template(roi_img, tmpl, threshold=self.settings["vision"]["template_threshold"])
        self.test_out.config(text=f"Template: found={res.found} | score={res.score:.4f}")

    def _test_ocr(self) -> None:
        box = self._parse_box()
        if box is None:
            return
        roi_img = slice_roi(self.current_frame, box)
        is_num = self.purpose_var.get() == "ocr_number"
        res = self.ocr_engine.read_roi(roi_img, is_number=is_num)
        self.test_out.config(text=f"OCR: '{res.text}' (conf={res.confidence:.2f})")

    def _test_indicators(self) -> None:
        box = self._parse_box()
        if box is None:
            return
        roi_img = slice_roi(self.current_frame, box)
        has_dot, ratio = check_red_dot(roi_img)
        active, sat = check_button_active(roi_img)
        self.test_out.config(text=f"RedDot={has_dot} ({ratio:.3f}) | BtnActive={active} (sat={sat:.1f})")

    def _save_all(self) -> None:
        bak = save_selectors_with_backup(self.selectors, self.selectors_path)
        msg = f"Saved to {self.selectors_path}"
        if bak:
            msg += f"\nBackup: {bak.name}"
        messagebox.showinfo("Saved", msg)


def main() -> int:
    import tkinter.simpledialog  # noqa: F401 - ensure dialog submodule is loaded

    root = tk.Tk()
    RoiCalibratorApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
