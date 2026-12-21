"""Interactive dark-themed Reverse: 1999 Database Viewer backed by local Kornblume JSON."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk
import urllib.request
import webbrowser
from pathlib import Path
from tkinter import ttk
from typing import Any

from PIL import Image, ImageTk

from core.autonomous import KornblumeDB, TeamAdvisor
from ui.window_embedder import WindowEmbedder

KORNBLUME_IMG_BASE = "https://raw.githubusercontent.com/windbow27/kornblume/main/public/images"

RARITY_COLORS: dict[str, str] = {
    "6": "#FBBF24",  # Gold
    "5": "#C084FC",  # Purple
    "4": "#38BDF8",  # Sky
    "3": "#94A3B8",  # Slate
    "2": "#64748B",
}

WEB_HUB_LINKS: tuple[tuple[str, str], ...] = (
    ("🌟 Prydwen Characters", "https://www.prydwen.gg/re1999/characters"),
    ("🏆 Prydwen Tier List", "https://www.prydwen.gg/re1999/tier-list"),
    ("📖 Prydwen Guides", "https://www.prydwen.gg/re1999/guides"),
    ("🌼 Kornblume Planner", "https://windbow27.github.io/kornblume/"),
    (
        "📊 Community Sheet (Build/Tier)",
        "https://docs.google.com/spreadsheets/u/0/d/1e46cecjsIb1LO3Ybb6urlVUZKUk8R7yrgG9yXZS8-Ho/htmlview#gid=788820444",
    ),
)


def _find_app_browser() -> str | None:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            return exe
    return None


def _list_visible_top_hwnds() -> set[int]:
    if os.name != "nt":
        return set()
    user32 = ctypes.windll.user32
    hwnds: set[int] = set()

    def _cb(hwnd: int, _lp: int) -> bool:
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0:
            hwnds.add(int(hwnd))
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(_cb), 0)
    return hwnds


def open_web_app_window(url: str) -> str:
    """Open URL in a borderless desktop app-mode Edge/Chrome window (falls back to default browser)."""
    url = url.strip()
    if not url:
        return "empty_url"
    exe = _find_app_browser()
    if exe:
        subprocess.Popen([exe, f"--app={url}"])
        return f"app:{os.path.basename(exe)}"
    webbrowser.open(url)
    return "default_browser"


def build_database_viewer(
    parent: tk.Widget,
    game_dir: Path,
    colors: dict[str, str],
) -> tk.Frame:
    """Create a tabbed Database Viewer inside `parent`."""
    root = tk.Frame(parent, bg=colors["bg"])
    db_dir = game_dir / "knowledge" / "kornblume"
    roster_path = game_dir / "knowledge" / "roster.json"
    meta_path = game_dir / "knowledge" / "meta_teams_seed.json"

    db = KornblumeDB(db_dir)
    owned_by_name: dict[str, dict[str, Any]] = {}
    if roster_path.exists():
        try:
            rraw = json.loads(roster_path.read_text(encoding="utf-8-sig"))
            for c in rraw.get("characters", []):
                if c.get("name"):
                    owned_by_name[str(c["name"]).strip().lower()] = c
        except Exception:
            pass

    nb = ttk.Notebook(root, style="Dark.TNotebook")
    nb.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    # ------------------------------------------------------------------
    # Sub-tab 0: Live Web Hub (embedded right inside the tab frame!)
    # ------------------------------------------------------------------
    tab_web = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_web, text="🌐 Web Hub")

    web_embedder = WindowEmbedder()
    web_proc: dict[str, subprocess.Popen[Any] | None] = {"proc": None}

    bar = tk.Frame(tab_web, bg=colors["card"], padx=6, pady=6, highlightbackground=colors["border"], highlightthickness=1)
    bar.pack(fill=tk.X, padx=4, pady=(4, 2))

    b_row = tk.Frame(bar, bg=colors["card"])
    b_row.pack(fill=tk.X, pady=(0, 4))

    url_row = tk.Frame(bar, bg=colors["card"])
    url_row.pack(fill=tk.X)
    custom_url = tk.StringVar(value="https://www.prydwen.gg/re1999/characters")
    ttk.Entry(url_row, textvariable=custom_url).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
    status_var = tk.StringVar(value="Chọn 1 nguồn để nhúng trực tiếp vào khung bên dưới.")

    web_host = tk.Frame(tab_web, bg="#03050A", highlightbackground=colors["border"], highlightthickness=1)
    web_host.pack(fill=tk.BOTH, expand=True, padx=4, pady=(2, 4))
    web_placeholder = tk.Label(
        web_host,
        text="WEB HUB VIEWPORT\n\nBấm Prydwen / Kornblume / Community Sheet ở trên\nđể nhúng trực tiếp trang web vào ngay đây!",
        bg="#03050A",
        fg=colors["muted"],
        font=("Segoe UI", 11),
        justify=tk.CENTER,
    )
    web_placeholder.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

    def _resize_web(_event: Any = None) -> None:
        if web_embedder.is_embedded and web_embedder.embedded_hwnd:
            cw = max(1, web_host.winfo_width())
            ch = max(1, web_host.winfo_height())
            ctypes.windll.user32.MoveWindow(web_embedder.embedded_hwnd, 0, 0, cw, ch, True)

    web_host.bind("<Configure>", _resize_web)

    def _close_embedded_web() -> None:
        if web_embedder.is_embedded:
            hwnd = web_embedder.embedded_hwnd
            web_embedder.detach()
            if os.name == "nt" and hwnd:
                ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
        proc = web_proc.get("proc")
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        web_proc["proc"] = None
        web_placeholder.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

    def _open_url_embedded(target_url: str, label: str = "") -> None:
        target_url = target_url.strip()
        if not target_url:
            return
        custom_url.set(target_url)
        exe = _find_app_browser()
        if not exe or os.name != "nt":
            how = open_web_app_window(target_url)
            status_var.set(f"Mở ngoài ({how}).")
            return

        _close_embedded_web()
        status_var.set(f"Đang nhúng {label or target_url}...")
        profile_dir = Path(tempfile.gettempdir()) / "game_auto_studio_webhub"
        profile_dir.mkdir(parents=True, exist_ok=True)
        before_hwnds = _list_visible_top_hwnds()

        def _spawn_and_embed() -> None:
            try:
                proc = subprocess.Popen(
                    [exe, f"--app={target_url}", f"--user-data-dir={profile_dir}", "--no-first-run"],
                )
                web_proc["proc"] = proc
                found_hwnd = 0
                for _ in range(30):
                    time.sleep(0.25)
                    new_hwnds = _list_visible_top_hwnds() - before_hwnds
                    if new_hwnds:
                        found_hwnd = next(iter(new_hwnds))
                        break
                if not found_hwnd:
                    root.after(0, lambda: status_var.set(f"Đã mở {label} (không bắt được HWND để nhúng)."))
                    return

                def _do_embed() -> None:
                    web_host.update_idletasks()
                    cw = max(200, web_host.winfo_width())
                    ch = max(150, web_host.winfo_height())
                    ok = web_embedder.embed(found_hwnd, int(web_host.winfo_id()), cw, ch)
                    if ok:
                        web_placeholder.place_forget()
                        _resize_web()
                        status_var.set(f"Đã nhúng {label or target_url} vào khung.")
                    else:
                        status_var.set(f"Không nhúng được {label} (mở dạng cửa sổ rời).")

                root.after(0, _do_embed)
            except Exception as exc:
                root.after(0, lambda: status_var.set(f"Lỗi mở web: {exc}"))

        threading.Thread(target=_spawn_and_embed, daemon=True).start()

    for label, url in WEB_HUB_LINKS:
        short = label.replace("Prydwen ", "").replace(" (Build/Tier)", "")
        ttk.Button(b_row, text=short, command=lambda u=url, l=label: _open_url_embedded(u, l)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

    ttk.Button(url_row, text="Go", command=lambda: _open_url_embedded(custom_url.get(), "Custom URL")).pack(side=tk.LEFT, padx=2)
    ttk.Button(url_row, text="↗ Pop-out", command=lambda: open_web_app_window(custom_url.get())).pack(side=tk.LEFT, padx=2)
    ttk.Button(url_row, text="✕ Close", command=_close_embedded_web).pack(side=tk.LEFT, padx=2)

    tk.Label(bar, textvariable=status_var, bg=colors["card"], fg=colors["green"], font=("Consolas", 8)).pack(anchor=tk.W, pady=(2, 0))
    root.bind("<Destroy>", lambda e: _close_embedded_web() if e.widget is root else None)

    # ------------------------------------------------------------------
    # Sub-tab 1: Arcanists (searchable, filterable + full material card)
    # ------------------------------------------------------------------
    tab_arc = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_arc, text=f"Arcanists ({len(db.arcanists)})")

    fbar = tk.Frame(tab_arc, bg=colors["card"], padx=6, pady=6)
    fbar.pack(fill=tk.X, pady=(4, 4))
    tk.Label(fbar, text="Search:", bg=colors["card"], fg=colors["fg"]).pack(side=tk.LEFT)
    q_var = tk.StringVar()
    ttk.Entry(fbar, textvariable=q_var, width=18).pack(side=tk.LEFT, padx=(4, 8))

    aff_var = tk.StringVar(value="ALL")
    ttk.Combobox(
        fbar,
        textvariable=aff_var,
        values=["ALL", "Star", "Mineral", "Beast", "Plant", "Spirit", "Intellect"],
        width=9,
        state="readonly",
    ).pack(side=tk.LEFT, padx=(0, 6))

    rar_var = tk.StringVar(value="ALL")
    ttk.Combobox(
        fbar,
        textvariable=rar_var,
        values=["ALL", "6", "5", "4", "3", "2"],
        width=5,
        state="readonly",
    ).pack(side=tk.LEFT, padx=(0, 6))

    owned_only = tk.BooleanVar(value=False)
    tk.Checkbutton(
        fbar,
        text="Owned",
        variable=owned_only,
        bg=colors["card"],
        fg=colors["fg"],
        selectcolor=colors["panel"],
        activebackground=colors["card"],
        activeforeground=colors["fg"],
    ).pack(side=tk.LEFT)

    split = tk.PanedWindow(tab_arc, orient=tk.VERTICAL, bg=colors["bg"], sashwidth=6)
    split.pack(fill=tk.BOTH, expand=True)

    list_wrap = tk.Frame(split, bg=colors["card"])
    arc_tree = ttk.Treeview(
        list_wrap,
        columns=("name", "rarity", "afflatus", "owned", "build"),
        show="headings",
        height=11,
    )
    for col, title, w in [
        ("name", "Name", 180),
        ("rarity", "★", 42),
        ("afflatus", "Afflatus", 90),
        ("owned", "Owned", 65),
        ("build", "Insight/Lv", 120),
    ]:
        arc_tree.heading(col, text=title)
        arc_tree.column(col, width=w, anchor=tk.W)
    for r_key, r_color in RARITY_COLORS.items():
        arc_tree.tag_configure(f"r_{r_key}", foreground=r_color)
    a_scr = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=arc_tree.yview)
    arc_tree.configure(yscrollcommand=a_scr.set)
    arc_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    a_scr.pack(side=tk.RIGHT, fill=tk.Y)
    split.add(list_wrap)

    # Bottom visual card: Portrait image on the left + structured details on the right
    detail_card = tk.Frame(split, bg="#050810", padx=8, pady=8)
    portrait_lbl = tk.Label(
        detail_card,
        text="No Image",
        bg="#0B1120",
        fg=colors["muted"],
        width=18,
        height=10,
        highlightbackground=colors["border"],
        highlightthickness=1,
    )
    portrait_lbl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
    detail_txt = tk.Text(detail_card, bg="#050810", fg="#E2E8F0", font=("Consolas", 10), wrap=tk.WORD, height=11, borderwidth=0)
    detail_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    split.add(detail_card)

    img_cache_dir = game_dir.parent.parent / "logs" / "image_cache"
    img_cache_dir.mkdir(parents=True, exist_ok=True)
    photo_holder: dict[str, Any] = {"photo": None, "req_id": 0}

    def _load_portrait_async(arc_id: Any, name: str) -> None:
        photo_holder["req_id"] += 1
        cur_req = photo_holder["req_id"]
        if not arc_id:
            portrait_lbl.config(image="", text=name)
            return
        cache_file = img_cache_dir / f"arc_{arc_id}.webp"

        def _worker() -> None:
            try:
                if not cache_file.exists():
                    for folder in ("i2", "icon"):
                        url = f"{KORNBLUME_IMG_BASE}/arcanists/{folder}/{arc_id}.webp"
                        try:
                            req = urllib.request.Request(url, headers={"User-Agent": "r1999-studio"})
                            raw = urllib.request.urlopen(req, timeout=10).read()
                            cache_file.write_bytes(raw)
                            break
                        except Exception:
                            continue
                if not cache_file.exists():
                    return
                im = Image.open(cache_file).convert("RGBA")
                im.thumbnail((135, 185), Image.Resampling.LANCZOS)
                tk_img = ImageTk.PhotoImage(im)

                def _apply() -> None:
                    if photo_holder["req_id"] != cur_req or not portrait_lbl.winfo_exists():
                        return
                    photo_holder["photo"] = tk_img
                    portrait_lbl.config(image=tk_img, text="", width=140, height=190)

                root.after(0, _apply)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_arcanists(*_args: Any) -> None:
        arc_tree.delete(*arc_tree.get_children())
        q = q_var.get().strip().lower()
        af = aff_var.get()
        rr = rar_var.get()
        oo = owned_only.get()
        for a in sorted(db.arcanists, key=lambda x: (-int(x.get("Rarity", 0) or 0), str(x.get("Name", "")))):
            name = str(a.get("Name", ""))
            aff = str(a.get("Afflatus", ""))
            rar = str(a.get("Rarity", ""))
            own = owned_by_name.get(name.lower())
            if q and q not in name.lower():
                continue
            if af != "ALL" and aff.lower() != af.lower():
                continue
            if rr != "ALL" and rar != rr:
                continue
            if oo and own is None:
                continue
            build_str = f"I{own.get('insight', 0)} Lv.{own.get('level', 1)}" if own else "-"
            tag = f"r_{rar}" if rar in RARITY_COLORS else ""
            arc_tree.insert("", tk.END, values=(name, rar, aff, "YES" if own else "-", build_str), tags=(tag,) if tag else ())

    def _on_select_arc(_event: Any) -> None:
        sel = arc_tree.selection()
        if not sel:
            return
        name = str(arc_tree.item(sel[0], "values")[0])
        arc = db.get_arcanist(name)
        if not arc:
            return
        _load_portrait_async(arc.get("Id"), name)
        own = owned_by_name.get(name.lower())
        lines = [
            f"{arc['Name']}  ({arc.get('Rarity')}★ {arc.get('Afflatus')})",
            f"Released: {arc.get('IsReleased', True)}  |  Owned: {'YES' if own else 'NO'}",
        ]
        if own:
            lines.append(
                f"My Progress: Insight {own.get('insight', 0)}, Lv.{own.get('level', 1)}, "
                f"Res Lv.{own.get('resonance_lv', 0)}, Psychube Lv.{own.get('psychube_lv', 0)}"
            )
            if own.get("roles"):
                lines.append(f"Roles: {', '.join(str(r) for r in own['roles'])}")
        lines.append("\n-- Insight Materials --")
        for ins in arc.get("Insight", []):
            pairs = ", ".join(f"{m} x{q}" for m, q in zip(ins.get("Material", []), ins.get("Quantity", [])))
            lines.append(f"  I{ins.get('Id')}: {pairs}")
        euph = arc.get("Euphoria", [])
        if euph:
            lines.append("\n-- Euphoria Materials --")
            for ep in euph:
                pairs = ", ".join(f"{m} x{q}" for m, q in zip(ep.get("Material", []), ep.get("Quantity", [])))
                lines.append(f"  E{ep.get('Id')}: {pairs}")
        detail_txt.delete("1.0", tk.END)
        detail_txt.insert("1.0", "\n".join(lines))

    arc_tree.bind("<<TreeviewSelect>>", _on_select_arc)
    q_var.trace_add("write", _refresh_arcanists)
    aff_var.trace_add("write", _refresh_arcanists)
    rar_var.trace_add("write", _refresh_arcanists)
    owned_only.trace_add("write", _refresh_arcanists)
    _refresh_arcanists()

    # ------------------------------------------------------------------
    # Sub-tab 2: Teams / Meta
    # ------------------------------------------------------------------
    tab_team = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_team, text="Teams / Meta")
    team_txt = tk.Text(tab_team, bg="#050810", fg="#E2E8F0", font=("Consolas", 9), wrap=tk.WORD)
    team_txt.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
    if roster_path.exists() and meta_path.exists():
        try:
            adv = TeamAdvisor.from_files(roster_path, meta_path)
            recs = adv.recommend(content_tag="general")
            for r in recs:
                team_txt.insert(
                    tk.END,
                    f"=== {r.name} [{r.match_status}] (Score: {r.score}) ===\n"
                    f"  Members: {', '.join(r.members)}\n"
                    f"  Missing core: {', '.join(r.missing_core) or 'None'}\n"
                    f"  Notes: {r.notes}\n\n",
                )
        except Exception as exc:
            team_txt.insert(tk.END, f"Failed to load teams: {exc}\n")
    else:
        team_txt.insert(tk.END, "No roster.json or meta_teams_seed.json found.\n")

    # ------------------------------------------------------------------
    # Sub-tab 3: Items & Crafting Formulas
    # ------------------------------------------------------------------
    tab_item = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_item, text=f"Items ({len(db.items)})")
    item_tree = ttk.Treeview(tab_item, columns=("name", "rarity", "category", "formula"), show="headings")
    for col, title, w in [("name", "Item", 170), ("rarity", "★", 36), ("category", "Category", 120), ("formula", "Craft Formula", 280)]:
        item_tree.heading(col, text=title)
        item_tree.column(col, width=w, anchor=tk.W)
    i_scr = ttk.Scrollbar(tab_item, orient=tk.VERTICAL, command=item_tree.yview)
    item_tree.configure(yscrollcommand=i_scr.set)
    item_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    i_scr.pack(side=tk.RIGHT, fill=tk.Y)
    for it in sorted(db.items, key=lambda x: (-int(x.get("Rarity", 0) or 0), str(x.get("Name", "")))):
        name = str(it.get("Name", ""))
        f = db.get_formula(name)
        fstr = ", ".join(f"{m} x{q}" for m, q in zip(f.get("Material", []), f.get("Quantity", []))) if f else "-"
        item_tree.insert("", tk.END, values=(name, it.get("Rarity", ""), it.get("Category", ""), fstr))

    # ------------------------------------------------------------------
    # Sub-tab 4: Psychubes
    # ------------------------------------------------------------------
    tab_psy = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_psy, text=f"Psychubes ({len(db.psychubes)})")
    psy_tree = ttk.Treeview(tab_psy, columns=("name", "rarity", "tag", "effect"), show="headings")
    for col, title, w in [("name", "Psychube", 190), ("rarity", "★", 36), ("tag", "Tag", 100), ("effect", "Effect", 300)]:
        psy_tree.heading(col, text=title)
        psy_tree.column(col, width=w, anchor=tk.W)
    p_scr = ttk.Scrollbar(tab_psy, orient=tk.VERTICAL, command=psy_tree.yview)
    psy_tree.configure(yscrollcommand=p_scr.set)
    psy_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    p_scr.pack(side=tk.RIGHT, fill=tk.Y)
    for psy in sorted(db.psychubes, key=lambda x: (-int(x.get("Rarity", 0) or 0), str(x.get("Name", "")))):
        eff = str(psy.get("Amplification", "") or psy.get("Impression", "")).replace("\n", " ")[:110]
        psy_tree.insert("", tk.END, values=(psy.get("Name", ""), psy.get("Rarity", ""), psy.get("Tag", ""), eff))

    # ------------------------------------------------------------------
    # Sub-tab 5: Stages & Empirical Drop Rates
    # ------------------------------------------------------------------
    tab_stg = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_stg, text=f"Stages ({len(db.stages)})")
    stg_tree = ttk.Treeview(tab_stg, columns=("stage", "cat", "cost", "samples", "drops"), show="headings")
    for col, title, w in [("stage", "Stage", 80), ("cat", "Type", 70), ("cost", "Stamina", 65), ("samples", "Samples", 65), ("drops", "Top Drops", 340)]:
        stg_tree.heading(col, text=title)
        stg_tree.column(col, width=w, anchor=tk.W)
    s_scr = ttk.Scrollbar(tab_stg, orient=tk.VERTICAL, command=stg_tree.yview)
    stg_tree.configure(yscrollcommand=s_scr.set)
    stg_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    s_scr.pack(side=tk.RIGHT, fill=tk.Y)
    for sname, sinfo in sorted(db.stage_drop_rates().items()):
        top_drops = sorted(sinfo["rates"].items(), key=lambda kv: kv[1], reverse=True)[:4]
        dstr = ", ".join(f"{k} ({v*100:.0f}%)" for k, v in top_drops)
        stg_tree.insert("", tk.END, values=(sname, sinfo["category"], sinfo["cost"], sinfo["samples"], dstr))

    return root
