"""Interactive dark-themed Reverse: 1999 Database Viewer backed by local Kornblume JSON."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk
from typing import Any

from core.autonomous import KornblumeDB, TeamAdvisor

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


def open_web_app_window(url: str) -> str:
    """Open URL in a borderless desktop app-mode Edge/Chrome window (falls back to default browser)."""
    url = url.strip()
    if not url:
        return "empty_url"
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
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
    # Sub-tab 0: Live Web Hub (Prydwen / Kornblume / Community Sheet)
    # ------------------------------------------------------------------
    tab_web = tk.Frame(nb, bg=colors["bg"])
    nb.add(tab_web, text="🌐 Web Hub")

    web_card = tk.Frame(tab_web, bg=colors["card"], padx=14, pady=12, highlightbackground=colors["border"], highlightthickness=1)
    web_card.pack(fill=tk.X, padx=10, pady=10)
    tk.Label(
        web_card,
        text="REVERSE: 1999 VISUAL DATABASE HUB",
        bg=colors["card"],
        fg=colors["accent"],
        font=("Segoe UI", 11, "bold"),
    ).pack(anchor=tk.W, pady=(0, 4))
    tk.Label(
        web_card,
        text="Mở trực tiếp các trang có hình ảnh, search, tier list & build đầy đủ ở chế độ App-Window gọn như phần mềm desktop (Edge/Chrome --app).",
        bg=colors["card"],
        fg=colors["muted"],
        font=("Segoe UI", 9),
        wraplength=760,
        justify=tk.LEFT,
    ).pack(anchor=tk.W, pady=(0, 10))

    status_var = tk.StringVar(value="Chọn 1 nguồn bên dưới hoặc dán URL để mở.")
    grid = tk.Frame(web_card, bg=colors["card"])
    grid.pack(fill=tk.X, pady=(0, 10))

    def _open_url(target_url: str, label: str = "") -> None:
        how = open_web_app_window(target_url)
        status_var.set(f"Đã mở {label or target_url} ({how}).")

    for i, (label, url) in enumerate(WEB_HUB_LINKS):
        btn = tk.Button(
            grid,
            text=label,
            bg=colors["panel"],
            fg=colors["fg"],
            activebackground=colors["accent"],
            activeforeground="#082F49",
            relief=tk.FLAT,
            padx=12,
            pady=10,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=lambda u=url, l=label: _open_url(u, l),
        )
        btn.grid(row=i // 2, column=i % 2, sticky=tk.EW, padx=4, pady=4)
    grid.columnconfigure(0, weight=1)
    grid.columnconfigure(1, weight=1)

    url_row = tk.Frame(web_card, bg=colors["card"])
    url_row.pack(fill=tk.X, pady=(4, 6))
    tk.Label(url_row, text="Custom URL:", bg=colors["card"], fg=colors["fg"]).pack(side=tk.LEFT)
    custom_url = tk.StringVar(value="https://www.prydwen.gg/re1999/characters")
    ttk.Entry(url_row, textvariable=custom_url).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
    ttk.Button(url_row, text="Open", command=lambda: _open_url(custom_url.get(), "Custom URL")).pack(side=tk.RIGHT)

    tk.Label(web_card, textvariable=status_var, bg=colors["card"], fg=colors["green"], font=("Consolas", 8)).pack(anchor=tk.W)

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

    split = tk.PanedWindow(tab_arc, orient=tk.VERTICAL, bg=colors["bg"], sashwidth=5)
    split.pack(fill=tk.BOTH, expand=True)

    list_wrap = tk.Frame(split, bg=colors["card"])
    arc_tree = ttk.Treeview(
        list_wrap,
        columns=("name", "rarity", "afflatus", "owned", "build"),
        show="headings",
        height=12,
    )
    for col, title, w in [
        ("name", "Name", 170),
        ("rarity", "★", 38),
        ("afflatus", "Afflatus", 85),
        ("owned", "Owned", 60),
        ("build", "Insight/Lv", 110),
    ]:
        arc_tree.heading(col, text=title)
        arc_tree.column(col, width=w, anchor=tk.W)
    a_scr = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=arc_tree.yview)
    arc_tree.configure(yscrollcommand=a_scr.set)
    arc_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    a_scr.pack(side=tk.RIGHT, fill=tk.Y)
    split.add(list_wrap)

    detail_txt = tk.Text(split, bg="#050810", fg="#E2E8F0", font=("Consolas", 8), wrap=tk.WORD, height=12)
    split.add(detail_txt)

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
            arc_tree.insert("", tk.END, values=(name, rar, aff, "YES" if own else "-", build_str))

    def _on_select_arc(_event: Any) -> None:
        sel = arc_tree.selection()
        if not sel:
            return
        name = str(arc_tree.item(sel[0], "values")[0])
        arc = db.get_arcanist(name)
        if not arc:
            return
        own = owned_by_name.get(name.lower())
        lines = [
            f"=== {arc['Name']} ({arc.get('Rarity')}★ {arc.get('Afflatus')}) ===",
            f"Released: {arc.get('IsReleased', True)} | Owned: {'YES' if own else 'NO'}",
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
