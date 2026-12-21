"""Interactive dark-themed Reverse: 1999 Database Viewer backed by local Kornblume JSON."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from core.autonomous import KornblumeDB, TeamAdvisor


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
