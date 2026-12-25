from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.clean_prydwen_dataset import clean_prydwen_images, clean_prydwen_json


def _make_png(path: Path, size: tuple[int, int], color: tuple[int, int, int], seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if size[0] >= 120:
        import numpy as np

        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        im = Image.fromarray(arr, mode="RGB")
    else:
        im = Image.new("RGB", size, color)
    im.save(path, format="PNG")


def test_clean_prydwen_images_and_json(tmp_path: Path) -> None:
    assets = tmp_path / "prydwen_assets"
    guides = tmp_path / "prydwen_guides"
    cleaned = tmp_path / "cleaned"

    _make_png(assets / "semmelweis" / "portrait.png", (160, 160), (20, 40, 80), seed=1)
    _make_png(assets / "semmelweis" / "skill1.png", (160, 160), (90, 10, 10), seed=2)
    _make_png(assets / "semmelweis" / "skill4.png", (24, 24), (10, 10, 10), seed=3)  # small Insight icon

    _make_png(guides / "beginner-guide" / "img_01.png", (160, 160), (50, 50, 50), seed=4)
    _make_png(guides / "beginner-guide" / "img_02.png", (16, 16), (0, 0, 0), seed=5)  # tiny badge

    img_stats = clean_prydwen_images(assets, guides, cleaned, min_bytes=5120)
    assert img_stats["portraits_kept"] == 1
    assert img_stats["skills_kept"] == 1
    assert img_stats["assets_filtered_small_or_dup"] == 1
    assert img_stats["guides_kept"] == 1
    assert img_stats["guides_filtered_small_or_dup"] == 1
    assert (cleaned / "portraits" / "semmelweis.png").exists()
    assert (cleaned / "skills" / "semmelweis" / "skill1.png").exists()

    skills_json = tmp_path / "prydwen_skills.json"
    skills_json.write_text(
        json.dumps(
            {
                "characters": {
                    "semmelweis": {
                        "name": "SemmelweisBuild and Guide",
                        "slug": "semmelweis",
                        "skills": [
                            {"slot": "skill1", "name": "20%", "desc": "And So It Rises Again Mass buff deals damage."},
                            {"slot": "skill2", "name": "Skill 2", "desc": "And So It Rises Again"},
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    guides_json = tmp_path / "prydwen_guides.json"
    guides_json.write_text(
        json.dumps(
            {
                "guides": {
                    "beginner-guide": {
                        "slug": "beginner-guide",
                        "sections": [
                            {"heading": "Intro", "text": "Use AP wisely in combat rounds."},
                            {"heading": "Dup", "text": "Use AP wisely in combat rounds."},
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    jstats = clean_prydwen_json(skills_json, guides_json, cleaned / "guides")
    assert jstats["chars_after"] == 1
    assert jstats["skills_after"] == 1
    assert jstats["guides_after"] == 1
