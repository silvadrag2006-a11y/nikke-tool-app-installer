from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.prydwen_sync import (
    PrydwenGuidesStore,
    _extract_image_url,
    parse_prydwen_character_detail,
    parse_prydwen_dom_character,
    parse_prydwen_guide_dom,
    save_prydwen_image_data_url,
)


def test_parse_prydwen_character_detail_and_image_urls(tmp_path: Path) -> None:
    page_data = {
        "result": {
            "data": {
                "currentUnit": {
                    "name": "Semmelweis",
                    "slug": "semmelweis",
                    "rarity": 6,
                    "afflatus": "Mineral",
                    "dmgType": "Reality",
                    "role": ["Support", "Buffer"],
                    "cardImage": {
                        "localFile": {
                            "childImageSharp": {
                                "gatsbyImageData": {
                                    "images": {"fallback": {"src": "/static/semmelweis.webp"}}
                                }
                            }
                        }
                    },
                    "skill1": {
                        "name": "Crimson Blood",
                        "type": "Attack",
                        "desc": "Deals Reality DMG and consumes HP.",
                        "image": {"file": {"url": "//images.ctfassets.net/re1999/s1.png"}},
                    },
                    "ultimate": {
                        "name": "Bloodtithe",
                        "type": "Ultimate",
                        "desc": "Grants Bloodtithe array.",
                        "image": {"src": "/static/semmelweis_ult.png"},
                    },
                }
            }
        }
    }
    detail = parse_prydwen_character_detail(page_data, fallback_slug="semmelweis")
    assert detail is not None
    assert detail["name"] == "Semmelweis"
    assert detail["rarity"] == 6
    assert detail["portrait_url"] == "https://www.prydwen.gg/static/semmelweis.webp"
    assert len(detail["skills"]) == 2
    assert detail["skills"][0]["image_url"] == "https://images.ctfassets.net/re1999/s1.png"
    assert detail["skills"][1]["image_url"] == "https://www.prydwen.gg/static/semmelweis_ult.png"
    assert _extract_image_url({"url": "/static/x.png"}) == "https://www.prydwen.gg/static/x.png"
    # Must NOT treat character page URL as portrait image URL
    assert _extract_image_url({"url": "https://www.prydwen.gg/re1999/characters/semmelweis"}) == ""

    dom_char = parse_prydwen_dom_character(
        {
            "name": "Nautika",
            "slug": "nautika",
            "rarity": 6,
            "afflatus": "Spirit",
            "dmg_type": "Reality",
            "portrait_url": "/static/nautika.png",
            "skills": [
                {"slot": "skill1", "name": "Martyr", "desc": "Depletes HP.", "image_url": "/static/nautika_s1.png"}
            ],
            "inheritance": "Bloodtithe carry.",
        }
    )
    assert dom_char is not None
    assert dom_char["portrait_url"] == "https://www.prydwen.gg/static/nautika.png"
    assert len(dom_char["skills"]) == 1


def test_parse_and_store_prydwen_guides(tmp_path: Path) -> None:
    guide = parse_prydwen_guide_dom(
        {
            "slug": "beginner-guide",
            "title": "Beginner guide",
            "sections": [{"heading": "Combat Basics", "text": "Use AP wisely and merge incantations."}],
            "image_urls": ["/static/guide_ui.png", "https://www.prydwen.gg/re1999/guides/x"],
        }
    )
    assert guide is not None
    assert guide["image_urls"] == ["https://www.prydwen.gg/static/guide_ui.png"]
    store = PrydwenGuidesStore(tmp_path / "prydwen_guides.json")
    assert store.save_guides([guide]) == 1
    assert "beginner-guide" in store._data["guides"]

    # Test DataURL decoding to PNG
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    out = save_prydwen_image_data_url(data_url, tmp_path / "semmelweis" / "portrait.png")
    assert out is not None and out.exists() and out.suffix == ".png"
