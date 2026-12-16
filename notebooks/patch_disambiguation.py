# /content/drive/MyDrive/culture-aware-multimodal-rag/notebooks/patch_disambiguation.py

from __future__ import annotations

import argparse
import json
import shutil
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path("/content/drive/MyDrive/culture-aware-multimodal-rag")
DEFAULT_SRC = ROOT / "data" / "cultural_knowledge_sanitized.json"
DEFAULT_DST = ROOT / "data" / "cultural_knowledge_sanitized.patched.json"
DEFAULT_BACKUP = ROOT / "data" / "cultural_knowledge_sanitized.backup_before_targeted_patch.json"


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def norm(text: str) -> str:
    return strip_accents(text).strip().casefold()


def clean_str(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def to_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [clean_str(v) for v in value if clean_str(v)]
    if isinstance(value, str):
        v = clean_str(value)
        return [v] if v else []
    v = clean_str(value)
    return [v] if v else []


def dedupe_preserve_order(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for v in values:
        c = clean_str(v)
        k = norm(c)
        if c and k not in seen:
            seen.add(k)
            out.append(c)
    return out


def add_unique(record: Dict[str, Any], field: str, items: Iterable[str]) -> None:
    current = to_list(record.get(field))
    merged = dedupe_preserve_order([*current, *items])
    record[field] = merged


def set_bool_true(record: Dict[str, Any], field: str) -> None:
    record[field] = bool(record.get(field, False)) or True


TARGET_PATCHES: Dict[str, Dict[str, Any]] = {
    "day of the dead": {
        "keywords_add": [
            "day of the dead",
            "dia de muertos",
            "dia de los muertos",
            "ofrenda",
            "altar",
            "calavera",
            "sugar skull",
            "marigold",
            "cempasuchil",
            "papel picado",
            "pan de muerto",
            "cemetery",
            "graveyard",
            "calaca",
        ],
        "visual_cues_add": [
            "ofrenda altar",
            "marigold petals",
            "sugar skull face paint",
            "paper banners papel picado",
            "candles on altar",
            "cemetery offerings",
            "pan de muerto bread",
            "decorated skulls",
        ],
        "associated_objects_add": [
            "ofrenda altar",
            "marigold flower",
            "sugar skull",
            "papel picado",
            "candle",
            "pan de muerto",
            "photo frame",
            "incense",
        ],
        "disambiguation_notes_add": [
            "Only infer this when ofrendas, marigolds, sugar skulls, papel picado, candles, or cemetery offerings are visible.",
            "Do not infer it from generic skeletons, flowers, altars, parade floats, or festive tables alone.",
            "Do not confuse with Carnival in Brazil, Native American Powwow, Greek Orthodox Easter, Songkran, Tet Festival, or Thanksgiving.",
        ],
        "confusable_with_add": [
            "Carnival in Brazil",
            "Native American Powwow",
            "Greek Orthodox Easter",
            "Songkran",
            "Tet Festival",
            "Thanksgiving",
        ],
        "high_risk": True,
    },
    "whirling dervishes": {
        "keywords_add": [
            "whirling dervishes",
            "mevlevi",
            "sema ceremony",
            "sufi whirling",
            "devotional meditation",
            "konya",
            "tennure",
            "sikke",
            "turkish mysticism",
        ],
        "visual_cues_add": [
            "white tennure robe",
            "tall felt hat sikke",
            "arms open while spinning",
            "mevlevi whirling",
            "ritual spinning",
            "sufi devotional whirling",
        ],
        "associated_objects_add": [
            "tennure robe",
            "sikke hat",
            "ney flute",
            "daf drum",
            "prayer mat",
            "semahane hall",
        ],
        "disambiguation_notes_add": [
            "Only infer this when Mevlevi Sufi devotional whirling is visible, usually with white robes and tall felt hats.",
            "Do not confuse with tango, Awa Odori, Ramadan prayer scenes, or generic spinning dance.",
            "Not belly dance and not a stage performance.",
        ],
        "confusable_with_add": [
            "Sema Ceremony",
            "Awa Odori",
            "Tango",
            "Ramadan",
        ],
        "high_risk": True,
    },
    "sema ceremony": {
        "keywords_add": [
            "sema",
            "mevlevi",
            "sufi",
            "turkey",
            "whirling",
            "active meditation",
            "devotional meditation",
            "konya",
            "ritual spinning",
        ],
        "visual_cues_add": [
            "white flowing robe",
            "tall brown hat",
            "arms open with palms opposite",
            "slow spinning",
            "sufi worship",
            "ney flute",
            "konya setting",
        ],
        "associated_objects_add": [
            "white robe tennure",
            "tall hat sikke",
            "khirqa cloak",
            "ney flute",
            "daf drum",
            "prayer mat",
            "semahane hall",
        ],
        "disambiguation_notes_add": [
            "Only infer this when Mevlevi Sufi ritual whirling is visible.",
            "Do not confuse with belly dancing, tango, Awa Odori, or a generic spinning performance.",
            "This is devotional meditation, not a casual dance.",
        ],
        "confusable_with_add": [
            "Whirling Dervishes",
            "Awa Odori",
            "Tango",
            "Ramadan",
        ],
        "high_risk": True,
    },
    "native american powwow": {
        "disambiguation_notes_add": [
            "Only infer when powwow regalia, drums, feathers, dancers, or a Native American gathering are clearly visible.",
            "Do not confuse with Day of the Dead skeleton imagery or Mexican altar scenes.",
        ],
        "confusable_with_add": [
            "Day of the Dead",
        ],
    },
    "awa odori": {
        "keywords_add": [
            "awa odori",
            "bon dance",
            "japanese festival dance",
            "yukata",
            "fans",
            "japan",
            "tokushima",
        ],
        "visual_cues_add": [
            "group dance procession",
            "Japanese festival fans",
            "yukata clothing",
            "bon dance movement",
            "street parade dancers",
        ],
        "disambiguation_notes_add": [
            "Only infer when Japanese Bon dance / festival procession cues are visible.",
            "Do not confuse with Whirling Dervishes, tango, or generic spinning dance.",
        ],
        "confusable_with_add": [
            "Whirling Dervishes",
            "Tango",
            "Generic Dance",
        ],
    },
    "songkran": {
        "keywords_add": [
            "songkran",
            "thai new year",
            "water festival",
            "thai festival",
            "water play",
            "bangkok",
            "thai tradition",
        ],
        "visual_cues_add": [
            "water splashing",
            "people with water guns",
            "street water festival",
            "thai new year celebration",
        ],
        "disambiguation_notes_add": [
            "Only infer when Thai New Year water-festival cues are visible.",
            "Do not confuse with Day of the Dead, Brazilian Carnival, or Holi.",
        ],
        "confusable_with_add": [
            "Day of the Dead",
            "Brazilian Carnival",
            "Holi",
        ],
    },
    "tet festival": {
        "keywords_add": [
            "tet",
            "tet festival",
            "vietnamese new year",
            "lunar new year",
            "vietnam",
            "lion dance",
            "dragon dance",
        ],
        "visual_cues_add": [
            "Vietnamese New Year decorations",
            "red envelopes",
            "dragon/lion dance",
            "family feast table",
            "lunar new year flowers",
        ],
        "disambiguation_notes_add": [
            "Only infer when Vietnamese Lunar New Year cues are visible.",
            "Do not confuse with Day of the Dead or Chinese New Year unless the image strongly supports those instead.",
        ],
        "confusable_with_add": [
            "Day of the Dead",
            "Chinese New Year",
        ],
    },
    "thanksgiving": {
        "keywords_add": [
            "thanksgiving",
            "harvest celebration",
            "turkey meal",
            "family dinner",
            "cornucopia",
            "autumn table",
        ],
        "visual_cues_add": [
            "roast turkey",
            "harvest table",
            "pumpkin pie",
            "cornucopia",
            "family meal",
        ],
        "disambiguation_notes_add": [
            "Only infer when an American harvest meal or Thanksgiving-specific table setting is visible.",
            "Do not confuse with Day of the Dead just because flowers, candles, or a decorated table appear.",
        ],
        "confusable_with_add": [
            "Day of the Dead",
        ],
    },
    "greek orthodox easter": {
        "keywords_add": [
            "greek orthodox easter",
            "orthodox easter",
            "pascha",
            "greece",
            "church ceremony",
            "holy week",
        ],
        "visual_cues_add": [
            "orthodox church setting",
            "candles in church",
            "cross ceremony",
            "paschal service",
        ],
        "disambiguation_notes_add": [
            "Only infer when Greek Orthodox / Pascha cues are visible.",
            "Do not confuse with Day of the Dead or generic cross-and-candle religious imagery.",
        ],
        "confusable_with_add": [
            "Day of the Dead",
        ],
    },
    "ramadan": {
        "keywords_add": [
            "ramadan",
            "fasting month",
            "iftar",
            "suhoor",
            "tarawih",
            "crescent moon",
        ],
        "visual_cues_add": [
            "mosque prayer",
            "iftar table",
            "dates and water",
            "crescent moon",
            "ramadan gathering",
        ],
        "disambiguation_notes_add": [
            "Do not guess from mosque imagery alone.",
            "Only infer when prayer, fasting context, or iftar-related cues are visible.",
        ],
        "confusable_with_add": [
            "Whirling Dervishes",
            "Eid al-Fitr",
        ],
        "high_risk": True,
    },
    "tango": {
        "keywords_add": [
            "tango",
            "argentine tango",
            "argentina",
            "dance",
            "close embrace",
        ],
        "visual_cues_add": [
            "couple in close embrace",
            "formal ballroom dance",
            "dramatic posture",
            "Argentine dance stance",
        ],
        "disambiguation_notes_add": [
            "Only infer when Argentine tango cues are visible.",
            "Do not confuse with Whirling Dervishes or a generic dance pose.",
        ],
        "confusable_with_add": [
            "Whirling Dervishes",
            "Generic Dance",
        ],
    },
    "buddhist prayer flags": {
        "keywords_add": [
            "prayer flags",
            "buddhist prayer flags",
            "tibet",
            "himalayan flags",
            "wind flags",
        ],
        "visual_cues_add": [
            "rows of flags strung outdoors",
            "flags in mountain wind",
            "multicolored prayer banners",
            "tibetan outdoor flags",
        ],
        "disambiguation_notes_add": [
            "Only infer when prayer flags are strung outdoors in rows, usually in a mountain or temple context.",
            "Do not confuse with kites, streamers, or generic cloth decorations.",
        ],
        "confusable_with_add": [
            "Kites",
            "Streamers",
        ],
    },
    "hanbok": {
        "keywords_add": [
            "hanbok",
            "korean traditional dress",
            "korea",
            "jeogori",
            "chima",
            "otgoreum",
        ],
        "disambiguation_notes_add": [
            "Korean, not Chinese or Japanese.",
            "Do not confuse with kimono or qipao.",
        ],
        "confusable_with_add": [
            "Kimono",
            "Qipao",
        ],
    },
    "qipao": {
        "keywords_add": [
            "qipao",
            "cheongsam",
            "chinese dress",
            "china",
            "mandarin collar",
            "frog buttons",
        ],
        "disambiguation_notes_add": [
            "Chinese fitted dress, not Korean or Japanese.",
            "Do not confuse with hanbok or kimono.",
        ],
        "confusable_with_add": [
            "Hanbok",
            "Kimono",
        ],
    },
    "kimono": {
        "keywords_add": [
            "kimono",
            "japanese garment",
            "japan",
            "obi",
            "t-shaped robe",
        ],
        "disambiguation_notes_add": [
            "Japanese, not Chinese or Korean.",
            "Do not confuse with hanbok or qipao.",
        ],
        "confusable_with_add": [
            "Hanbok",
            "Qipao",
        ],
    },
    "yakshagana": {
        "disambiguation_notes_add": [
            "Only infer when South Indian Yakshagana costumes, face paint, or performance cues are visible.",
            "Do not collapse into generic Indian dance or Navratri unless the image clearly supports that.",
        ],
        "confusable_with_add": [
            "Navratri",
        ],
    },
    "yoruba festival": {
        "disambiguation_notes_add": [
            "Only infer when Yoruba ceremonial or masquerade cues are visible.",
            "Do not collapse into generic African clothing or beadwork alone.",
        ],
        "confusable_with_add": [
            "Aso Oke",
            "Kente Cloth",
            "Maasai Beadwork",
        ],
    },
}


def locate_title(record: Dict[str, Any]) -> str:
    return norm(str(record.get("title", "")))


def patch_record(record: Dict[str, Any]) -> Tuple[bool, List[str]]:
    title = locate_title(record)
    patch = TARGET_PATCHES.get(title)
    if not patch:
        return False, []

    changed_fields: List[str] = []

    for field in [
        "keywords_add",
        "visual_cues_add",
        "associated_objects_add",
        "disambiguation_notes_add",
        "confusable_with_add",
    ]:
        if field in patch:
            target_field = field[:-4]  # strip "_add"
            before = to_list(record.get(target_field))
            add_unique(record, target_field, patch[field])
            after = to_list(record.get(target_field))
            if before != after:
                changed_fields.append(target_field)

    if patch.get("high_risk"):
        before = bool(record.get("high_risk", False))
        set_bool_true(record, "high_risk")
        if bool(record.get("high_risk", False)) != before:
            changed_fields.append("high_risk")

    return True, changed_fields


def audit_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": record.get("title"),
        "id": record.get("id"),
        "high_risk": record.get("high_risk", False),
        "keywords": len(to_list(record.get("keywords"))),
        "visual_cues": len(to_list(record.get("visual_cues"))),
        "associated_objects": len(to_list(record.get("associated_objects"))),
        "disambiguation_notes": len(to_list(record.get("disambiguation_notes"))),
        "confusable_with": len(to_list(record.get("confusable_with"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP)
    parser.add_argument("--inplace", action="store_true", help="Overwrite the source file after patching.")
    parser.add_argument("--audit-only", action="store_true", help="Print records, do not write output.")
    args = parser.parse_args()

    if not args.src.exists():
        raise FileNotFoundError(f"Source file not found: {args.src}")

    raw = json.loads(args.src.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Expected the cultural knowledge file to contain a JSON list.")

    records = deepcopy(raw)

    print("\n=== PATCH AUDIT (before) ===")
    for rec in records:
        title = locate_title(rec)
        if title in TARGET_PATCHES:
            print(audit_record(rec))

    if args.audit_only:
        return

    # Backup first.
    args.backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.src, args.backup)
    print(f"\n[INFO] Backup saved to: {args.backup}")

    patched_count = 0
    changed_titles: List[str] = []

    for rec in records:
        matched, changes = patch_record(rec)
        if matched:
            patched_count += 1
            changed_titles.append(rec.get("title", "Unknown"))
            if changes:
                print(f"[PATCHED] {rec.get('title')} -> {', '.join(changes)}")

    # De-duplicate and normalize any already existing list fields everywhere.
    list_fields = [
        "keywords",
        "visual_cues",
        "associated_objects",
        "associated_colors",
        "disambiguation_notes",
        "confusable_with",
        "entity_aliases",
    ]
    for rec in records:
        for field in list_fields:
            if field in rec:
                rec[field] = dedupe_preserve_order(to_list(rec[field]))

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.inplace:
        shutil.copy2(args.dst, args.src)
        print(f"[INFO] Overwrote source file in place: {args.src}")

    print(f"\n[INFO] Target records matched: {patched_count}")
    print(f"[INFO] Patched file written to: {args.dst}")

    print("\n=== PATCH AUDIT (after) ===")
    for rec in records:
        title = locate_title(rec)
        if title in TARGET_PATCHES:
            print(audit_record(rec))

    print("\n[INFO] Next step:")
    print("1) Replace data/cultural_knowledge_sanitized.json with the patched file (or use --inplace).")
    print("2) Rebuild the vector database.")
    print("3) Rerun the 50-test evaluation.")


if __name__ == "__main__":
    main()