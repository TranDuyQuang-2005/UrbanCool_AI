"""Embed the user-confirmed QC baseline in the single offline reviewer.

The embedded baseline is immutable application data.  Browser localStorage is
spread over it at runtime, so an existing human edit always wins.  This tool is
idempotent and never writes any source proposal file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "preview.html"
REVIEWS_PATH = ROOT / "reports" / "landcover_qc_final" / "final_qc_reviews.json"


def compact_review(row: dict) -> dict:
    return {
        "sample_id": row["sample_id"],
        "status": "REVIEWED",
        "primary_label": row["primary_label"],
        "secondary_labels": row.get("secondary_labels", []),
        "confidence": row.get("confidence"),
        "mixed_cover": bool(row.get("mixed_cover")),
        "confirmation_method": "VISUAL_INTERPRETATION",
        "review_method": "HUMAN_VISUAL_CONFIRMED",
        "confirmation_basis": row.get("confirmation_basis"),
        "evidence_sources": "Sentinel-2 RGB reference/context scenes; confirmed by user",
        "notes": row.get("notes", ""),
        "area_measured": "NO",
        "area_measurement": None,
        "reference_scene_id": row.get("reference_scene_id"),
        "reference_date": row.get("reference_date"),
        "proposal_source": row.get("proposal_source"),
        "existing_official_review": bool(row.get("existing_official_review")),
        "review_timestamp": row.get("review_timestamp"),
        "review_history": row.get("review_history", []),
    }


def main() -> int:
    payload = json.loads(REVIEWS_PATH.read_text(encoding="utf-8"))
    rows = payload.get("reviews", [])
    reviewed = {
        row["sample_id"]: compact_review(row)
        for row in rows
        if row.get("status") == "REVIEWED" and row.get("primary_label")
    }
    if len(reviewed) != 389:
        raise RuntimeError(f"Refusing to embed {len(reviewed)} reviews; expected exactly 389")

    html = HTML_PATH.read_text(encoding="utf-8")
    embedded = json.dumps(reviewed, ensure_ascii=False, separators=(",", ":"))
    generated = f"  const BUILTIN_FINAL_REVIEWS = {embedded}; // BUILTIN_FINAL_REVIEWS_GENERATED\n"
    pattern = re.compile(
        r"\n  const BUILTIN_FINAL_REVIEWS = .*?; // BUILTIN_FINAL_REVIEWS_GENERATED\n",
        re.DOTALL,
    )
    if pattern.search(html):
        html = pattern.sub("\n" + generated, html, count=1)
    else:
        anchor = "; // BUILTIN_CODEX_GENERATED\n"
        if anchor not in html:
            raise RuntimeError("BUILTIN_CODEX anchor not found")
        html = html.replace(anchor, anchor + generated, 1)

    old = "  let reviews = readStorage(REVIEW_KEY);"
    new = "  let reviews = {...BUILTIN_FINAL_REVIEWS,...readStorage(REVIEW_KEY)};"
    if old in html:
        html = html.replace(old, new, 1)
    elif new not in html:
        raise RuntimeError("reviews initialization anchor not found")

    HTML_PATH.write_text(html, encoding="utf-8", newline="\n")
    print(json.dumps({
        "html": str(HTML_PATH),
        "embedded_reviewed": len(reviewed),
        "original_ai": sum(v["proposal_source"] == "ORIGINAL_AI" for v in reviewed.values()),
        "codex_supplementary": sum(v["proposal_source"] == "CODEX_SUPPLEMENTARY" for v in reviewed.values()),
        "official_snapshot": sum(v["existing_official_review"] for v in reviewed.values()),
        "localstorage_precedence": True,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
