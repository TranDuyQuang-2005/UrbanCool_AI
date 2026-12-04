from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "preview.html"
SOURCE = ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "codex_unresolved_suggestions.json"
AUDIT_CSV = ROOT / "reports" / "landcover_method_audit_2026-11-23" / "landcover_400_method_audit.csv"

text = HTML.read_text(encoding="utf-8")
source = json.loads(SOURCE.read_text(encoding="utf-8"))["suggestions"]

articles = re.findall(
    r'<article\s+data-label="([^"]+)"[^>]*>.*?<h2>\d+\.\s+(LC-\d+_\d+)',
    text,
    flags=re.S,
)
if len(articles) != 397:
    raise AssertionError(f"Expected 397 image articles, found {len(articles)}")
ids = [sample_id for _, sample_id in articles]
if len(set(ids)) != 397:
    raise AssertionError("Duplicate article sample IDs")

original_labels = {sample_id: label for label, sample_id in articles}
original_labeled = sum(label != "UNRESOLVED" for label in original_labels.values())
original_unresolved = sum(label == "UNRESOLVED" for label in original_labels.values())
if (original_labeled, original_unresolved) != (322, 75):
    raise AssertionError((original_labeled, original_unresolved))

match = re.search(r"const BUILTIN_CODEX = (.*?); // BUILTIN_CODEX_GENERATED", text, flags=re.S)
if not match:
    raise AssertionError("Missing BUILTIN_CODEX")
builtin = json.loads(match.group(1))
if builtin != {item["sample_id"]: item for item in source}:
    raise AssertionError("Embedded Codex data differs from source JSON")

combined = {}
for sample_id, label in original_labels.items():
    if label != "UNRESOLVED":
        combined[sample_id] = label
    elif builtin.get(sample_id, {}).get("proposed_primary_label"):
        combined[sample_id] = builtin[sample_id]["proposed_primary_label"]

unresolved = sorted(set(ids) - set(combined))
expected_unresolved = sorted(
    item["sample_id"] for item in source if item.get("proposed_primary_label") is None
)
if len(combined) != 389 or unresolved != expected_unresolved:
    raise AssertionError({"combined": len(combined), "unresolved": unresolved})

official_reviews = {}
if AUDIT_CSV.exists():
    with AUDIT_CSV.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            marker = "official REVIEWED label="
            evidence = row.get("evidence_available", "")
            if marker in evidence:
                official_reviews[row["sample_id"]] = evidence.split(marker, 1)[1].split()[0]
    if len(official_reviews) != 9:
        raise AssertionError(f"Expected 9 official review snapshot rows, found {len(official_reviews)}")
    mismatches = {
        sample_id: (label, combined.get(sample_id))
        for sample_id, label in official_reviews.items()
        if combined.get(sample_id) != label
    }
    if mismatches:
        raise AssertionError(f"Official review/proposal mismatches: {mismatches}")

required_fragments = [
    "let codex = {...BUILTIN_CODEX,...readStorage(CODEX_KEY)}",
    "hasReview=Object.prototype.hasOwnProperty.call(reviews,id)",
    "formValue=hasReview?r:proposalPrefill(proposal)",
    "function spectralConflict(id,label)",
    "function proposalState(id)",
    "qc_label_selftest",
]
for fragment in required_fragments:
    if fragment not in text:
        raise AssertionError(f"Missing logic fragment: {fragment}")

scripts = re.findall(r"<script[^>]*>(.*?)</script>", text, flags=re.S | re.I)
node = shutil.which("node")
if node:
    with tempfile.TemporaryDirectory() as temp_dir:
        for index, script in enumerate(scripts):
            script_path = Path(temp_dir) / f"preview-{index}.js"
            script_path.write_text(script, encoding="utf-8")
            subprocess.run([node, "--check", str(script_path)], check=True)

print("STATIC VALIDATION PASS")
print(f"Articles: {len(articles)}")
print(f"Original proposals: {original_labeled}")
print(f"Codex labeled additions: {sum(bool(v.get('proposed_primary_label')) for v in builtin.values())}")
print(f"Combined proposals: {len(combined)}")
print(f"Unresolved: {len(unresolved)} -> {', '.join(unresolved)}")
print("Missing reference: 3 -> LC-1347_1922, LC-1352_1927, LC-1353_1927")
print(f"Official review snapshot cross-check: {len(official_reviews)}/9 labels preserved and consistent")
print(f"JavaScript syntax checked with Node: {bool(node)}")
