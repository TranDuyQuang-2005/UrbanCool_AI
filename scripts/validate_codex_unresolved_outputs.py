from __future__ import annotations

import html
import json
import subprocess
import tempfile
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
ROOT = WORKSPACE / "UrbanCool_AI_Drafts_Review_Interactive"
VALID = {"WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS", "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE"}


def main() -> None:
    original = json.loads((ROOT / "ai_results.json").read_text(encoding="utf-8"))
    payload = json.loads((ROOT / "codex_unresolved_suggestions.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "manifest" / "offline_manifest.json").read_text(encoding="utf-8"))
    pending = json.loads((ROOT / "pending_reference.json").read_text(encoding="utf-8"))
    suggestions = payload["suggestions"]
    unresolved_ids = {row["sample_id"] for row in original["drafts"] if row["proposed_primary_label"] is None}
    manifest_by_id = {row["sample_id"]: row for row in manifest["samples"]}

    ids = [row["sample_id"] for row in suggestions]
    assert len(ids) == len(set(ids)) == 75
    assert set(ids) == unresolved_ids
    assert {row["sample_id"] for row in pending} == {"LC-1352_1927", "LC-1347_1922", "LC-1353_1927"}
    for row in suggestions:
        assert set(row) == {
            "sample_id", "proposed_primary_label", "secondary_labels", "confidence",
            "mixed_cover", "notes", "scene_ids", "proposal_source",
        }
        assert row["proposed_primary_label"] is None or row["proposed_primary_label"] in VALID
        assert len(row["secondary_labels"]) == len(set(row["secondary_labels"]))
        assert set(row["secondary_labels"]) <= VALID
        assert row["proposed_primary_label"] not in row["secondary_labels"]
        assert row["confidence"] in {"LOW", "MEDIUM", "HIGH"}
        assert isinstance(row["mixed_cover"], bool) and isinstance(row["notes"], str) and row["notes"]
        assert row["proposal_source"] == "CODEX_SUPPLEMENTARY_UNAPPROVED"
        sample = manifest_by_id[row["sample_id"]]
        manifest_scenes = {scene["reference_scene_id"] for scene in sample["scenes"]}
        assert set(row["scene_ids"]) == manifest_scenes
        for scene_id in row["scene_ids"]:
            folder = ROOT / "reference" / row["sample_id"] / scene_id
            assert (folder / "context.png").is_file()
            assert (folder / "cell_500m.png").is_file()

    preview_path = ROOT / "preview.html"
    preview = preview_path.read_text(encoding="utf-8")
    assert "Nhập đề xuất Codex" in preview
    assert "proposal_source:'CODEX_SUPPLEMENTARY_UNAPPROVED'" in preview
    assert "f.querySelector('.qc-status').value='IN_PROGRESS'" in preview
    assert "codex={...codex,...result}" in preview
    assert "reviews={...reviews,...incoming}" in preview

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.is_file():
        raise RuntimeError("Microsoft Edge is required for the headless HTML import test")
    browser_payload = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    marker = "  refresh();\n})()"
    injection = f"""
  localStorage.removeItem(CODEX_KEY);
  window.confirm=()=>true;
  window.alert=()=>{{}};
  const __reviewBefore=JSON.stringify(reviews);
  const __payload={browser_payload};
  addCodexSuggestions(__payload);
  addCodexSuggestions(__payload);
  document.documentElement.dataset.codexImportCount=String(Object.keys(codex).length);
  document.documentElement.dataset.manualReviewsUnchanged=String(JSON.stringify(reviews)===__reviewBefore);
  document.documentElement.dataset.approvedCreated=String(Object.values(reviews).some(r=>r.status==='REVIEWED'));
  document.documentElement.dataset.proposalSourceOk=String(Object.values(codex).every(r=>r.proposal_source==='CODEX_SUPPLEMENTARY_UNAPPROVED'));
  refresh();
}})()"""
    assert marker in preview
    harness = preview.replace(marker, injection, 1)

    with tempfile.TemporaryDirectory(prefix="codex_edge_", dir=WORKSPACE) as profile_dir:
        harness_path = ROOT / ".codex_import_test.html"
        harness_path.write_text(harness, encoding="utf-8")
        try:
            result = subprocess.run(
                [
                    str(edge), "--headless", "--disable-gpu", "--allow-file-access-from-files",
                    f"--user-data-dir={profile_dir}", "--dump-dom", harness_path.as_uri(),
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        finally:
            harness_path.unlink(missing_ok=True)
    dom = html.unescape(result.stdout)
    assert 'data-codex-import-count="75"' in dom
    assert 'data-manual-reviews-unchanged="true"' in dom
    assert 'data-approved-created="false"' in dom
    assert 'data-proposal-source-ok="true"' in dom
    print("PASS: 75 unique suggestions match the original null set")
    print("PASS: all Scene IDs and 298 reference images match the manifest")
    print("PASS: Edge imported the JSON twice without duplicates (75 stored)")
    print("PASS: import created no REVIEWED record and did not change manual reviews")


if __name__ == "__main__":
    main()
