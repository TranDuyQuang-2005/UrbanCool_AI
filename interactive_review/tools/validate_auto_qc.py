"""Validate AUTO_QC accounting and write reproducible handoff reports."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image


PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "auto_qc"
REPORT = PROJECT / "reports" / "landcover_auto_qc_2026-11-24"


def main() -> None:
    data = json.loads((AUTO / "auto_drafts.json").read_text(encoding="utf-8"))
    geometry = json.loads((AUTO / "geometry_recovery_report.json").read_text(encoding="utf-8"))
    pending = json.loads((AUTO / "pending_scene_qa.json").read_text(encoding="utf-8"))
    tests: list[dict] = []

    def check(name: str, condition: bool, detail="") -> None:
        tests.append({"test": name, "passed": bool(condition), "detail": str(detail)})

    samples = data["samples"]
    check("sample_count_400", len(samples) == 400, len(samples))
    check("unique_sample_ids_400", len({row["sample_id"] for row in samples}) == 400)
    missing = [row for row in samples if row["status"] == "MISSING_REFERENCE"]
    check("missing_reference_count_3", len(missing) == 3, [row["sample_id"] for row in missing])
    scene_rows = [scene for sample in samples for scene in sample.get("scenes", []) if scene.get("auto_overlay_path")]
    check("processed_scene_count_777", len(scene_rows) == 777, len(scene_rows))
    check("geometry_recovery_9", geometry["summary"].get("RECOVERED_BY_EXISTING_FULL_COVERAGE_SCENE") == 9, geometry["summary"])
    check("pending_remain_3", all(row["status"] == "PENDING_REFERENCE" for row in pending["samples"]))

    bad_fraction, bad_grid, bad_images = [], [], []
    for scene in scene_rows:
        fractions = scene["mutually_exclusive_area_fractions"]
        if abs(sum(fractions.values()) - 1) > 1e-6:
            bad_fraction.append((scene["sample_id"], scene["scene_id"], sum(fractions.values())))
        cells = scene["grid_10x10"]
        total = sum(cell["polygon_area_m2"] for cell in cells)
        if len(cells) != 100 or abs(total - scene["polygon_area_m2"]) > max(0.05, scene["polygon_area_m2"] * 1e-7):
            bad_grid.append((scene["sample_id"], scene["scene_id"], len(cells), total, scene["polygon_area_m2"]))
        auto_path = ROOT / scene["auto_overlay_path"]
        scl_path = ROOT / scene["scl_overlay_path"]
        reference_path = ROOT / "reference" / scene["sample_id"] / scene["scene_id"] / "cell_500m.png"
        try:
            sizes = [Image.open(path).size for path in (auto_path, scl_path, reference_path)]
            if len(set(sizes)) != 1:
                bad_images.append((scene["sample_id"], scene["scene_id"], sizes))
        except Exception as error:
            bad_images.append((scene["sample_id"], scene["scene_id"], str(error)))
    check("exclusive_area_sum_100_percent", not bad_fraction, bad_fraction[:5])
    check("grid_100_exact_polygon_area", not bad_grid, bad_grid[:5])
    check("overlay_alignment_dimensions", not bad_images, bad_images[:5])

    status_counts = Counter(row["status"] for row in samples)
    scene_status_counts = Counter(row["status"] for row in scene_rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    report_json = {
        "schema_version": "urbancool-auto-qc-validation-v1",
        "tests": tests,
        "all_passed": all(row["passed"] for row in tests),
        "sample_status_counts": dict(status_counts),
        "scene_status_counts": dict(scene_status_counts),
        "method_scope": "Conservative open-water support only; remaining observable cover is UNKNOWN.",
        "semantic_accuracy_status": "NOT_QUANTITATIVELY_VALIDATED_NO_INDEPENDENT_PIXEL_MASKS",
    }
    (REPORT / "validation_results.json").write_text(json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["sample_id", "status", "primary_scene_id", "dominant_class_draft", "water", "unknown", "cloud", "cloud_shadow", "nodata", "quality_uncertain", "valid_observable", "classified"]
    with (REPORT / "sample_area_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample in samples:
            primary = next((scene for scene in sample.get("scenes", []) if scene.get("scene_id") == sample.get("primary_scene_id")), None)
            fractions = primary.get("mutually_exclusive_area_fractions", {}) if primary else {}
            writer.writerow({
                "sample_id": sample["sample_id"], "status": sample["status"],
                "primary_scene_id": sample.get("primary_scene_id"), "dominant_class_draft": sample.get("dominant_class_draft"),
                "water": fractions.get("WATER"), "unknown": fractions.get("UNKNOWN"),
                "cloud": fractions.get("CLOUD"), "cloud_shadow": fractions.get("CLOUD_SHADOW"),
                "nodata": fractions.get("NODATA"), "quality_uncertain": fractions.get("QUALITY_UNCERTAIN"),
                "valid_observable": primary.get("valid_observable_fraction") if primary else None,
                "classified": primary.get("classified_fraction") if primary else None,
            })

    method = f"""# Báo cáo phương pháp AUTO_QC hỗ trợ rà soát

## Kết quả thực tế

- 400 Sample ID được bảo toàn; 397 mẫu có ảnh và 3 mẫu giữ `PENDING_REFERENCE`.
- {len(scene_rows)} scene có SCL QA và overlay căn theo CRS/geotransform.
- Trạng thái mẫu: `{dict(status_counts)}`.
- Chín mẫu lỗi viền PXT đều được phục hồi khả năng QC bằng scene PXS có độ phủ polygon 100%; scene lỗi vẫn được giữ provenance.

## Phương pháp được triển khai

SCL 20 m được resample nearest-neighbor lên lưới hiển thị; thao tác này không làm SCL thành dữ liệu 10 m. SCL chỉ tách nodata, bóng mây, mây và trạng thái chất lượng không chắc chắn.

Phân đoạn tự động chỉ nhận diện vùng nước mở khi MNDWI, NDVI, NIR, SWIR1 và AWEI cùng thỏa quy tắc bảo thủ. Phần quan sát còn lại là `UNKNOWN`. Không dùng Dynamic World, 389 proposal cũ, RGB/HSV đơn giản hoặc SCL vegetation/non-vegetated để tạo lớp phủ.

Mỗi vùng raster được giao chính xác với polygon và 100 ô lưới trong CRS chiếu; ô biên dùng diện tích giao thực. Mẫu số là toàn bộ polygon. WATER, UNKNOWN, CLOUD, CLOUD_SHADOW, NODATA và QUALITY_UNCERTAIN không trùng nhau.

## Giới hạn khoa học

Không có mask pixel độc lập đủ chất lượng cho chín lớp, nên không thể báo cáo độ chính xác semantic hoặc coi phương pháp là phân đoạn 9 lớp đã xác thực. Các trường lớp còn lại được lưu `null`, không phải 0%. Bản nháp luôn có provenance `AUTO_DRAFT_UNAPPROVED` và không tự chuyển thành REVIEWED/Gold Reference.

Ưu thế WATER chỉ được nêu khi diện tích WATER lớn hơn toàn bộ UNKNOWN và vùng QA-limited cộng lại. Điều này chứng minh ưu thế trong bản nháp hiện tại, không chứng minh từng pixel WATER đều đúng.
"""
    (REPORT / "automatic_method_report.md").write_text(method, encoding="utf-8")
    print(json.dumps({"all_passed": report_json["all_passed"], "samples": len(samples), "scenes": len(scene_rows), "status": dict(status_counts)}, ensure_ascii=False))
    if not report_json["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
