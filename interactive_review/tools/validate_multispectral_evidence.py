"""Validate multispectral evidence accounting and write an honest handoff report."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "auto_qc" / "auto_drafts.json"
EVIDENCE_ROOT = ROOT / "multispectral_evidence"
EVIDENCE = EVIDENCE_ROOT / "multispectral_evidence.json"
QUEUE = EVIDENCE_ROOT / "independent_calibration_queue.json"
REPORT = PROJECT / "reports" / "landcover_multispectral_qc_2026-11-24"


def primary(sample: dict) -> dict | None:
    return next((x for x in sample.get("scenes", []) if x.get("scene_id") == sample.get("primary_scene_id")), None)


def main() -> None:
    auto = json.loads(AUTO.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    tests = []

    def check(name: str, passed: bool, detail="") -> None:
        tests.append({"test": name, "passed": bool(passed), "detail": detail})

    samples = evidence["samples"]
    scenes = [x for s in samples for x in s.get("scenes", []) if x.get("status") == "EVIDENCE_READY"]
    check("sample_count_400", len(samples) == 400, len(samples))
    check("unique_sample_ids", len({x["sample_id"] for x in samples}) == 400)
    check("missing_reference_3", sum(x["status"] == "MISSING_REFERENCE" for x in samples) == 3)
    check("evidence_ready_samples_397", sum(x["status"] == "EVIDENCE_READY" for x in samples) == 397)
    check("processed_scene_count_777", len(scenes) == 777, len(scenes))
    check("provenance_unapproved", all(x.get("provenance") == "AUTO_DRAFT_UNAPPROVED" for x in scenes))
    check("no_dynamic_world_assets", all("dynamic" not in json.dumps(x.get("assets", {})).lower() for x in scenes))
    check("ten_required_bands", all(x.get("bands_used") == ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"] for x in scenes))
    bad_fraction, bad_grid, bad_semantic, bad_images = [], [], [], []
    for scene in scenes:
        total = sum(scene["evidence_fractions"].values())
        if abs(total - 1) > 1e-6:
            bad_fraction.append((scene["sample_id"], scene["scene_id"], total))
        grid_area = sum(x["polygon_area_m2"] for x in scene["grid_10x10"])
        if len(scene["grid_10x10"]) != 100 or abs(grid_area - scene["polygon_area_m2"]) > .05:
            bad_grid.append((scene["sample_id"], scene["scene_id"], len(scene["grid_10x10"]), grid_area))
        semantic = scene["nine_class_area_fractions"]
        if any(value is not None for key, value in semantic.items() if key != "WATER"):
            bad_semantic.append((scene["sample_id"], scene["scene_id"]))
        try:
            reference = ROOT / "reference" / scene["sample_id"] / scene["scene_id"] / "cell_500m.png"
            sizes = [Image.open(ROOT / scene[k]).size for k in ("evidence_overlay_path", "cluster_overlay_path")]
            sizes.append(Image.open(reference).size)
            if len(set(sizes)) != 1:
                bad_images.append((scene["sample_id"], scene["scene_id"], sizes))
        except Exception as error:
            bad_images.append((scene["sample_id"], scene["scene_id"], str(error)))
    check("exclusive_evidence_sum", not bad_fraction, bad_fraction[:5])
    check("grid_exact_area", not bad_grid, bad_grid[:5])
    check("unvalidated_classes_remain_null", not bad_semantic, bad_semantic[:5])
    check("overlay_dimensions_match", not bad_images, bad_images[:5])
    check("calibration_labels_blank", all(x.get("user_label") is None for x in queue["items"]))

    auto_samples = auto["samples"]
    available = [x for x in auto_samples if x["status"] == "AUTO_DRAFT_AVAILABLE"]
    insufficient = [x for x in auto_samples if x["status"] == "AUTO_DRAFT_INSUFFICIENT_EVIDENCE"]
    unknown_available = [primary(x)["unclassified_fraction"] for x in available]
    significant_unknown = sum((primary(x) or {}).get("unclassified_fraction", 1) >= .20 for x in auto_samples if x["status"] != "MISSING_REFERENCE")
    broad_dominants = Counter()
    scene_by_sample = {x["sample_id"]: x for x in samples}
    for auto_sample in auto_samples:
        p = primary(auto_sample)
        if not p:
            continue
        e_sample = scene_by_sample[auto_sample["sample_id"]]
        e_scene = next((x for x in e_sample.get("scenes", []) if x.get("scene_id") == p["scene_id"]), None)
        if e_scene:
            candidates = {k: v for k, v in e_scene["evidence_fractions"].items()
                          if k not in {"CLOUD","CLOUD_SHADOW","NODATA","QUALITY_UNCERTAIN"}}
            broad_dominants[max(candidates, key=candidates.get)] += 1

    summary = {
        "samples_total": 400, "samples_with_images": 397, "scenes_processed": len(scenes),
        "semantic_drafts_available": len(available),
        "semantic_primary_class_area_proven": len(available),
        "semantic_draft_distribution": {"WATER": len(available)},
        "samples_unknown_at_least_20_percent": significant_unknown,
        "samples_insufficient_semantic_evidence": len(insufficient),
        "missing_reference": 3,
        "available_unknown_fraction": {
            "min": min(unknown_available), "median": statistics.median(unknown_available),
            "mean": statistics.mean(unknown_available), "max": max(unknown_available),
        },
        "primary_scene_broad_evidence_dominants_not_semantic_labels": dict(broad_dominants),
        "independent_calibration_cells_prepared": len(queue["items"]),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": "urbancool-multispectral-validation-v1",
              "all_passed": all(x["passed"] for x in tests), "tests": tests, "summary": summary,
              "accuracy_statement": "NOT_MEASURED_NO_INDEPENDENT_CONFUSION_MATRIX"}
    (REPORT / "validation_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["sample_id","scene_id","OPEN_WATER","DENSE_GREEN_VEGETATION",
              "HERBACEOUS_OR_CROP_VEGETATION","DRY_MINERAL_OR_IMPERVIOUS",
              "MOIST_MIXED_SURFACE","SPECTRAL_AMBIGUOUS","CLOUD","CLOUD_SHADOW","NODATA","QUALITY_UNCERTAIN"]
    with (REPORT / "scene_evidence_fractions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scene in scenes:
            writer.writerow({"sample_id": scene["sample_id"], "scene_id": scene["scene_id"], **scene["evidence_fractions"]})

    audit = f"""# Kiểm toán và mở rộng bằng chứng đa phổ QC

## Kết quả kiểm toán phương pháp WATER hiện tại

- Band thực sự đã dùng trước khi mở rộng: B3, B4, B8, B11, B12; SCL 20 m chỉ làm QA mask.
- WATER yêu cầu đồng thời MNDWI ≥ 0,25; NDVI ≤ 0,15; NIR < 0,18; SWIR1 < 0,12; AWEI > 0.
- Trong 88 mẫu `AUTO_DRAFT_AVAILABLE`, UNKNOWN: min {min(unknown_available):.2%}, trung vị {statistics.median(unknown_available):.2%}, trung bình {statistics.mean(unknown_available):.2%}, max {max(unknown_available):.2%}.
- {sum(x >= .30 for x in unknown_available)}/88 mẫu vẫn còn UNKNOWN ≥30%. Trạng thái available chỉ chứng minh WATER lớn hơn toàn bộ phần chưa giải quyết ở cảnh chính, không phải 100% polygon đã được chú giải.
- 309 mẫu thiếu bằng chứng vì WATER không thắng tổng UNKNOWN + vùng hạn chế chất lượng; 206/309 không có WATER trong cảnh chính và UNKNOWN trung vị là 98,24%.
- Chỉ 88/397 mẫu có cảnh chính đủ điều kiện đề xuất lớp chính theo quy tắc diện tích hiện hành; lớp đề xuất duy nhất là WATER.

## Mở rộng đã triển khai

Đã đọc B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 và tính NDVI, NDRE, MNDWI, NDMI, NDBI, BSI, EVI2, AWEI, brightness. SCL vẫn chỉ là mask chất lượng. Tất cả {len(scenes)} cảnh được phân đoạn thành các nhóm bằng chứng loại trừ lẫn nhau trên đúng polygon: nước mở; thực vật xanh dày; thực vật thân thảo/cây trồng; khoáng khô/bề mặt không thấm; bề mặt ẩm hỗn hợp; mơ hồ; và các vùng QA.

Các nhóm rộng **không được ghi thành nhãn 9 lớp**. Built–bare có đáp ứng phổ gần nhau; trees–crops–grass–shrub cần hình thái và chuỗi thời gian/nhãn độc lập; flooded vegetation cần mask kiểm chứng; snow/ice không có bằng chứng đáng tin cậy ở miền nghiên cứu nhiệt đới. Vì vậy chỉ WATER có fraction semantic; tám lớp khác vẫn `null`.

MiniBatch K-means sáu cụm/scene được tạo để hỗ trợ nhìn ranh giới, nhưng cụm không mang tên lớp và không được cộng vào fraction semantic.

## Tập hiệu chuẩn độc lập

Đã chuẩn bị {len(queue['items'])} ô 10×10 phân tầng theo bằng chứng phổ trong `independent_calibration_queue.json`. Trường nhãn ban đầu để trống; không dùng Dynamic World, 389 proposal cũ hoặc 9 review mức-sample làm Ground Truth. Cần người dùng xác nhận mask/cell, khóa tập calibration/test theo không gian, rồi mới huấn luyện RF/GBM hoặc mô hình phân đoạn và lập confusion matrix riêng từng lớp.

## Kiểm chứng và giới hạn

LC-1450_2296 và LC-1473_2300 đã được xử lý cả hai cảnh. Kết quả cho thấy vùng WATER/TREES/BARE hỗn hợp vẫn cần người dùng: LC-1473_2300 có nước mở và khoáng/xây dựng gần nhau, cộng phần mơ hồ/QA; không có ưu thế semantic chắc chắn. Không báo cáo accuracy, precision, recall hoặc IoU vì chưa có mask pixel độc lập.
"""
    (REPORT / "multispectral_method_audit.md").write_text(audit, encoding="utf-8")
    print(json.dumps({"all_passed": result["all_passed"], **summary}, ensure_ascii=False))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
