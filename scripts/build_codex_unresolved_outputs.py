from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "UrbanCool_AI_Drafts_Review_Interactive"
SOURCE = ROOT / "ai_results.json"
JSON_OUT = ROOT / "codex_unresolved_suggestions.json"
CSV_OUT = ROOT / "codex_unresolved_report.csv"
SUMMARY_OUT = ROOT / "codex_unresolved_summary.json"
VALID = {"WATER", "TREES", "GRASS", "FLOODED_VEGETATION", "CROPS", "SHRUB_SCRUB", "BUILT", "BARE", "SNOW_ICE"}
SOURCE_NAME = "CODEX_SUPPLEMENTARY_UNAPPROVED"


# Every decision below was made from the pixel content of both cell_500m and context
# panels. Context was used to check alignment; the 500 m crop determined dominance.
DECISIONS = [
    ("LC-1471_2298", "BARE", ["BUILT", "TREES", "WATER"], "MEDIUM", "Bãi cát/nền sáng liên tục chiếm phần lớn ô; cây, công trình và dải nước chỉ nằm ở rìa."),
    ("LC-1453_2291", "BARE", ["TREES", "BUILT"], "MEDIUM", "Nền đất nâu trống chiếm ưu thế ở cả hai cảnh, xen các cụm cây và vài mái/công trình."),
    ("LC-1465_2296", "WATER", ["BARE", "BUILT"], "MEDIUM", "Mặt nước tối liên tục ở giữa và nửa dưới ô, lớn hơn nền đất và công trình ven bờ."),
    ("LC-1465_2303", "BUILT", ["BARE", "WATER"], "MEDIUM", "Cụm công trình và bề mặt xây dựng chiếm tâm ô; nước nằm chủ yếu ở mép trái."),
    ("LC-1466_2296", "BUILT", ["TREES", "BARE"], "MEDIUM", "Mái/công trình sáng và đường nội bộ chiếm phần lớn nửa dưới và trái; cây tập trung phía trên-phải."),
    ("LC-1466_2298", "BUILT", ["BARE", "TREES"], "MEDIUM", "Đường chéo, mái và bề mặt xây dựng phủ phần lớn ô; đất trống và cây tạo các mảng nhỏ hơn."),
    ("LC-1467_2300", "BARE", ["BUILT", "TREES"], "MEDIUM", "Nền đất sáng/nâu ở khu đang san lấp chiếm ưu thế; đường và công trình đan xen nhưng không phủ kín."),
    ("LC-1468_2299", "BARE", ["BUILT", "TREES"], "MEDIUM", "Các mảng nền đất nâu/sáng chiếm phần lớn hai cảnh, xen đường, mái và cây."),
    ("LC-1469_2297", "TREES", ["BUILT", "BARE", "WATER"], "MEDIUM", "Tán cây xanh đậm chiếm phần lớn phần đất trong ô; bãi cát, nhà và biển nằm ở rìa."),
    ("LC-1364_2436", "BUILT", ["BARE", "TREES"], "MEDIUM", "Mái lớn, đường và cụm xây dựng chiếm phần lớn ô; nền đất trống chỉ là mảng phía trên."),
    ("LC-1367_2423", "BUILT", ["TREES", "BARE"], "LOW", "Tuyến đường rộng cùng các bề mặt xây dựng nổi bật, nhưng cây và đất trống vẫn chiếm phần đáng kể."),
    ("LC-1367_2424", "BUILT", ["TREES"], "LOW", "Khu dân cư/mái dày ở nửa trên nhỉnh hơn vùng cây ở nửa dưới; hai lớp khá gần nhau."),
    ("LC-1369_2419", "BUILT", ["TREES"], "MEDIUM", "Mái và đường phân bố dày trên toàn ô ở cả hai ngày; cây xanh xen kẽ thành mảng nhỏ hơn."),
    ("LC-1370_2434", "BUILT", ["BARE", "WATER"], "MEDIUM", "Khu công trình/đường đang xây chiếm tâm và nửa dưới; kênh nước và đất trống nằm xung quanh."),
    ("LC-1372_2433", "BUILT", ["WATER", "BARE"], "LOW", "Công trình và đường chiếm phần đất quan sát được; một cảnh bị vùng trắng lớn nên chỉ giữ tin cậy thấp."),
    ("LC-1376_2384", "BUILT", ["TREES", "BARE"], "MEDIUM", "Đường, mái và bề mặt xây dựng phân bố trên phần lớn ô, xen cây và các lô đất nhỏ."),
    ("LC-1381_2384", None, ["WATER", "TREES", "BUILT"], "LOW", "Cảnh rõ cho thấy nước ở nửa dưới và đất có cây/công trình ở nửa trên gần cân bằng; cảnh còn lại bị mây che."),
    ("LC-1351_1921", "BUILT", ["TREES", "BARE"], "MEDIUM", "Tuyến đường rộng và dải xây dựng chiếm ưu thế theo đường chéo; cây và đất trống nằm xen kẽ."),
    ("LC-1352_1922", "BUILT", ["TREES", "BARE"], "MEDIUM", "Đường lớn cùng cụm mái/công trình chiếm phần lớn ô ở cả hai ngày; cây nằm thành cụm nhỏ."),
    ("LC-1353_1921", "BUILT", ["TREES"], "LOW", "Mái và đường nhỉnh hơn các mảng cây nhưng lớp phủ hỗn hợp mạnh và một cảnh có mây ở rìa."),
    ("LC-1355_1923", "TREES", ["BUILT", "BARE"], "MEDIUM", "Tán cây xanh đậm chiếm phần lớn nửa dưới và giữa ô; đường và khu xây dựng nằm phía trên."),
    ("LC-1356_1923", "BUILT", ["TREES", "BARE"], "MEDIUM", "Cụm mái, đường và nền xây dựng chiếm tâm ô; cây tập trung ở rìa và các khoảng xen kẽ."),
    ("LC-1358_1931", "BUILT", ["BARE", "TREES"], "MEDIUM", "Tuyến đường rộng và bề mặt công nghiệp/xây dựng chiếm ưu thế rõ; cây nằm ở mép trên và dưới."),
    ("LC-1371_2426", "BARE", ["TREES", "SHRUB_SCRUB"], "LOW", "Cảnh không mây cho thấy mảng đất nâu lớn nhỉnh hơn thảm xanh; cảnh kia bị mây nên chưa thể nâng tin cậy."),
    ("LC-1453_2309", "WATER", ["TREES", "FLOODED_VEGETATION"], "MEDIUM", "Các ao/kênh tối liên tục chiếm phần lớn ô ở cả hai cảnh; bờ và thực vật tạo dải hẹp."),
    ("LC-1454_2309", "WATER", ["TREES", "FLOODED_VEGETATION", "BUILT"], "LOW", "Mặt nước ao/kênh nhỉnh hơn các bờ phủ xanh và cụm mái ở góc trên; ranh giới lớp khá dày đặc."),
    ("LC-1457_2308", "WATER", ["TREES"], "HIGH", "Mặt nước bao quanh và phủ phần lớn ô ở cả hai ngày; phần đất có cây chỉ là đảo ở góc trên-phải."),
    ("LC-1457_2309", "WATER", ["TREES", "FLOODED_VEGETATION"], "MEDIUM", "Mạng ao/kênh tối chiếm ưu thế ổn định; bờ cây và đường chia ô thành các dải nhỏ."),
    ("LC-1465_2307", None, ["TREES", "BARE", "BUILT"], "LOW", "Thảm xanh, nền nâu và đường/công trình đan xen, không lớp nào chiếm ưu thế đủ rõ trong cả hai cảnh."),
    ("LC-1466_2306", "WATER", ["TREES", "FLOODED_VEGETATION", "BUILT"], "MEDIUM", "Các mặt ao tối phủ phần lớn tâm ô; thảm cây và vài mái sáng nằm dọc bờ."),
    ("LC-1467_2306", "WATER", ["TREES", "FLOODED_VEGETATION"], "MEDIUM", "Mạng ao/kênh rộng lặp lại ở hai ngày và lớn hơn các dải bờ phủ thực vật."),
    ("LC-1463_2293", "CROPS", ["BARE", "GRASS", "WATER"], "MEDIUM", "Các dải/lô canh tác xanh có hình học rõ chiếm phần lớn phần đất; bãi cát và biển nằm dọc rìa."),
    ("LC-1461_2291", "BARE", ["TREES", "BUILT", "WATER"], "MEDIUM", "Nền đất nâu/sáng ven bờ chiếm phần lớn ô; cây, nhà và nước chỉ xen thành mảng nhỏ hơn."),
    ("LC-1462_2292", "BARE", ["TREES", "WATER"], "MEDIUM", "Mảng nền nâu trống chiếm ưu thế phía trong bờ biển ở cả hai cảnh, xen các cụm cây thưa."),
    ("LC-1467_2296", "TREES", ["BARE", "BUILT"], "LOW", "Thảm cây nhỉnh hơn đất nâu và công trình nhưng các lớp đan xen và một cảnh bị mây ở tâm."),
    ("LC-1450_2295", "SHRUB_SCRUB", ["BARE", "TREES", "BUILT"], "MEDIUM", "Thảm cây bụi nâu-xanh thấp phủ liên tục phần lớn ô; đất trống, cây dày và vài mái chỉ xen cục bộ."),
    ("LC-1451_2295", "SHRUB_SCRUB", ["TREES", "BARE"], "MEDIUM", "Bề mặt nâu-xanh loang liên tục, không có tán cây dày hay hình học ruộng rõ; phù hợp cây bụi/thảm thấp."),
    ("LC-1451_2296", "SHRUB_SCRUB", ["TREES", "BARE"], "MEDIUM", "Thảm thấp nâu-xanh chiếm gần toàn ô ở hai ngày, xen vài cụm cây đậm và khoảng đất sáng."),
    ("LC-1452_2292", "SHRUB_SCRUB", ["TREES", "BARE", "BUILT"], "MEDIUM", "Thảm nâu-xanh dạng bụi phủ phần lớn ô; một dải sáng và vài mái ở mép không chiếm ưu thế."),
    ("LC-1452_2293", "SHRUB_SCRUB", ["TREES", "BARE"], "MEDIUM", "Cây bụi/thảm thấp nâu-xanh liên tục chiếm ưu thế, với một cụm cây xanh đậm nhỏ ở phía phải."),
    ("LC-1452_2294", "SHRUB_SCRUB", ["TREES", "BARE", "BUILT"], "MEDIUM", "Thảm thấp nâu-xanh phủ phần lớn ô; công trình và cây dày chỉ là các đốm nhỏ rải rác."),
    ("LC-1454_2286", "SHRUB_SCRUB", ["TREES", "BARE", "BUILT"], "LOW", "Cảnh rõ cho thấy thảm bụi nâu-xanh chiếm ưu thế; cảnh còn lại có mây lớn nên giữ tin cậy thấp."),
    ("LC-1460_2291", "SHRUB_SCRUB", ["TREES", "BARE", "WATER"], "MEDIUM", "Thảm bụi thưa nâu-xanh phủ phần lớn ô, xen cây đậm, một kênh nhỏ và đường ở mép."),
    ("LC-1460_2292", "CROPS", ["GRASS", "BARE", "TREES"], "MEDIUM", "Các lô xanh và nâu có ranh hình học rõ chiếm phần lớn ô, phù hợp đất canh tác hơn tán cây liên tục."),
    ("LC-1461_2292", "CROPS", ["TREES", "BARE", "BUILT"], "LOW", "Mô-típ lô canh tác và đường chia thửa chiếm ưu thế nhẹ, nhưng cây, đất nâu và mái xen dày."),
    ("LC-1463_2307", "WATER", ["TREES", "FLOODED_VEGETATION"], "MEDIUM", "Mặt ao/kênh tối chiếm phần lớn nửa dưới và trái; bờ phủ xanh nằm thành dải hẹp."),
    ("LC-1468_2297", "BUILT", ["TREES", "BARE"], "LOW", "Mái/bề mặt sáng cùng đường chiếm ưu thế nhẹ so với cây và đất nâu; cảnh thứ hai hơi mờ."),
    ("LC-1470_2299", "BUILT", ["TREES", "BARE"], "MEDIUM", "Bề mặt sáng của đường/khu xây dựng chiếm nửa trên và trung tâm; thảm xanh chủ yếu ở nửa dưới."),
    ("LC-1368_2432", None, ["BARE", "TREES", "GRASS"], "LOW", "Mảng xanh và nền nâu gần cân bằng trong ô, không đủ chi tiết để phân biệt cây, cỏ và đất trống chiếm ưu thế."),
    ("LC-1371_2431", "WATER", ["BUILT", "BARE"], "MEDIUM", "Mặt nước tối bao quanh cụm đất/công trình và chiếm diện tích nhỉnh hơn phần đất trong cả hai cảnh."),
    ("LC-1371_2433", None, ["WATER", "BARE", "BUILT"], "LOW", "Đảo đất/công trình và nước xung quanh có mức chiếm ưu thế gần nhau; một cảnh còn bị vùng trắng che."),
    ("LC-1375_2383", "TREES", ["BUILT", "GRASS"], "MEDIUM", "Thảm cây xanh chiếm phần lớn nửa dưới và phải; đường và các ô xây dựng nhỏ nằm ở phía trên."),
    ("LC-1346_1922", "WATER", ["TREES"], "MEDIUM", "Trong cảnh duy nhất, mặt nước xanh chiếm phần lớn ô; mảng cây tối nằm ở phía phải. Thiếu cảnh đối chiếu nên không dùng HIGH."),
    ("LC-1351_1920", "BUILT", ["TREES", "BARE"], "MEDIUM", "Tuyến đường rộng và các bề mặt xây dựng chạy xuyên ô; cây và đất trống chia thành các mảng nhỏ hơn."),
    ("LC-1357_1932", None, ["WATER", "TREES", "BUILT"], "LOW", "Nước ở trái và thảm cây/công trình ở phải gần cân bằng, hai ngày không làm rõ lớp chiếm ưu thế."),
    ("LC-1359_1928", "TREES", ["BUILT", "BARE"], "MEDIUM", "Tán cây xanh đậm phủ phần lớn ô ở cả hai ngày; các mái sáng và nền trống chỉ tạo cụm nhỏ."),
    ("LC-1359_1931", "TREES", ["BUILT", "BARE"], "MEDIUM", "Thảm cây chiếm phần lớn phía trên đường lớn; đường, mái và nền đất nằm chủ yếu ở nửa dưới."),
    ("LC-1454_2295", "WATER", ["TREES", "FLOODED_VEGETATION", "BARE"], "MEDIUM", "Mạng ao/kênh tối chiếm ưu thế rõ trong ô; bờ và nền nâu chỉ là dải hẹp giữa các ao."),
    ("LC-1454_2296", "WATER", ["TREES", "FLOODED_VEGETATION"], "HIGH", "Các ao nước tối liên tục phủ phần lớn ô ở cả hai cảnh, với bờ thực vật rất hẹp."),
    ("LC-1455_2295", "WATER", ["TREES", "FLOODED_VEGETATION"], "HIGH", "Mặt nước ao rộng và liên tục chiếm ưu thế ở hai ngày; phần đất/bờ chỉ tập trung ở mép dưới."),
    ("LC-1456_2296", "WATER", ["BARE", "BUILT"], "MEDIUM", "Các ao/kênh tối chiếm phần lớn ô; nền sáng và khu xây dựng nằm ở góc trái và mép trên."),
    ("LC-1458_2309", "WATER", ["TREES", "BUILT", "FLOODED_VEGETATION"], "MEDIUM", "Mặt ao/kênh chiếm phần lớn vùng giữa các đường bờ; vài mái sáng và cây không tạo mảng lớn hơn."),
    ("LC-1464_2305", "WATER", ["TREES", "FLOODED_VEGETATION", "BUILT"], "HIGH", "Nước phủ phần lớn nửa dưới và các ao trong ô ở cả hai ngày; đất/công trình chỉ nằm dọc mép trên."),
    ("LC-1464_2307", "WATER", ["TREES", "FLOODED_VEGETATION", "BUILT"], "MEDIUM", "Các ao và kênh tối chiếm ưu thế, xen đảo/bờ cây và một số mái nhỏ."),
    ("LC-1465_2305", "WATER", ["BUILT", "TREES", "FLOODED_VEGETATION"], "LOW", "Nước trong ao và vùng ven bờ nhỉnh hơn dải nhà/đường ở giữa, nhưng hỗn hợp lớp mạnh nên giữ LOW."),
    ("LC-1465_2306", "WATER", ["TREES", "FLOODED_VEGETATION"], "HIGH", "Hệ thống ao nước tối chiếm gần toàn ô, chỉ bị chia bởi bờ hẹp và một vài mái ở mép."),
    ("LC-1466_2305", "WATER", ["TREES", "BUILT"], "MEDIUM", "Mặt nước ở nửa dưới và các ao phía trong chiếm ưu thế; đường/công trình tập trung ở mép trên."),
    ("LC-1467_2305", None, ["WATER", "BUILT", "TREES"], "LOW", "Ao/nước, đường/công trình và thảm xanh chia ô thành các phần gần nhau, không có lớp trội ổn định."),
    ("LC-1468_2305", None, ["WATER", "TREES", "FLOODED_VEGETATION"], "LOW", "Mặt ao và thảm thực vật trên bờ có mức chiếm ưu thế gần nhau; RGB 10 m không tách được thực vật ngập."),
    ("LC-1471_2299", "BUILT", ["WATER", "BARE", "TREES"], "MEDIUM", "Bề mặt công nghiệp/đường sáng chiếm phần lớn nửa trên; vùng nước/thảm tối nằm ở nửa dưới."),
    ("LC-1472_2300", "WATER", ["TREES", "FLOODED_VEGETATION"], "LOW", "Mảng ao tối lớn ở tâm cùng các kênh chiếm ưu thế nhẹ so với bờ phủ xanh; ranh giới không sắc nét."),
    ("LC-1472_2301", "WATER", ["BARE", "TREES", "FLOODED_VEGETATION"], "MEDIUM", "Các ao/kênh tối chiếm phần lớn nửa phải và dưới; nền nâu tập trung phía trái-trên."),
    ("LC-1473_2300", "BARE", ["TREES", "WATER", "BUILT"], "MEDIUM", "Dải bãi cát sáng rộng chiếm phần lớn ô; cây, nước và công trình chỉ nằm hai bên dải cát."),
    ("LC-1374_2384", None, ["TREES", "WATER", "FLOODED_VEGETATION", "BUILT"], "LOW", "Cây, nước/ao và bề mặt xây dựng đan xen; ảnh mờ và mây ở rìa không cho thấy lớp chính rõ ràng."),
    ("LC-1359_1934", "WATER", ["TREES"], "MEDIUM", "Vịnh/mặt nước xanh chiếm phần lớn ô ở cả hai ngày; bờ có cây chỉ tạo dải ở phía dưới-phải."),
]


def dates(scene_ids: list[str]) -> list[str]:
    found = []
    for scene_id in scene_ids:
        match = re.search(r"_(20\d{6})_", scene_id)
        if match:
            raw = match.group(1)
            found.append(f"{raw[:4]}-{raw[4:6]}-{raw[6:]}")
    return found


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    unresolved = [d for d in source["drafts"] if d["proposed_primary_label"] is None]
    source_by_id = {d["sample_id"]: d for d in unresolved}
    decision_ids = [d[0] for d in DECISIONS]
    assert len(unresolved) == 75
    assert len(DECISIONS) == len(set(decision_ids)) == 75
    assert set(decision_ids) == set(source_by_id)

    suggestions = []
    for sample_id, primary, secondary, confidence, evidence in DECISIONS:
        src = source_by_id[sample_id]
        scene_ids = list(src["scene_ids"])
        assert primary is None or primary in VALID
        assert set(secondary) <= VALID and primary not in secondary
        assert confidence in {"LOW", "MEDIUM", "HIGH"}
        date_text = ", ".join(dates(scene_ids)) or "không đọc được ngày"
        notes = (
            f"Quan sát trực tiếp crop 500 m và dùng context để kiểm tra vị trí cho "
            f"{len(scene_ids)} cảnh ngày {date_text}. {evidence} "
            "Đây là đề xuất AI chưa được duyệt; không dùng Dynamic World và không đo tỷ lệ diện tích."
        )
        suggestions.append(
            {
                "sample_id": sample_id,
                "proposed_primary_label": primary,
                "secondary_labels": secondary,
                "confidence": confidence,
                "mixed_cover": len(secondary) > 0,
                "notes": notes,
                "scene_ids": scene_ids,
                "proposal_source": SOURCE_NAME,
            }
        )

    JSON_OUT.write_text(json.dumps({"suggestions": suggestions}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id", "proposed_primary_label", "secondary_labels", "confidence",
                "mixed_cover", "scene_ids", "evidence", "review_status", "proposal_source",
            ],
        )
        writer.writeheader()
        for row in suggestions:
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "proposed_primary_label": row["proposed_primary_label"] or "UNRESOLVED",
                    "secondary_labels": "|".join(row["secondary_labels"]),
                    "confidence": row["confidence"],
                    "mixed_cover": str(row["mixed_cover"]).lower(),
                    "scene_ids": "|".join(row["scene_ids"]),
                    "evidence": row["notes"],
                    "review_status": "HUMAN_REVIEW_REQUIRED",
                    "proposal_source": row["proposal_source"],
                }
            )

    labels = Counter(row["proposed_primary_label"] or "UNRESOLVED" for row in suggestions)
    confidence = Counter(row["confidence"] for row in suggestions)
    summary = {
        "initially_unresolved": len(unresolved),
        "suggestions_with_label": len(unresolved) - labels["UNRESOLVED"],
        "still_unresolved": labels["UNRESOLVED"],
        "label_distribution": {key: labels.get(key, 0) for key in sorted(VALID | {"UNRESOLVED"})},
        "confidence_distribution": {key: confidence.get(key, 0) for key in ("HIGH", "MEDIUM", "LOW")},
        "scene_count_checked": sum(len(row["scene_ids"]) for row in suggestions),
        "reference_images_checked": sum(len(row["scene_ids"]) * 2 for row in suggestions),
        "pending_reference_unchanged": ["LC-1352_1927", "LC-1347_1922", "LC-1353_1927"],
        "human_approved": False,
        "proposal_source": SOURCE_NAME,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
