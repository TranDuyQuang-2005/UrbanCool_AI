# Phạm vi snapshot nộp bài

## Bao gồm

- Mã nguồn Phase 1–18 và Parallel Development P1–P8 trong `scripts/`, `src/`, `earth_engine/`.
- Canonical runner, watchdog, scheduler, storage policy, reconciler, audit và recovery code.
- Model A, Model B, hotspot, feature engineering, data QC và validation code.
- 47 test khoa học/kỹ thuật được phát hiện tại thời điểm đóng gói.
- 14 config/schema/registry không chứa secret.
- Database schema, API contract, migrations và review API/frontend.
- WebGIS Annual 2025 byte-identical với Git release đã phát hành.
- Báo cáo/tables/figures tổng hợp đã chọn và hai forecasting manifests.
- Dependency manifests, `.env.example`, data manifest và mẫu schema tổng hợp.

## Loại trừ

- `.runtime/`, checkpoint, registry, accounting, heartbeat, mutable logs và remote task state.
- Raw satellite imagery, full master dataset, Historical Full và full per-cell missingness table.
- Blind 2026 targets, manifests xuất dữ liệu, model lock và mọi dữ liệu protected holdout.
- OAuth store, service-account file, `.env`, database credential, Vercel/GitHub token và private review keys.
- `.venv`, cache, `node_modules`, model binaries, archives và duplicated audit exports.
- Private/multispectral reference imagery của review tool; chỉ source code của công cụ được đưa vào.

Tệp `scripts/probe_phase13_2026_holdout.py` và `configs/final_test_registry.json` được giữ vì là source/guard logic. Chúng không chứa target, row, export hay credential của blind 2026; registry khóa `training_authorized` và `export_authorized` ở `false`.

## Quyết định repository

Workspace gốc có Git metadata nhưng chưa có commit hoặc remote và chứa runtime/dataset đang thay đổi. Vì vậy snapshot sạch được tạo trong repository riêng, tránh thay đổi index/working tree mà Historical Full đang sử dụng và tránh công khai lịch sử chưa kiểm tra.

