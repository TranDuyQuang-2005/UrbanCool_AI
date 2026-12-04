# Kiểm kê mã nguồn

Snapshot ban đầu được tạo từ allowlist, không dùng `git add .` hoặc sao chép toàn bộ workspace.

| Nhóm | Nội dung |
|---|---|
| `scripts/` | 197 file điều phối, thu thập, QC, feature, model, annual/historical, audit, package và recovery |
| `src/` | 34 module dữ liệu, forecasting, hotspot, monitoring, validation và parallel-development adapters |
| `tests/` | 47 test cho schema, scientific gates, task control, atomic recovery, storage, runner và WebGIS |
| `configs/` | 14 schema/registry/policy/config đã loại secret |
| `tools/` | 8 validator/integration/packaging tools |
| `earth_engine/` | Hai workflow JavaScript độc lập và README |
| `interactive_review/` | 10 công cụ chuẩn bị/nhúng/kiểm định review evidence; không kèm private imagery |
| `vercel_review/` | API, security, database, migration, offline bundle, frontend và script vận hành; không kèm private data/key |
| `webgis/` | 25 file của static Annual 2025 public release |
| `architecture/` | OpenAPI contract và PostgreSQL/PostGIS schema proposal |
| `docs/research_report/` | Báo cáo học thuật P1–P8, bảng và hình tổng hợp đã chọn |

Mã nguồn root bổ sung: `run_stage06.py`, `verify_stage06.py`, `build_report_xlsx.py`, dependency manifests và các manifest kiểm định pilot.

Không sao chép các bản duplicate trong `exports/`, recovery evidence, raw task folders hay package ZIP. Canonical implementation nằm ở root `scripts/`, `src/`, `tests/`, `configs/` và các thư mục source nêu trên.

