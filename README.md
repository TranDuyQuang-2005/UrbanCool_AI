# UrbanCool AI — Nghiên cứu nhiệt bề mặt đô thị

Repository mã nguồn nghiên cứu phục vụ bài dự thi **HUIT Data Science Challenge 2026**. UrbanCool AI xây dựng pipeline có thể kiểm tra lại để thu thập, chuẩn hóa và phân tích nhiệt độ bề mặt đất (Land Surface Temperature — LST), mức hỗ trợ quan sát, điểm nóng tương đối và khả năng ước lượng/dự báo trên lưới 500 m tại phạm vi nghiên cứu TP.HCM.

> LST là nhiệt độ bề mặt quan sát từ vệ tinh, không phải nhiệt độ không khí, chỉ số phơi nhiễm nhiệt hay đánh giá sức khỏe cộng đồng.

## Truy cập sản phẩm

- **Mã nguồn nghiên cứu:** repository này.
- **WebGIS Annual 2025:** https://urbancool-ai-five.vercel.app/
- **Mã nguồn WebGIS độc lập:** https://github.com/TranDuyQuang-2005/urbancool-ai-webgis

## Chủ thể repository

Chủ tài khoản GitHub đã xác minh trong phiên phát hành là `TranDuyQuang-2005`. Danh sách thành viên chính thức của đội thi không có trong artifact kỹ thuật đã kiểm chứng, vì vậy repository không tự suy đoán tên hoặc vai trò cá nhân; thông tin đó cần được đối chiếu với hồ sơ nộp bài của cuộc thi.

## Mục tiêu nghiên cứu

1. Xây dựng nền dữ liệu ô–tháng cho giai đoạn 2022–2025, bảo toàn giá trị thiếu và provenance.
2. Kiểm định LST, Dynamic World, ERA5-Land, WorldPop, địa hình và đặc trưng đường giao thông theo hợp đồng dữ liệu rõ ràng.
3. Xác định điểm nóng bề mặt tương đối theo tháng và mức độ thường xuyên có điều kiện theo hỗ trợ quan sát.
4. Tách biệt Model A — ước lượng/tái dựng cùng kỳ — khỏi Model B — dự báo LST tháng `t+1` theo strict-as-of.
5. Cung cấp WebGIS Annual 2025, schema database/API và cơ chế runner/watchdog có thể phục hồi mà không biến dự đoán nghiên cứu thành quan sát thật.

## Phạm vi và kết quả đã kiểm chứng

| Thành phần | Trạng thái tại snapshot nộp bài |
|---|---|
| Lưới nghiên cứu | 27.962 ô, danh nghĩa 500 m, EPSG:32648 |
| Phase 14 master contract | 1.342.176 khóa ô–tháng, 109 cột, không trùng khóa; dataset đầy đủ không được đưa lên GitHub |
| Annual 2025 LST | 335.544 khóa; 221.829 quan sát `qa_5`; coverage 66,11% |
| Annual hotspot | 1.138 ô nóng tương đối thường xuyên; 10.826 ô chưa đủ dữ liệu đánh giá |
| Model A | Kết quả nghiên cứu, không vận hành; A4 adaptive MAE 1,612 °C trên 15.082 dự đoán được chấp nhận, coverage đánh giá 38,628% |
| Model B | B0 có thiết kế nhưng chưa huấn luyện/kiểm định đầy đủ; B1/B2 bị khóa vì chưa đủ bằng chứng strict-as-of |
| Historical Full 2022–2024 | Đang thực thi độc lập; không tuyên bố hoàn thành và không đóng gói checkpoint/registry/log/dataset |
| Blind 2026 | Không có dữ liệu trong repository; các tham chiếu trong code chỉ là guard/registry bảo vệ holdout |
| WebGIS | Annual 2025 production public, static/offline-data architecture |

Số liệu, giới hạn và evidence map chi tiết nằm trong [`docs/research_report`](docs/research_report/00_README.md). Snapshot evidence được tạo ngày 2026-12-02; repository không suy diễn tiến độ Historical Full sau thời điểm đó.

## Pipeline tổng thể

```mermaid
flowchart LR
  A[Landsat 8/9 C2 L2] --> B[QA và LST]
  C[Dynamic World] --> D[Feature engineering]
  E[ERA5-Land] --> D
  F[WorldPop] --> D
  G[DEM + OSM] --> D
  B --> H[Ô-tháng 500 m]
  D --> H
  H --> I[QC + missingness]
  I --> J[Hotspot Annual 2025]
  I --> K[Model A]
  I --> L[Model B strict-as-of]
  J --> M[WebGIS]
  K --> M
  H --> N[PostgreSQL/PostGIS + API proposal]
```

Các bước điều khiển từ xa ghi identity của task, attempt, EECU, checksum và QC. Runner/watchdog dùng atomic writes, checkpoint có thể tiếp tục, fail-closed gates và chính sách lưu trữ E-drive-first. Những cơ chế này có trong `scripts/` và `tests/`; trạng thái runtime thật không được công bố.

## Cấu trúc repository

```text
architecture/         API contract và schema PostgreSQL/PostGIS đề xuất
configs/              schema, feature/source registry và cấu hình không chứa secret
data/                 manifest nguồn + mẫu schema tổng hợp, không phải dữ liệu nghiên cứu thật
docs/                 hướng dẫn tái lập, phạm vi submission và báo cáo evidence
earth_engine/         workflow Earth Engine giai đoạn đầu
interactive_review/   công cụ QC/review hình ảnh và multispectral
results/              manifest/metrics tổng hợp được phép công bố
scripts/              pipeline Phase 1–18, runner, watchdog, scheduler, audit, recovery
src/                  thư viện dữ liệu, feature, model, monitoring và P1–P8
tests/                test khoa học, storage, runner, recovery, WebGIS và API
tools/                validator và công cụ đóng gói
vercel_review/        API review, migration PostgreSQL và frontend review nội bộ
webgis/               đúng source release Annual 2025 đã triển khai
```

Danh mục chi tiết xem [`docs/SOURCE_INVENTORY.md`](docs/SOURCE_INVENTORY.md).

## Cài đặt

Yêu cầu Python 3.11 trở lên. Python 3.12 là môi trường đã dùng trên Windows.

```powershell
git clone https://github.com/TranDuyQuang-2005/UrbanCool_AI.git
cd UrbanCool_AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,earth-engine,geo,modeling,dashboard]"
Copy-Item .env.example .env
python scripts\check_environment.py
```

Không commit `.env`. Earth Engine sử dụng OAuth cục bộ của Google:

```powershell
earthengine authenticate
python scripts\check_earth_engine.py --project YOUR_EE_PROJECT
```

## Chạy lại từng thành phần

Các lệnh dưới đây chạy code nhưng không kèm quyền truy cập dịch vụ, quota hoặc dataset lớn.

```powershell
# Pilot Stage 06 đã đóng gói
python verify_stage06.py

# Kiểm tra schema/registry
python scripts\check_environment.py
python -m pytest tests\test_project.py tests\test_full_city_schema_registry.py -q

# Tạo lưới và audit ranh giới từ nguồn người dùng đã tải hợp lệ
python scripts\build_boundary.py --help
python scripts\build_grid.py --help
python scripts\audit_boundary_grid.py --help

# Thu thập và kiểm định feature qua Earth Engine
python scripts\probe_earth_engine_sources.py --help
python scripts\run_ee_sample_batch.py --help
python scripts\run_remote_sample_qc.py --help

# Model A / Model B
python scripts\run_phase15_model_a.py --help
python scripts\run_phase16_model_a.py --help
python scripts\train_forecasting.py --help
python scripts\evaluate_forecast_hotspots.py --help

# Annual 2025 và WebGIS
python scripts\analyze_phase18_annual.py --help
python scripts\validate_phase18_annual.py --help
python -m http.server 8000 --directory webgis
```

Không chạy `start_phase18_*`, resume, reconciler hoặc remote submission scripts nếu chưa có manifest, quota, storage gate và authorization phù hợp. Chi tiết tái lập theo cấp độ nằm trong [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Dữ liệu và tái lập

Repository không chứa raw imagery, master dataset, Historical Full, blind 2026, model binary hoặc runtime state. Thay vào đó có:

- [`data/DATA_MANIFEST.json`](data/DATA_MANIFEST.json): asset/source chính thức, vai trò, điều kiện giấy phép và trạng thái đóng gói.
- [`data/sample_cell_month.csv`](data/sample_cell_month.csv): ba hàng tổng hợp chỉ để minh họa schema; không dùng làm bằng chứng khoa học.
- `configs/full_city_dataset_schema.json` và các feature/source registry.
- Script thu thập/xử lý, checksum/provenance trong evidence và bảng kết quả tổng hợp.
- [`docs/DATA_SOURCES_AND_LICENSES.md`](docs/DATA_SOURCES_AND_LICENSES.md): nguồn tải, attribution và giới hạn phân phối.

Một bản tái lập đầy đủ cần tài khoản Earth Engine hợp lệ, quota, dữ liệu nguồn tại thời điểm chạy và ranh giới nghiên cứu được người chạy có quyền sử dụng. Kết quả có thể khác nếu catalog upstream hoặc phiên bản dữ liệu thay đổi.

## Database, API và WebGIS

- `architecture/database_schema_proposal.sql`: schema PostgreSQL/PostGIS đề xuất.
- `architecture/api_contract.yaml`: OpenAPI contract.
- `vercel_review/`: API review có migration và cơ chế cấu hình qua biến môi trường; không chứa credential thật.
- `webgis/`: website tĩnh đọc bundle Annual 2025; không phụ thuộc máy phát triển, Earth Engine hoặc PostgreSQL khi chạy.

## Kiểm thử

```powershell
python scripts\verify_public_snapshot.py
python -m compileall -q src scripts tools tests vercel_review interactive_review
node --check webgis\app.js
python -m pytest -q -p no:cacheprovider tests\test_full_city_schema_registry.py tests\test_forecast_hotspot.py tests\test_task_manifest.py tests\test_atomic_parquet_recovery.py
```

Toàn bộ test source vẫn được giữ, nhưng một số integration test yêu cầu artifact/dataset không được phân phối hoặc path canonical của workspace nghiên cứu. Không tạo fixture giả để ép PASS. Xem [`docs/TESTING.md`](docs/TESTING.md) để phân biệt smoke test công khai và full integration test.

## Giới hạn khoa học

- Annual hotspot là kết quả một năm có điều kiện theo hỗ trợ quan sát, không phải hotspot khí hậu đa năm.
- Missingness có cấu trúc theo mùa và không được đổi thành 0/“không nóng”.
- Dynamic World là xác suất lớp, không phải diện tích sử dụng đất đo trực tiếp.
- Model A chưa được nâng thành mô hình vận hành; sai số trên target thực sự thiếu là không quan sát được.
- Model B thiếu strict-as-of provenance để công bố dự báo tương lai đáng tin cậy.
- Không suy luận quan hệ nhân quả, hiệu quả can thiệp làm mát hay giảm rủi ro sức khỏe.
- Ranh giới nghiên cứu không được trình bày như ranh giới địa chính/pháp lý chính thức.

## Ghi nguồn

Attribution và điều khoản của Landsat/USGS, Dynamic World, Copernicus/ERA5, WorldPop, OpenStreetMap, OCHA/HDX và geoBoundaries được tổng hợp trong [`NOTICE.md`](NOTICE.md) và [`docs/DATA_SOURCES_AND_LICENSES.md`](docs/DATA_SOURCES_AND_LICENSES.md). Việc mã nguồn được công khai không cấp lại giấy phép cho dữ liệu upstream.

