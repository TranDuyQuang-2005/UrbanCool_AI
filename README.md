# UrbanCool AI – Nghiên cứu nhiệt độ bề mặt đô thị

UrbanCool AI là đề tài nghiên cứu được nhóm thực hiện trong khuôn khổ cuộc thi **HUIT Data Science Challenge 2026**, tập trung vào phân tích nhiệt độ bề mặt đất (Land Surface Temperature – LST) và xác định các khu vực có nhiệt độ bề mặt cao tại TP.HCM.

Đề tài sử dụng dữ liệu ảnh vệ tinh kết hợp với dữ liệu lớp phủ bề mặt, khí tượng, dân số, địa hình và giao thông để xây dựng hệ thống dữ liệu trên lưới không gian 500 m. Trên cơ sở đó, nhóm thực hiện phân tích sự phân bố nhiệt độ, xác định các điểm nóng tương đối và nghiên cứu khả năng ứng dụng Machine Learning trong ước lượng, dự báo LST.

## 1. Sản phẩm

- **WebGIS UrbanCool AI:** https://urbancool-ai-five.vercel.app/
- **Mã nguồn WebGIS:** https://github.com/TranDuyQuang-2005/urbancool-ai-webgis
- **Mã nguồn nghiên cứu:** https://github.com/TranDuyQuang-2005/UrbanCool_AI

WebGIS cho phép người dùng quan sát sự phân bố nhiệt độ bề mặt, các khu vực nóng tương đối và mức độ đầy đủ của dữ liệu quan sát trong năm 2025.

## 2. Mục tiêu nghiên cứu

- Xây dựng bộ dữ liệu không gian – thời gian phục vụ nghiên cứu nhiệt độ bề mặt tại TP.HCM trong giai đoạn 2022–2025.
- Thu thập, xử lý và tích hợp dữ liệu từ nhiều nguồn trên cùng một hệ thống lưới không gian 500 m.
- Phân tích sự phân bố nhiệt độ bề mặt theo không gian và thời gian.
- Xác định các điểm nóng tương đối và mức độ xuất hiện của chúng dựa trên dữ liệu quan sát.
- Nghiên cứu khả năng ứng dụng Machine Learning trong ước lượng nhiệt độ bề mặt cùng kỳ và dự báo nhiệt độ bề mặt tháng tiếp theo.
- Xây dựng WebGIS hỗ trợ trực quan hóa và khai thác kết quả nghiên cứu.

## 3. Nguồn dữ liệu

| Nguồn dữ liệu | Nội dung sử dụng |
|---|---|
| Landsat 8/9 Collection 2 Level 2 | Nhiệt độ bề mặt và thông tin chất lượng ảnh |
| Dynamic World | Xác suất các lớp phủ bề mặt |
| ERA5-Land | Các yếu tố khí tượng |
| WorldPop | Dữ liệu phân bố dân số |
| DEM | Đặc trưng địa hình |
| OpenStreetMap | Đặc trưng mạng lưới đường giao thông |

Dữ liệu từ các nguồn được chuẩn hóa theo hệ tọa độ và hệ thống lưới chung trước khi đưa vào quá trình phân tích. Các giá trị thiếu được giữ nguyên để phản ánh đúng tình trạng dữ liệu quan sát, thay vì mặc định bằng 0 hoặc thay thế bằng giá trị ước lượng.

Thông tin chi tiết về nguồn dữ liệu và điều kiện sử dụng được trình bày tại [DATA_SOURCES_AND_LICENSES.md](docs/DATA_SOURCES_AND_LICENSES.md).

## 4. Quy trình thực hiện

```mermaid
flowchart LR
    A[Landsat 8/9 C2 L2] --> B[QA và LST]
    C[Dynamic World] --> D[Feature Engineering]
    E[ERA5-Land] --> D
    F[WorldPop] --> D
    G[DEM và OSM] --> D
    B --> H[Dữ liệu ô-tháng 500 m]
    D --> H
    H --> I[Kiểm tra chất lượng dữ liệu]
    I --> J[Phân tích điểm nóng]
    I --> K[Model A]
    I --> L[Model B]
    J --> M[WebGIS]
    K --> M
    H --> N[PostgreSQL/PostGIS và API]
```

Quy trình nghiên cứu gồm các bước chính:

1. Xác định phạm vi nghiên cứu và xây dựng lưới không gian.
2. Thu thập dữ liệu thông qua Google Earth Engine và các nguồn dữ liệu liên quan.
3. Tiền xử lý, kiểm tra chất lượng và tổng hợp dữ liệu theo từng ô lưới và tháng.
4. Xây dựng các đặc trưng phục vụ phân tích và huấn luyện mô hình.
5. Phân tích nhiệt độ bề mặt và xác định các điểm nóng tương đối.
6. Thực nghiệm các phương pháp ước lượng và dự báo LST.
7. Trực quan hóa kết quả nghiên cứu trên WebGIS.

Do khối lượng dữ liệu và số lượng tác vụ xử lý tương đối lớn, nhóm xây dựng thêm cơ chế quản lý tác vụ, theo dõi tiến độ, kiểm tra dữ liệu đầu ra và tiếp tục xử lý khi quá trình thu thập dữ liệu bị gián đoạn.

## 5. Phạm vi và kết quả nghiên cứu

Các kết quả dưới đây được tổng hợp tại thời điểm ngày 02/12/2026.

| Nội dung | Kết quả |
|---|---|
| Phạm vi nghiên cứu | TP.HCM |
| Độ phân giải lưới | 500 m |
| Hệ tọa độ | EPSG:32648 |
| Số lượng ô lưới | 27.962 ô |
| Giai đoạn nghiên cứu | 2022–2025 |
| Bộ dữ liệu Phase 14 | 1.342.176 khóa ô–tháng, 109 cột |
| Tổng số khóa ô–tháng năm 2025 | 335.544 |
| Số quan sát LST đạt điều kiện `qa_5` | 221.829 |
| Tỷ lệ quan sát hợp lệ năm 2025 | 66,11% |
| Số ô nóng tương đối thường xuyên | 1.138 |
| Số ô chưa đủ dữ liệu đánh giá điểm nóng | 10.826 |

### 5.1. Phân tích điểm nóng bề mặt

Nhóm thực hiện phân tích điểm nóng tương đối theo từng tháng và tổng hợp mức độ xuất hiện của các điểm nóng trong năm 2025.

Việc xác định điểm nóng được thực hiện dựa trên các quan sát LST hợp lệ. Những khu vực không có đủ dữ liệu quan sát sẽ được phân loại riêng nhằm hạn chế sai lệch trong quá trình đánh giá.

Kết quả phân tích được sử dụng để xây dựng bản đồ nhiệt độ bề mặt và bản đồ điểm nóng trên WebGIS.

### 5.2. Model A – Ước lượng nhiệt độ bề mặt cùng kỳ

Model A được xây dựng nhằm nghiên cứu khả năng ước lượng và tái dựng nhiệt độ bề mặt dựa trên các đặc trưng không gian – thời gian.

Trong các phương pháp đã thực nghiệm, phương pháp A4 Adaptive đạt:

| Chỉ số | Kết quả |
|---|---:|
| MAE | 1,612 °C |
| Số dự đoán được chấp nhận | 15.082 |
| Tỷ lệ bao phủ tập đánh giá | 38,628% |

Kết quả trên phản ánh hiệu quả của phương pháp trên tập đánh giá có dữ liệu đối chiếu và đáp ứng điều kiện chấp nhận dự đoán. Model A hiện vẫn đang ở giai đoạn nghiên cứu, chưa được sử dụng như một mô hình vận hành chính thức.

### 5.3. Model B – Dự báo nhiệt độ bề mặt

Model B hướng đến bài toán dự báo nhiệt độ bề mặt của tháng tiếp theo (`t+1`).

Khác với Model A, bài toán dự báo yêu cầu các đặc trưng đầu vào phải có sẵn tại thời điểm dự báo nhằm tránh sử dụng thông tin từ tương lai.

Tại thời điểm tổng hợp kết quả, Model B0 đã được thiết kế nhưng chưa hoàn thành quá trình huấn luyện và kiểm định. Các phương án B1 và B2 cần bổ sung điều kiện dữ liệu trước khi tiếp tục thực nghiệm.

### 5.4. Dữ liệu lịch sử giai đoạn 2022–2024

Quá trình thu thập và kiểm tra chất lượng dữ liệu lịch sử trên toàn bộ khu vực nghiên cứu đang được tiếp tục thực hiện tại thời điểm tổng hợp báo cáo.

Đây là cơ sở để mở rộng phân tích theo nhiều năm, đánh giá sự thay đổi của các điểm nóng và phát triển các mô hình trong những giai đoạn nghiên cứu tiếp theo.

Các kết quả thực nghiệm và tài liệu nghiên cứu chi tiết được trình bày tại [docs/research_report](docs/research_report/00_README.md).

## 6. Cấu trúc thư mục

```text
UrbanCool_AI/
├── architecture/       # Thiết kế database và API
├── configs/            # Cấu hình nguồn dữ liệu và đặc trưng
├── data/               # Danh mục nguồn và dữ liệu mẫu
├── docs/               # Tài liệu nghiên cứu và hướng dẫn
├── earth_engine/       # Xử lý dữ liệu Google Earth Engine
├── interactive_review/ # Công cụ kiểm tra và đánh giá dữ liệu
├── results/            # Kết quả thực nghiệm tổng hợp
├── scripts/            # Pipeline xử lý dữ liệu và thực nghiệm
├── src/                # Mã nguồn xử lý dữ liệu và mô hình
├── tests/              # Kiểm thử hệ thống
├── tools/              # Công cụ hỗ trợ
├── vercel_review/      # API và giao diện kiểm tra dữ liệu
└── webgis/             # WebGIS Annual 2025
```

Thông tin chi tiết về các thành phần mã nguồn được trình bày tại [SOURCE_INVENTORY.md](docs/SOURCE_INVENTORY.md).

## 7. Cài đặt môi trường

Dự án sử dụng Python 3.11 trở lên. Môi trường phát triển chính của nhóm là Python 3.12 trên Windows.

### 7.1. Clone repository

```powershell
git clone https://github.com/TranDuyQuang-2005/UrbanCool_AI.git
cd UrbanCool_AI
```

### 7.2. Tạo môi trường ảo và cài đặt thư viện

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev,earth-engine,geo,modeling,dashboard]"
```

### 7.3. Thiết lập cấu hình

```powershell
Copy-Item .env.example .env
python scripts\check_environment.py
```

File `.env` được sử dụng để lưu cấu hình môi trường và không được đưa lên GitHub.

### 7.4. Kết nối Google Earth Engine

```powershell
earthengine authenticate

python scripts\check_earth_engine.py --project YOUR_EE_PROJECT
```

Cần có tài khoản Google Earth Engine và project hợp lệ để thực hiện các tác vụ thu thập dữ liệu từ xa.

## 8. Hướng dẫn chạy các thành phần

### Kiểm tra pipeline mẫu

```powershell
python verify_stage06.py
```

### Kiểm tra môi trường và cấu trúc dữ liệu

```powershell
python scripts\check_environment.py

python -m pytest tests\test_project.py tests\test_full_city_schema_registry.py -q
```

### Xây dựng lưới không gian

```powershell
python scripts\build_boundary.py --help
python scripts\build_grid.py --help
python scripts\audit_boundary_grid.py --help
```

### Thu thập và kiểm tra dữ liệu

```powershell
python scripts\probe_earth_engine_sources.py --help
python scripts\run_ee_sample_batch.py --help
python scripts\run_remote_sample_qc.py --help
```

### Thực nghiệm mô hình

```powershell
python scripts\run_phase15_model_a.py --help
python scripts\run_phase16_model_a.py --help
python scripts\train_forecasting.py --help
python scripts\evaluate_forecast_hotspots.py --help
```

### Phân tích dữ liệu năm 2025

```powershell
python scripts\analyze_phase18_annual.py --help
python scripts\validate_phase18_annual.py --help
```

### Chạy WebGIS trên máy cá nhân

```powershell
python -m http.server 8000 --directory webgis
```

Sau đó truy cập:

http://localhost:8000

Đối với các script thu thập dữ liệu hàng loạt, cần kiểm tra cấu hình, dung lượng lưu trữ, quyền truy cập và quota Google Earth Engine trước khi thực hiện.

Xem thêm hướng dẫn tại [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## 9. Dữ liệu nghiên cứu

Do khối lượng dữ liệu lớn, repository không lưu trữ toàn bộ ảnh vệ tinh, bộ dữ liệu nghiên cứu, dữ liệu lịch sử, tập kiểm định 2026 và các tệp mô hình đã huấn luyện.

Thay vào đó, repository cung cấp các thành phần cần thiết để tham khảo và thực hiện lại quy trình:

- [DATA_MANIFEST.json](data/DATA_MANIFEST.json): Danh mục các nguồn dữ liệu.
- [sample_cell_month.csv](data/sample_cell_month.csv): Dữ liệu tổng hợp minh họa cấu trúc bộ dữ liệu, không phải dữ liệu quan sát thực tế.
- `configs/full_city_dataset_schema.json`: Cấu trúc bộ dữ liệu nghiên cứu.
- Các script thu thập, tiền xử lý và kiểm tra chất lượng dữ liệu.
- Các bảng kết quả thực nghiệm và tài liệu nghiên cứu.

Để tái lập toàn bộ quá trình thực nghiệm, người dùng cần chuẩn bị dữ liệu nguồn, tài khoản Google Earth Engine, quota xử lý và tài nguyên lưu trữ phù hợp.

## 10. Database, API và WebGIS

Bên cạnh pipeline nghiên cứu, nhóm xây dựng các thành phần hỗ trợ quản lý và khai thác dữ liệu:

- `architecture/database_schema_proposal.sql`: Thiết kế cơ sở dữ liệu PostgreSQL/PostGIS.
- `architecture/api_contract.yaml`: Thiết kế API theo chuẩn OpenAPI.
- `vercel_review/`: API và giao diện phục vụ kiểm tra dữ liệu.
- `webgis/`: Giao diện trực quan hóa kết quả nghiên cứu năm 2025.

Phiên bản WebGIS hiện tại sử dụng dữ liệu đã được xử lý và đóng gói sẵn. Website có thể hoạt động độc lập mà không cần kết nối trực tiếp đến Google Earth Engine hoặc cơ sở dữ liệu PostgreSQL.

## 11. Kiểm thử

```powershell
python scripts\verify_public_snapshot.py

python -m compileall -q src scripts tools tests vercel_review interactive_review

node --check webgis\app.js

python -m pytest -q -p no:cacheprovider tests\test_full_city_schema_registry.py tests\test_forecast_hotspot.py tests\test_task_manifest.py tests\test_atomic_parquet_recovery.py
```

Một số bài kiểm thử tích hợp yêu cầu dữ liệu và môi trường nghiên cứu gốc nên không thể thực hiện đầy đủ chỉ với mã nguồn công khai trên GitHub.

Xem thêm tại [TESTING.md](docs/TESTING.md).

## 12. Hạn chế và hướng phát triển

UrbanCool AI hiện vẫn đang trong quá trình nghiên cứu và hoàn thiện. Một số hạn chế của đề tài bao gồm:

- Dữ liệu ảnh vệ tinh chịu ảnh hưởng của mây và điều kiện quan sát, dẫn đến sự khác biệt về mức độ đầy đủ của dữ liệu giữa các tháng.
- Kết quả điểm nóng năm 2025 chưa đủ cơ sở để đại diện cho đặc điểm nhiệt độ trong dài hạn.
- Dữ liệu Dynamic World thể hiện xác suất các lớp phủ bề mặt, không phải diện tích sử dụng đất được đo đạc trực tiếp.
- Model A cần được kiểm định thêm trước khi sử dụng trong thực tế.
- Model B cần hoàn thiện dữ liệu đầu vào và quy trình kiểm định theo thời gian.
- Phạm vi nghiên cứu không thay thế cho dữ liệu ranh giới hành chính chính thức.

Trong các giai đoạn tiếp theo, nhóm định hướng hoàn thiện bộ dữ liệu lịch sử 2022–2024, mở rộng phân tích điểm nóng theo nhiều năm, tiếp tục thực nghiệm các mô hình và nâng cao khả năng khai thác dữ liệu trên WebGIS.

**Lưu ý:** Nhiệt độ được phân tích trong đề tài là nhiệt độ bề mặt đất (LST), không phải nhiệt độ không khí. Kết quả nghiên cứu không được sử dụng trực tiếp để đánh giá mức độ phơi nhiễm nhiệt, tác động sức khỏe hoặc kết luận về quan hệ nhân quả.

## 13. Nguồn tham khảo và điều kiện sử dụng dữ liệu

Đề tài sử dụng dữ liệu từ Landsat/USGS, Google Dynamic World, Copernicus ERA5-Land, WorldPop, OpenStreetMap, OCHA/HDX và geoBoundaries.

Thông tin về nguồn dữ liệu, attribution và điều kiện sử dụng được tổng hợp tại:

- [NOTICE.md](NOTICE.md)
- [DATA_SOURCES_AND_LICENSES.md](docs/DATA_SOURCES_AND_LICENSES.md)

Việc công khai mã nguồn của dự án không làm thay đổi các điều kiện sử dụng và phân phối của từng nguồn dữ liệu.

---

**UrbanCool AI | HUIT Data Science Challenge 2026**
