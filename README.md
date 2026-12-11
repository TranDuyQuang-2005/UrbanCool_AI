# UrbanCool AI

**Ứng dụng học máy và dữ liệu vệ tinh trong phân tích và dự báo điểm nóng nhiệt đô thị tại Thành phố Hồ Chí Minh**

Đề tài nghiên cứu tham gia **HUIT Data Science Challenge 2026**.

[Trải nghiệm WebGIS trực tuyến](https://urbancool-ai-five.vercel.app/) · [Hồ sơ nghiên cứu](docs/research_report/00_README.md) · [Hướng dẫn tái lập](docs/REPRODUCIBILITY.md)

## 1. Giới thiệu

UrbanCool AI kết hợp dữ liệu viễn thám, dữ liệu môi trường, phân tích không gian và học máy để nghiên cứu nhiệt độ bề mặt đất (Land Surface Temperature – LST), nhận diện các khu vực thường xuyên xuất hiện điểm nóng và đánh giá khả năng ước lượng, dự báo nhiệt độ tại TP.HCM.

Thông qua ứng dụng WebGIS tương tác, hệ thống hỗ trợ người nghiên cứu và người làm công tác quy hoạch khám phá bản đồ nhiệt, theo dõi biến động nhiệt độ và xác định các khu vực cần ưu tiên khảo sát.

> **Trạng thái:** Đã hoàn thành sản phẩm quan sát và nhận diện điểm nóng tương đối năm 2025. Bộ dữ liệu tham chiếu lịch sử 2022–2024 đang được hoàn thiện. Các kết quả học máy hiện thuộc phạm vi thực nghiệm, chưa phải mô hình dự báo vận hành.

## 2. Mục tiêu và phạm vi nghiên cứu

- Xây dựng bộ dữ liệu không gian – thời gian từ nhiều nguồn vệ tinh và dữ liệu môi trường.
- Phân tích sự phân bố và biến động nhiệt độ bề mặt theo thời gian.
- Phát hiện điểm nóng tương đối và đánh giá mức độ lặp lại của hiện tượng điểm nóng.
- Nghiên cứu khả năng ước lượng nhiệt độ cùng kỳ (Model A) và dự báo nhiệt độ tháng tiếp theo (Model B).
- Phát triển WebGIS phục vụ trực quan hóa, phân tích khu vực và lựa chọn vị trí ưu tiên khảo sát.

| Thành phần | Phạm vi |
| --- | --- |
| Không gian | TP.HCM sau sáp nhập, theo hình học nghiên cứu của dự án |
| Thời gian mục tiêu | 01/2022 – 12/2025 |
| Đơn vị phân tích | 27.962 ô lưới, kích thước danh nghĩa 500 m × 500 m |
| Hệ tọa độ lưới | EPSG:32648 |
| Khóa dữ liệu | `cell_id`, `year`, `month` |
| Biến mục tiêu | Nhiệt độ bề mặt đất theo tháng (°C) |
| Sản phẩm công bố | WebGIS quan sát năm 2025 |

Ranh giới phục vụ mục đích nghiên cứu, không được xem là ranh giới địa chính chính thức đã được cơ quan có thẩm quyền xác nhận.

## 3. Nguồn dữ liệu

| Nguồn | Vai trò |
| --- | --- |
| Landsat 8/9 Collection 2 Level-2 | Nhiệt độ bề mặt, phản xạ phổ và chất lượng quan sát |
| Dynamic World V1 | Xác suất các lớp phủ/sử dụng đất |
| ERA5-Land / ERA5 | Đặc trưng khí tượng theo thời gian |
| WorldPop | Đặc trưng dân số theo không gian |
| Copernicus DEM | Cao độ và độ dốc địa hình |
| OpenStreetMap | Đặc trưng mạng lưới đường |
| OCHA COD-AB Việt Nam | Ranh giới nghiên cứu của WebGIS công bố |

Không mặc định mọi đặc trưng đều có độ phủ đầy đủ hoặc sẵn có tại thời điểm phát hành dự báo. Chi tiết asset ID, nguồn tải và điều kiện phân phối xem tại [DATA_SOURCES_AND_LICENSES.md](docs/DATA_SOURCES_AND_LICENSES.md) và [NOTICE.md](NOTICE.md).

## 4. Phương pháp và quy trình nghiên cứu

```mermaid
flowchart TD
    A[Viễn thám và dữ liệu môi trường] --> B[Thu thập và chuẩn hóa dữ liệu]
    B --> C[Kiểm định chất lượng và quản lý dữ liệu thiếu]
    C --> D[Bộ dữ liệu ô lưới theo tháng]
    D --> E[Phân tích nhiệt độ quan sát]
    E --> F[Nhận diện điểm nóng tương đối]
    D --> G[Model A: Ước lượng cùng kỳ]
    D --> H[Model B: Dự báo tháng tiếp theo]
    G --> I[Kiểm định mô hình]
    H --> I
    F --> J[WebGIS và ưu tiên khảo sát]
    I -. Chỉ tích hợp kết quả đạt điều kiện .-> J
```

### 4.1. Xử lý và kiểm định dữ liệu

Nhiệt độ bề mặt Landsat được chuyển đổi từ giá trị số của băng `ST_B10`:

```text
LST (°C) = ST_B10 × 0.00341802 + 149.0 − 273.15
```

Quy tắc `qa_5` sử dụng các cờ chất lượng pixel, bão hòa bức xạ và độ bất định nhiệt độ không vượt quá 5 K. Dữ liệu sau lọc được tổng hợp theo thời gian ở cấp pixel và tính trung bình có trọng số diện tích quan sát hợp lệ trong ô lưới. Giá trị thiếu được giữ ở dạng `null`, không thay bằng 0 hoặc tự động nội suy.

### 4.2. Nhận diện điểm nóng

Điểm nóng tương đối theo tháng thuộc nhóm 10% ô có nhiệt độ bề mặt cao nhất trong tập ô có quan sát hợp lệ của tháng (giữ các trường hợp đồng hạng tại ngưỡng).

Để đánh giá điểm nóng thường xuyên năm 2025, mỗi ô cần có ít nhất 8 tháng đủ điều kiện, gồm tối thiểu 2 tháng mùa khô và 2 tháng mùa mưa. Ô đạt tiêu chí điểm nóng trong ít nhất 50% số tháng đủ điều kiện được xếp vào nhóm điểm nóng thường xuyên. Ô thiếu bằng chứng được phân loại riêng.

### 4.3. Học máy

| Bài toán | Đầu vào → Đầu ra | Trạng thái |
| --- | --- | --- |
| Model A – Ước lượng cùng kỳ | Đặc trưng môi trường cùng tháng → LST tháng đó | Đã thực nghiệm; chưa vận hành |
| Model B – Dự báo tháng tiếp theo | Thông tin sẵn có đến cuối tháng t → LST tháng t+1 | Chưa kiểm định dự báo đầy đủ |

Thực nghiệm sử dụng phân chia theo thời gian, kiểm soát rò rỉ dữ liệu và đối chứng với mô hình cơ sở. Model B yêu cầu bằng chứng về thời điểm đặc trưng thực sự sẵn có; không được sử dụng thông tin chỉ xuất hiện sau thời điểm dự báo.

Xem [phương pháp chi tiết](docs/research_report/04_RESEARCH_METHODOLOGY.md).

## 5. Kết quả nghiên cứu

### 5.1. Quy mô và chất lượng dữ liệu

| Chỉ tiêu | Kết quả |
| --- | ---: |
| Ô lưới nghiên cứu | 27.962 |
| Khóa ô-tháng trong master lịch sử 2022–2025 | 1.342.176 |
| Số trường của master lịch sử | 109 |
| Khóa ô-tháng trong bộ quan sát 2025 | 335.544 |
| Quan sát LST 2025 đạt quy tắc `qa_5` | 221.829 |
| Ô-tháng 2025 thiếu quan sát hợp lệ | 113.715 |
| Độ phủ quan sát năm 2025 | **66,11%** |

Master lịch sử đã được kiểm tra cấu trúc và khóa dữ liệu, nhưng không đồng nhất với bộ tham chiếu quan sát 48 tháng đang được tái thu thập và kiểm định. Hoàn thành các khóa dữ liệu không đồng nghĩa với có quan sát hợp lệ ở mọi vị trí.

### 5.2. Điểm nóng thường xuyên năm 2025

| Phân loại | Số ô |
| --- | ---: |
| Điểm nóng thường xuyên | **1.138** |
| Đủ dữ liệu nhưng không đạt tiêu chí điểm nóng thường xuyên | 15.998 |
| Chưa đủ dữ liệu đánh giá | 10.826 |
| **Tổng cộng** | **27.962** |

Trong 17.136 ô đủ điều kiện đánh giá, 1.138 ô đáp ứng tiêu chí điểm nóng thường xuyên. Phân loại này chỉ sử dụng LST quan sát, không sử dụng dự đoán để lấp dữ liệu thiếu.

![Minh chứng độ hỗ trợ quan sát năm 2025](docs/research_report/figures/annual_2025_hotspot_support.png)

*Hình: Phân tích độ hỗ trợ quan sát của kết quả điểm nóng năm 2025.*

### 5.3. Kết quả học máy

| Thực nghiệm | Kết quả | Phạm vi diễn giải |
| --- | --- | --- |
| Model A – Ridge/A_EXTENDED | MAE 4,514 °C; RMSE 6,714 °C; R² 0,062 | 11.308 mẫu kiểm tra lịch sử 2025; chưa đủ điều kiện vận hành |
| Model A – Tái dựng có điều kiện (A4) | MAE 1,612 °C; RMSE 2,322 °C | 15.082/39.044 mẫu che giấu được chấp nhận dự đoán (38,63%); không phải đánh giá trên các giá trị thực sự bị thiếu |
| Model B – Pilot 5 km | MAE 1,598 °C | 47 cặp tháng kiểm tra sơ bộ; chưa đại diện dự báo liên tục |
| Model B – Full-city | Chưa công bố kết quả dự báo | Thiếu bằng chứng thời điểm sẵn có của đặc trưng theo hợp đồng strict-as-of |

Các thực nghiệm sử dụng thiết kế và tập đánh giá khác nhau, không dùng để so sánh trực tiếp như thể được đo trên cùng tập kiểm tra. Chưa khẳng định ưu thế mô hình hoặc khả năng tổng quát hóa khi chưa có đối chứng phù hợp.

**Minh chứng:** [Chất lượng dữ liệu](docs/research_report/05_DATA_QUALITY_RESULTS.md) · [Điểm nóng](docs/research_report/06_HOTSPOT_RESULTS.md) · [Model A](docs/research_report/07_MODEL_A_RESULTS.md) · [Model B](docs/research_report/08_MODEL_B_RESULTS.md) · [Nguồn bằng chứng](docs/research_report/CLAIM_EVIDENCE.csv).

## 6. Sản phẩm WebGIS

**Truy cập trực tuyến:** <https://urbancool-ai-five.vercel.app/>

Phiên bản công bố sử dụng dữ liệu quan sát năm 2025 và hỗ trợ sáu nhóm chức năng:

- **Tổng quan:** phạm vi nghiên cứu và kết quả chính.
- **Bản đồ nhiệt:** chuyển tháng, chuyển lớp dữ liệu, phóng to/thu nhỏ và chọn ô lưới trực tiếp.
- **Phân tích khu vực:** nhiệt độ, lịch sử 12 tháng, trạng thái điểm nóng và mức độ đầy đủ của quan sát.
- **Ưu tiên khảo sát:** lọc các khu vực thường xuyên xuất hiện điểm nóng theo tiêu chí có bằng chứng.
- **Ước lượng và dự báo:** trình bày kết quả và giới hạn thực nghiệm; không phát hành dự báo giả.
- **Dữ liệu và phương pháp:** giải thích nguồn dữ liệu, quy trình phân tích và ý nghĩa kết quả.

WebGIS được xây dựng bằng HTML, CSS và JavaScript, hoạt động dưới dạng website tĩnh và có thể mở ngoại tuyến. Bản công bố không yêu cầu backend, cơ sở dữ liệu hay tài khoản Earth Engine. Xem [hướng dẫn WebGIS](webgis/README.md).

## 7. Công nghệ và cấu trúc mã nguồn

| Nhóm | Công nghệ / thành phần |
| --- | --- |
| Thu thập dữ liệu | Google Earth Engine, Earth Engine Python API |
| Xử lý dữ liệu | Python, NumPy, pandas, GeoPandas, PyArrow |
| Học máy | scikit-learn, XGBoost, LightGBM, CatBoost và các mô hình đối chứng |
| Trực quan hóa | HTML, CSS, JavaScript, Matplotlib |
| Thiết kế hệ thống dữ liệu | Đề xuất schema PostgreSQL/PostGIS và hợp đồng API |
| Kiểm thử và vận hành | pytest, PowerShell, checkpoint, watchdog và supervisor |
| Công bố sản phẩm | GitHub và Vercel |

```text
UrbanCool_AI/
├── earth_engine/       # Workflow Google Earth Engine
├── src/                # Xử lý dữ liệu, đặc trưng, mô hình, kiểm định
├── scripts/            # Pipeline, thực nghiệm và vận hành
├── configs/            # Cấu hình, schema và hợp đồng dữ liệu
├── architecture/       # Đề xuất cơ sở dữ liệu và API
├── data/               # Manifest và mẫu schema tổng hợp
├── results/            # Manifest kết quả dự báo đã chọn
├── docs/               # Tài liệu và minh chứng khoa học
├── tests/              # Kiểm thử khoa học và kỹ thuật
├── interactive_review/ # Công cụ hỗ trợ rà soát dữ liệu
├── vercel_review/      # Mã nguồn hệ thống rà soát riêng
├── webgis/             # WebGIS Annual 2025 và dữ liệu hiển thị
├── pyproject.toml      # Môi trường và dependencies
├── requirements.txt
└── SUBMISSION_MANIFEST.json
```

## 8. Cài đặt và tái lập

### 8.1. Trải nghiệm WebGIS cục bộ

```powershell
git clone https://github.com/TranDuyQuang-2005/UrbanCool_AI.git
cd UrbanCool_AI
Start-Process .\webgis\index.html
```

Có thể mở trực tiếp `webgis/index.html` trong trình duyệt hiện đại. Nếu muốn sử dụng HTTP cục bộ (cần Python):

```powershell
python -m http.server 8000 --directory webgis
```

Truy cập <http://localhost:8000/>. Không cần tải lại ảnh vệ tinh.

### 8.2. Kiểm tra bản mã nguồn công bố

Trên một bản clone sạch, kiểm tra manifest trước khi tạo môi trường ảo hoặc sinh cache trong repository:

```powershell
python -B scripts/verify_public_snapshot.py
```

### 8.3. Thiết lập môi trường nghiên cứu

Ví dụ trên Windows với Python 3.12. Môi trường ảo đặt bên ngoài repository để không làm thay đổi phạm vi kiểm tra snapshot:

```powershell
py -3.12 -m venv ..\.venv-urbancool
..\.venv-urbancool\Scripts\Activate.ps1
python -m pip install -e ".[dev,earth-engine,geo,modeling]"
```

Kiểm tra tập smoke test không cần dữ liệu nội bộ:

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_full_city_schema_registry.py tests/test_forecast_hotspot.py tests/test_task_manifest.py tests/test_atomic_parquet_recovery.py
```

Kiểm tra JavaScript nếu đã cài Node.js:

```powershell
node --check webgis/app.js
```

Một số integration test cần dữ liệu pilot, private review hoặc artifact runtime không thuộc phạm vi công bố. Vì vậy không mặc định toàn bộ test suite có thể chạy trên bản clone công khai. Xem [TESTING.md](docs/TESTING.md).

### 8.4. Tái lập pipeline khoa học

Người tái lập cần dữ liệu hợp lệ và tài khoản Earth Engine được cấp quyền của mình:

```powershell
earthengine authenticate
python scripts/check_earth_engine.py --project YOUR_EE_PROJECT
```

Trình tự nghiên cứu: kiểm tra nguồn và ranh giới → xây dựng lưới → chạy canary → thu thập và kiểm định dữ liệu → xây dựng tập thực nghiệm → đánh giá mô hình → đối chiếu bằng chứng và manifest.

Không tự động chạy các batch diện rộng từ bản clone công khai. Cần quota, authorization, manifest và checkpoint mới tương ứng với môi trường người chạy. Xem [hướng dẫn tái lập đầy đủ](docs/REPRODUCIBILITY.md).

<details>
<summary><strong>Thông tin kỹ thuật vận hành Historical Full (dành cho người phát triển)</strong></summary>

Pipeline thu thập lịch sử sử dụng một task logic cho một export vật lý, giới hạn đồng thời theo authorization, kiểm định kết quả tải về, checkpoint nguyên tử và accounting EECU. Các thao tác đọc có bounded retry; không tự động submit lại export khi trạng thái gửi task chưa xác định.

Supervisor chỉ phục hồi lỗi tạm thời đã được phân loại hoặc bằng chứng quota hết hạn sau khi reconciliation và preflight đạt yêu cầu. Cơ chế backoff 60/120/300 giây, tối đa ba lần phục hồi liên tiếp và proactive quota refresh giúp hạn chế gián đoạn. Lỗi chưa xác định, lỗi tài nguyên, vi phạm authorization hoặc deadline phải dừng an toàn.

Cấu hình Windows canonical ưu tiên ổ E: cho các đường dẫn lưu trữ có thể kiểm soát. Storage gate yêu cầu ổ E: còn ít nhất 20 GiB; dự báo suy giảm ổ C: chỉ cảnh báo khi còn từ 15 GiB trở lên. Các ngưỡng cảnh báo/dừng an toàn/khẩn cấp của ổ C: là 10/5/3 GiB. Các gate bổ sung về heartbeat, bộ nhớ và tính toàn vẹn vẫn áp dụng.

Các thành phần chính: [Runner](scripts/run_phase18_historical_full.py) · [Launcher](scripts/start_phase18_historical_full_runner.ps1) · [Supervisor](scripts/supervise_phase18_historical_full.ps1) · [Monitor](scripts/monitor_phase18_historical_full.ps1) · [Storage policy](configs/phase18_historical_storage_policy.json) · [Quota refresh](scripts/refresh_phase18_stage3_noncommercial_quota.py).

Bản snapshot công khai không chứa trạng thái runtime riêng. Không dùng bản clone này để resume một run đang thực thi. Các cơ chế vận hành là đóng góp kỹ thuật, không phải bằng chứng về độ chính xác mô hình.

</details>

## 9. Tiến độ và giới hạn nghiên cứu

| Hạng mục | Trạng thái |
| --- | --- |
| Thiết kế lưới và hợp đồng dữ liệu | Đã thực hiện |
| Quan sát LST năm 2025 | Hoàn tất bộ tham chiếu, có dữ liệu thiếu và giới hạn QA |
| Điểm nóng tương đối năm 2025 | Đã thực hiện |
| WebGIS Annual 2025 | Đã công bố trực tuyến |
| Tái thu thập và kiểm định lịch sử 2022–2024 | Chưa có kết quả tổng hợp cuối cùng trong phạm vi công bố này |
| Điểm nóng đa năm | Chưa hoàn tất |
| Model A | Nghiên cứu, chưa vận hành |
| Model B | Chưa kiểm định dự báo full-city đủ điều kiện |

**Giới hạn khoa học:**

- LST là nhiệt độ bề mặt đất, không phải nhiệt độ không khí hoặc chỉ số nguy cơ sức khỏe.
- Mây và chất lượng quan sát làm độ phủ thay đổi theo tháng; điểm nóng được xác định có điều kiện trên tập ô có quan sát hợp lệ.
- Bộ quan sát 2025 còn năm giá trị cực trị nghi ngờ bất thường nguồn và các ô có độ hỗ trợ diện tích thấp; các nghiên cứu độ nhạy QA chưa thay thế quy tắc quan sát đang công bố.
- Một số đặc trưng môi trường có độ phủ hoặc bằng chứng thời điểm sẵn có chưa đầy đủ. Không diễn giải tương quan hoặc độ quan trọng đặc trưng thành quan hệ nhân quả.
- `data/sample_cell_month.csv` là dữ liệu tổng hợp phục vụ kiểm tra schema, không phải dữ liệu quan sát để công bố kết quả.
- Dữ liệu thô, master đầy đủ, trạng thái runtime và tập kiểm tra được bảo vệ không thuộc phạm vi repository công khai. Tái lập toàn bộ cần dữ liệu được cấp quyền và các điều kiện trong hướng dẫn tái lập.

Ưu tiên tiếp theo là hoàn thành bộ tham chiếu 48 tháng, kiểm định chất lượng dữ liệu, đánh giá điểm nóng đa năm và thực nghiệm mô hình trên các tập dữ liệu đủ điều kiện. Chỉ tích hợp kết quả dự báo vào WebGIS sau khi vượt qua kiểm định tương ứng.

## 10. Tài liệu và minh chứng

| Nội dung | Tài liệu |
| --- | --- |
| Tổng quan nghiên cứu | [Hồ sơ nghiên cứu](docs/research_report/00_README.md) |
| Đối chiếu nguồn bằng chứng | [Claim evidence](docs/research_report/CLAIM_EVIDENCE.csv) |
| Bảng số liệu | [Research tables](docs/research_report/tables/) |
| Hình minh chứng | [Research figures](docs/research_report/figures/) |
| Từ điển dữ liệu | [Data dictionary](docs/research_report/DATA_DICTIONARY.csv) |
| Tài liệu tham khảo | [References](docs/research_report/REFERENCES.md) |
| Giới hạn | [Research limitations](docs/research_report/14_RESEARCH_LIMITATIONS.md) |
| Kiểm thử | [Testing](docs/TESTING.md) |
| Tái lập | [Reproducibility](docs/REPRODUCIBILITY.md) |
| Bảo mật và công bố | [SECURITY](SECURITY.md), [NOTICE](NOTICE.md), [Submission scope](docs/SUBMISSION_SCOPE.md) |

## 11. Trích dẫn và sử dụng

Khi tham khảo mã nguồn hoặc kết quả của dự án, vui lòng ghi rõ tên đề tài, nhóm nghiên cứu, phiên bản commit được sử dụng và nguồn dữ liệu liên quan. Điều kiện ghi nguồn và phân phối của các nhà cung cấp được trình bày tại [NOTICE.md](NOTICE.md). Việc công khai repository không thay thế điều kiện sử dụng của từng nguồn dữ liệu.

- **Mã nguồn:** <https://github.com/TranDuyQuang-2005/UrbanCool_AI>
- **WebGIS:** <https://urbancool-ai-five.vercel.app/>

---

*UrbanCool AI – HUIT Data Science Challenge 2026. Sản phẩm phục vụ nghiên cứu và hỗ trợ khảo sát môi trường đô thị.*
