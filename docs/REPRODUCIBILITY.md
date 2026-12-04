# Hướng dẫn tái lập

## Ba mức tái lập

### 1. Kiểm tra source và artifact công bố

Không cần Earth Engine:

```powershell
python -m compileall -q src scripts tools tests
python verify_stage06.py
node --check webgis\app.js
python -m http.server 8000 --directory webgis
```

So sánh số liệu với `docs/research_report/CLAIM_EVIDENCE.csv`, bảng trong `docs/research_report/tables/` và bundle WebGIS. Mẫu `data/sample_cell_month.csv` chỉ kiểm tra schema.

### 2. Tái tạo pilot/model cục bộ

Cần dataset pilot hợp lệ do người chạy tự thu thập hoặc được cấp quyền:

```powershell
python run_stage06.py --input PATH_TO_AUTHORIZED_PILOT.csv --out results/generated/stage06
python scripts\train_forecasting.py --help
python scripts\evaluate_forecast_hotspots.py --help
```

Không so sánh model theo metric trên các tập có coverage khác nhau. Missing target không được thay bằng 0.

### 3. Tái tạo full pipeline

Cần:

- Google Earth Engine project và OAuth cục bộ;
- quota phù hợp;
- nguồn/rành giới theo license;
- dung lượng E: và storage policy nếu chạy Windows theo cấu hình canonical;
- manifest bất biến, checksum và authorization tương ứng.

Trình tự khái quát:

1. Kiểm tra `configs/phase13_source_registry.json`, schema và availability contracts.
2. Tạo/audit boundary và fixed-origin 500 m grid.
3. Probe source, tạo task manifest và chạy canary nhỏ.
4. Thu thập Landsat/Dynamic World/ERA5/WorldPop và static features.
5. QC từng task, reconcile remote state, assemble dataset bằng atomic writes.
6. Chạy Annual 2025 audit/hotspot; chỉ chạy historical/model sau khi gate tương ứng PASS.
7. Chạy validation độc lập và so sánh manifest/checksum.

Không dùng repository này để resume một run đang hoạt động: runtime state thật đã được loại trừ có chủ đích. Tạo run mới trong workspace riêng và không giả lập checkpoint.

## Determinism và provenance

- Primary key: `(cell_id, year, month)`.
- Grid CRS: EPSG:32648, nominal 500 m.
- Missing measurement giữ `null` và có cờ/mã lý do.
- Split, seeds, feature whitelist, availability và model status nằm trong `configs/` và manifest.
- Task identity, attempt, checksum, QC và EECU được ghi bởi runner khi chạy thật.
- Catalog upstream có thể thay đổi; cần lưu asset ID, acquisition date, ingestion/publication evidence và checksum mới.

## Những gì không thể tái lập chỉ từ GitHub

- Raw imagery và Earth Engine server-side assets.
- Full master/Historical Full dataset.
- Blind 2026 và protected final test.
- Credential, quota/billing state và private review imagery.

Đây là giới hạn có chủ đích về bảo mật, dung lượng và quyền phân phối, không phải yêu cầu người dùng thay missing bằng dữ liệu giả.

