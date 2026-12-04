# Kiểm thử trong public snapshot

Public snapshot giữ toàn bộ test source để ban giám khảo xem hợp đồng khoa học và kỹ thuật. Một phần test canonical cần pilot CSV, private review manifest/images, `reports/phase18_parallel_development` hoặc runtime evidence đã bị loại theo security/publication policy; vì vậy `pytest -q` trên clone công khai không được xem là smoke test mặc định.

## Smoke test không cần dữ liệu riêng

```powershell
python scripts\verify_public_snapshot.py
python -m compileall -q src scripts tools tests vercel_review interactive_review
node --check webgis\app.js
python -m pytest -q -p no:cacheprovider `
  tests\test_full_city_schema_registry.py `
  tests\test_forecast_hotspot.py `
  tests\test_task_manifest.py `
  tests\test_atomic_parquet_recovery.py
```

## Full integration test

Sau khi khôi phục đúng các artifact được cấp quyền vào path canonical, có thể chạy:

```powershell
python -m pytest -q -p no:cacheprovider
```

Không tạo file giả mang tên dataset/private manifest chỉ để ép integration test PASS. Test thiếu fixture phải được báo cáo là `not runnable from public snapshot`.

## Kết quả đóng gói

- Compile source: PASS.
- JavaScript syntax của `webgis/app.js`: PASS.
- Lượt test hỗn hợp đầu tiên xác nhận 20 test PASS và 22 test phụ thuộc artifact bị loại FAIL; nguyên nhân là missing canonical pilot/review/evidence paths, không phải secret hoặc lỗi import khi dùng đúng `.venv`.
- Smoke subset cuối cùng và public-snapshot verifier được ghi trong báo cáo phát hành GitHub.

