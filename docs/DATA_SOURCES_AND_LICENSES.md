# Nguồn dữ liệu, tải lại và giấy phép

| Nguồn | Asset/địa chỉ canonical | Vai trò | Điều kiện công bố |
|---|---|---|---|
| Landsat 8/9 C2 L2 | `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2` | LST, reflectance, QA | USGS public domain; ghi nguồn |
| Dynamic World V1 | `GOOGLE/DYNAMICWORLD/V1` | Xác suất lớp sử dụng đất cùng kỳ | CC BY 4.0; attribution bắt buộc |
| ERA5-Land | `ECMWF/ERA5_LAND/MONTHLY_AGGR` | Nhiệt độ không khí/mưa theo tháng | Copernicus licence; attribution và disclaimer |
| WorldPop | `WorldPop/GP/100m/R2025A/v1/pop` | Dân số theo năm | CC BY 4.0; ghi WorldPop/University of Southampton |
| Copernicus DEM | `COPERNICUS/DEM/GLO30_2024_1` | Cao độ, slope, height error | Kiểm tra Terms of Use tại catalog khi tải |
| OpenStreetMap | Geofabrik Vietnam snapshot | Khoảng cách/mật độ đường | ODbL 1.0; attribution/share-alike khi áp dụng |
| OCHA COD-AB Việt Nam | https://data.humdata.org/dataset/cod-ab-vnm | Ranh giới nghiên cứu của WebGIS | CC BY-IGO 3.0; không xem là địa chính chính thức |

## Quy trình lấy lại

1. Đăng ký Earth Engine và đặt project bằng `URBANCOOL_EE_PROJECT` trong `.env` cục bộ.
2. Chạy `python scripts/check_earth_engine.py --project YOUR_EE_PROJECT`.
3. Đối chiếu asset ID trong `configs/phase13_source_registry.json` với catalog hiện hành.
4. Chạy source probe/canary trước khi tạo batch lớn; lưu acquisition/ingestion timestamps và checksum.
5. Với OSM, pin snapshot date; không tự động thay bằng latest nếu cần tái lập.
6. Với boundary, tải từ nguồn chính thức, lưu license/metadata và chạy audit geometry/CRS.

Repository không mirror file nguồn. Mọi người tái lập phải tự chấp nhận/tuân thủ terms hiện hành của nhà cung cấp.

