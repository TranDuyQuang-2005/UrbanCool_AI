# Thông báo nguồn dữ liệu và quyền sử dụng

Repository này công bố mã nguồn, cấu hình mẫu, kết quả tổng hợp và bundle WebGIS đã được duyệt. Nó không phân phối raw satellite imagery, full master dataset, Historical Full, blind 2026 hoặc credential.

## Landsat 8–9 Collection 2 Level-2

LST và surface-reflectance được dẫn xuất từ dữ liệu Landsat của U.S. Geological Survey. USGS xác nhận Landsat thuộc public domain, có thể sử dụng và phân phối lại; USGS đề nghị ghi nguồn.

- Nguồn: U.S. Geological Survey, Earth Resources Observation and Science Center.
- https://www.usgs.gov/faqs/are-there-any-restrictions-use-or-redistribution-landsat-data
- https://www.usgs.gov/centers/eros/data-citation

## Dynamic World V1

Dynamic World được cấp phép CC BY 4.0. Attribution được yêu cầu: “This dataset is produced for the Dynamic World Project by Google in partnership with National Geographic Society and the World Resources Institute.” Dataset chứa dữ liệu Copernicus Sentinel đã chỉnh sửa.

- https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1

## ERA5-Land / Copernicus Climate Change Service

Các đặc trưng khí hậu được tạo từ Copernicus Climate Change Service information. Copernicus Products được cấp phép miễn phí, toàn cầu, không độc quyền và cho phép tái sản xuất/phân phối/chỉnh sửa với attribution. European Commission và ECMWF không chịu trách nhiệm cho việc sử dụng sản phẩm dẫn xuất.

- “Contains modified Copernicus Climate Change Service information 2026.”
- https://cds.climate.copernicus.eu/licences/licence-to-use-copernicus-products

## WorldPop

WorldPop được công bố theo CC BY 4.0, cho phép sử dụng và phân phối lại với attribution rõ ràng.

- Nguồn: WorldPop, University of Southampton.
- https://www.worldpop.org/faq/

## OpenStreetMap

Đặc trưng khoảng cách đường được dẫn xuất từ OpenStreetMap/Geofabrik. Dữ liệu OpenStreetMap được cấp phép theo ODbL; attribution: © OpenStreetMap contributors, Geofabrik GmbH.

- https://www.openstreetmap.org/copyright
- https://download.geofabrik.de/asia/vietnam.html

## Ranh giới nghiên cứu WebGIS

Bundle WebGIS dùng ranh giới dẫn xuất từ *Viet Nam — Subnational Administrative Boundaries (COD-AB), version 02*, OCHA FISS / Humanitarian Data Exchange; upstream source được ghi là General Statistics Office of Vietnam. License: CC BY-IGO 3.0. Các thay đổi gồm chọn record VN79, validation, reprojection EPSG:32648 và giao với lưới 500 m.

- https://data.humdata.org/dataset/cod-ab-vnm
- https://creativecommons.org/licenses/by/3.0/igo/

`former_region` là lineage metadata từ geoBoundaries 2008 và không được dùng như bộ lọc địa chính đã xác minh.

## Mã nguồn và nội dung của dự án

Trừ khi có tệp giấy phép riêng, việc repository có thể đọc công khai không tự động cấp quyền tái phân phối mã nguồn, tên dự án hoặc nội dung của nhóm. Quyền của từng dataset upstream tiếp tục do giấy phép nguồn điều chỉnh. Repository được công bố để đánh giá bài dự thi, kiểm tra khoa học và tái lập theo các điều kiện nêu trên.

