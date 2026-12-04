# UrbanCool AI — Báo cáo Stage 06 (thực nghiệm trên dữ liệu thật)

## Phạm vi và chất lượng dữ liệu
- Dữ liệu: 4,928 hàng; 308 ô lưới; tháng 1–4 của các năm 2022–2025, khu vực thử nghiệm bán kính 5 km.
- LST có giá trị: 4,597; thiếu LST: 331; thiếu xác suất Dynamic World: 721.
- QC LST đạt: 2,977; đồng thời QC LST + DW đạt: 2,688.
- Không điền giả cho LST; bản ghi không đạt QC vẫn được lưu ở bảng quan sát đầy đủ.
- QC thử nghiệm (không phải chuẩn khoa học): >=80% diện tích ô có >=3 quan sát nhiệt và >=80% diện tích ô có quan sát Dynamic World.

## Nhãn hồi cứu, không phải thông tin dự báo sẵn có
- Nhãn *relative_hotspot* = LST từ phân vị 75% trở lên trong **cùng tháng/năm**, dựa trên các ô đạt QC LST.
- Chỉ xác định nhãn ở những tháng/năm có ít nhất 100 ô đạt QC LST; tháng còn lại để trống, không ép bằng 0.
- Số kỳ có thể tạo nhãn: 12/16; số bản ghi có nhãn: 2,890.
- Điểm nóng kéo dài chỉ là **danh sách ứng viên quan sát**, không khẳng định nơi cần trồng cây hoặc nhân quả do cây xanh.
- Ứng viên quan sát: >= 4 kỳ đủ dữ liệu, >= 2 năm và >= 50% số kỳ là điểm nóng.
- Số ô đủ dữ liệu xem xét tính lặp lại: 308; số ứng viên: 72.

## Hồi quy ước lượng LST (°C)
- Đầu vào: month, tree_prob, built_prob, log_population. Không dùng LST, quan sát LST, trạng thái QC hoặc nhãn điểm nóng làm đặc trưng dự đoán.
- Train: 2022–2023; validation: 2024; giữ nguyên 2025 để kiểm thử sau lựa chọn.
- Mô hình học máy được chọn theo MAE trên validation: **HistGradientBoosting**.
- Số bản ghi train/validation/test: 1333/917/438.
- Test 2025: MAE = **1.933°C**, RMSE = **2.301°C**, R² = **0.525**.
- Khoảng tin cậy bootstrap theo ô lưới (mô tả sai số, không thay thế nhiều vùng nghiên cứu): [1.811, 2.047]°C.
- Tháng 04/2025 có MAE cao, cần phân tích sai lệch theo tháng và bất định trước khi ứng dụng.
- Có so sánh các đường cơ sở GlobalMedian, MonthMedian và CellMonthClimatology. Xem `tables/regression_metrics.csv`.
- So với CellMonthClimatology, lợi thế MAE = **0.040°C**, khoảng bootstrap theo ô [-0.066, 0.134]. Bao gồm 0: chưa đủ chứng cứ khẳng định ML vượt baseline.

## Phân loại điểm nóng tương đối theo tháng
- Đầu ra nhị phân: trên/dưới phân vị 75% của những ô QC đủ trong tháng/năm tương ứng.
- Tránh dùng các tháng có quá ít ô QC làm chuẩn ngưỡng; năm 2025 chỉ đánh giá các tháng [2, 4].
- Chọn mô hình theo Macro-F1 của validation: **RandomForest**.
- Train/validation/test: 1329/917/403.
- Test 2025: Macro-F1 **0.582**; F1 điểm nóng **0.367**; balanced accuracy **0.583**; ROC-AUC **0.702**.
- Nhãn ở tháng test được tính hồi cứu từ phân bố LST của kỳ đó; không sử dụng để huấn luyện, nhưng việc biết ngưỡng đòi hỏi có quan sát tại các ô khác.

## Kiểm tra bổ sung tránh lạc quan do trùng địa điểm
- Không gian: tách nguyên các block 2 km, loại cả ô huấn luyện nằm sát block kiểm thử trong phạm vi một ô 500 m.
- Thời gian: chỉ dùng 2022–2024 (ô huấn luyện) để mô hình hóa, đánh giá trên 2025 tại các ô chưa từng thấy.
- Số ô huấn luyện/giữ lại/loại do sát biên: 145/90/73.
- MAE spatial-temporal test: 2.0349331678892337°C. Đây mới là kiểm tra 1 lần tách không gian, chưa đủ khẳng định khả năng chuyển vùng rộng.

## Giới hạn khoa học
1. Tất cả kết quả nằm trong 5 km thí điểm; chưa thể ngoại suy toàn Thành phố Hồ Chí Minh.
2. LST là nhiệt độ **bề mặt**, không phải nhiệt độ không khí hoặc chỉ số phơi nhiễm con người.
3. Dữ liệu tháng 1/2023 không có LST đạt QC; các tháng có ít ô QC được bỏ khỏi việc tạo nhãn.
4. `tree_prob`/`built_prob` là xác suất Dynamic World, không phải trực tiếp phần trăm diện tích cây xanh.
5. Các đặc trưng lớp phủ cùng tháng biến đây thành bài toán **ước lượng**, không phải dự báo trước trong tương lai.
6. Chưa sử dụng địa giới TP.HCM chính thức, ảnh thermal gốc có độ phân giải thông tin độc lập thô hơn 30 m, và chưa kiểm tra tính chính xác lớp phủ so với dữ liệu mặt đất.
7. Số lượng ô QC ở các tháng không giống nhau; độ nóng tương đối cần được đọc cùng cờ chất lượng và độ nhạy ngưỡng.
8. Kết quả học máy phải so với baseline; không thể kết luận AI ưu việt nếu baseline tốt hơn.
9. Không khẳng định tác động nhân quả từ cây xanh hoặc giảm nhiệt độ cụ thể do trồng cây.

## Tệp kết quả
- `tables/stage06_observation_records.csv`: đầy đủ dữ liệu, QC và nhãn đã xác định/để thiếu đúng chỗ.
- `tables/monthly_qc.csv`, `tables/hotspot_monthly_reference_thresholds.csv`.
- `tables/observed_hotspot_persistence_by_cell.csv`: chỉ là ứng viên quan sát để khảo sát thêm.
- `tables/regression_metrics.csv`, `tables/classification_metrics.csv`, `tables/classification_test_report.csv`, `tables/classification_test_by_month.csv`, `tables/spatial_temporal_metrics.csv`.
- `figures/`: các biểu đồ QC, nhiệt, bản đồ ô lưới, metric, tầm quan trọng, confusion matrix.
- `models/`: model cuối sau huấn luyện lại với train+validation.
- `experiment_manifest.json`: cấu hình, phiên bản và số liệu tái lập.
