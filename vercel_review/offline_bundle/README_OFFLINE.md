# UrbanCool AI — bộ phân tích offline

Bundle chứa đúng 400 mẫu, 777 cảnh tham chiếu và 1.554 PNG context/crop. Ba mẫu không có cảnh giữ `PENDING_REFERENCE`; không tạo nháp cho các mẫu này.

## Nội dung

- `manifest/offline_manifest.json`: sample ID, cell ID, polygon và metadata QA; đường dẫn ảnh là tương đối trong ZIP.
- `reference/`: ảnh context và crop nguyên gốc, giữ checksum trong manifest.
- `schema/ai_draft_offline.schema.json`: schema kết quả nháp.
- `examples/ai_draft_blank_template.json`: mẫu trống để sao chép và điền; bản này cố ý chưa hợp lệ để tránh import nhầm.
- `tools/import_ai_drafts.py`: validate và import qua API nháp AI.

Không có dự đoán Dynamic World, nhãn gold, secret, token, `.env` hay thông tin đăng nhập trong bundle.

## Quy tắc phân tích

1. Thực sự xem ảnh context/crop và mọi cảnh cần dùng.
2. Chỉ dùng chín mã lớp trong schema. Không suy ra từ Dynamic World.
3. Có thể để `proposed_primary_label` và `confidence` là `null` nếu ảnh không đủ rõ; khi đó đặt `needs_review: true`.
4. `scene_ids` phải liệt kê đúng các Scene ID đã xem của mẫu.
5. Không tạo phần tử draft cho mẫu `PENDING_REFERENCE`.
6. Kết quả chỉ là nháp AI, chưa được người dùng duyệt và không thuộc gold set.

## Validate và import

Import mặc định chỉ validate, không ghi:

```powershell
python tools/import_ai_drafts.py --input path\to\ai_results.json --config E:\path\to\local.env
```

File config local, nằm ngoài bundle, phải có `AI_DRAFT_ACCESS_KEY=...`. Có thể đặt biến môi trường cùng tên thay cho `--config`.

Chỉ sau khi đã kiểm tra báo cáo validate mới cho phép ghi:

```powershell
python tools/import_ai_drafts.py --input path\to\ai_results.json --config E:\path\to\local.env --commit
```

Mặc định nháp đã tồn tại sẽ bị bỏ qua. Chỉ cập nhật có optimistic locking khi thêm `--overwrite` cùng `--commit`. Script không gọi endpoint review chính thức.
