# UrbanCool AI — kiểm chứng lớp phủ bề mặt

Source đang được triển khai thủ công vào Vercel project
`tran-duy-quang/urbancool-landcover-review`. Frontend là HTML/CSS/JavaScript;
backend là FastAPI Python Function; dữ liệu chính nằm trong PostgreSQL.

## Quy trình đơn giản

1. Cả nhóm dùng một tài khoản đăng nhập chung.
2. Chọn trạng thái hoặc tìm theo Sample ID.
3. Xem ảnh Sentinel-2, metadata, nhãn và ghi chú tham khảo.
4. Tự chọn nhãn kiểm chứng, độ tin cậy, trạng thái hỗn hợp hoặc chưa xác định.
5. Nhập ghi chú rồi chọn **Lưu** hoặc **Lưu và tiếp theo**.

Không có Reviewer ID trên phiếu, tài khoản thành viên, phân công, gửi duyệt,
phê duyệt hoặc trả lại mẫu. Thông tin tham khảo luôn tách khỏi review và không tự
động điền nhãn chính thức.

## Bảo vệ dữ liệu

- Giữ nguyên 400 Sample ID, 397 nhãn tham khảo và 3 mẫu thiếu ảnh.
- `ai_drafts` và `ai_draft_history` tiếp tục lưu dữ liệu tham khảo cùng provenance.
- `reviews` và `review_history` tiếp tục lưu review chính thức và lịch sử.
- Các bảng workflow cũ không bị xóa, nhưng không còn được UI/API sử dụng.
- Ảnh và manifest nằm ngoài `public/`, chỉ được đọc qua API có session.
- Mật khẩu dùng scrypt; session dùng token băm, cookie HttpOnly/SameSite và CSRF.
- `expected_updated_at` cùng row lock ngăn hai trình duyệt ghi đè cùng review.
  Khi xung đột, API trả 409 và UI yêu cầu tải lại dữ liệu.

Tài khoản chung hiện tại được lưu tại
`vercel_review/.admin-bootstrap.local`, là file local đã được Git ignore.

## Kiểm thử

```powershell
python -m pytest -q
node --check vercel_review/public/app.js
python vercel_review/scripts/audit_database.py
```

Test web bao phủ tài khoản chung duy nhất, 400/397/3 asset, hiển thị dữ liệu tham
khảo, lưu trực tiếp, không sao chép nhãn tham khảo, giữ nguyên sáu review cũ,
append-only history, xung đột hai trình duyệt và lưu đồng thời hai mẫu khác nhau.

## Preview deployment

```powershell
npx.cmd --yes vercel@latest deploy --cwd vercel_review
```

Không dùng `--prod` trước khi chủ dự án kiểm tra và chấp thuận Preview.
