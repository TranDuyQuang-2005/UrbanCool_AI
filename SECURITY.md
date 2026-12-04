# Security policy

Không gửi credential, API key, Earth Engine OAuth material, database URL hoặc access token qua issue, commit hay pull request.

Thiết lập cục bộ bằng `.env` được tạo từ `.env.example`. `.env`, `.vercel/`, private review data, runtime state và model/data artifacts dung lượng lớn đã bị ignore. Nếu phát hiện secret trong lịch sử, hãy thu hồi secret trước, sau đó thông báo riêng cho chủ repository; không đăng giá trị secret trong issue công khai.

Mã nguồn có thể chứa tên biến môi trường, marker test và guard cho protected holdout. Chúng không phải credential. Dữ liệu blind 2026 không thuộc repository này.

