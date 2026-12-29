# Danh sách người K18

Bản thi dùng 18 lớp ngoại hình cho 12 người. [Quy trình từ JPEG](../../docs/FROM_IMAGES.md) cắt người, mã hóa ba vùng và chạy [huấn luyện](train_roster.py). [Bước ghép](assemble_runtime.py) đưa kết quả vào STRUCT, HOI-SG, dòng thời gian và chỉ mục riêng. Hai lệnh dưới đây dùng để kiểm tra bản đã lưu khi không cần huấn luyện.

## Khôi phục và đối chiếu

Giải nén dữ liệu môn học theo [hướng dẫn dữ liệu](../../data/README.md). Chạy từ thư mục gốc.

~~~bash
python offline/people/rebuild_roster_v2.py
python offline/people/repair_hoi_and_struct_from_roster_v2.py
python offline/people/test_roster_v2.py -v
~~~

Script đầu kiểm tra SHA-256 của danh sách người, hồ sơ và nhãn duyệt theo [manifest](../../scripts/data_manifest.json). Mã người được tính lại từ lớp trang phục của từng hộp và hồ sơ. Hộp chưa rõ danh tính giữ nguyên trạng thái. Kết quả phải trùng từng byte với danh sách 5.000 khung đã lưu.

Đầu ra nằm trong `data/derived/roster_v2/`.

- `roster.jsonl` giữ nguyên tọa độ, nguồn gán và xác suất đã hiệu chỉnh.
- `duyet_lai_2811_k18_map.json` chứa ánh xạ lớp sang người và kết quả đối chiếu 219 ảnh cắt với lớp trong bản thi. Đây là bảng đối chiếu sau huấn luyện. Dùng nó để chấm lại mô hình sẽ làm rò rỉ kết quả.

Có 200 nhãn trùng lớp, 7 nhãn trùng mã người nhưng khác lớp, 5 ảnh cắt vắng trong danh sách, 5 ảnh chưa rõ danh tính và 2 nhãn mâu thuẫn. Phép đối chiếu giữ riêng nhãn duyệt và lớp quan sát được.

## Đồng bộ STRUCT và HOI

Script thứ hai ghép theo mã ảnh rồi tìm hộp có IoU từ 0.90. Hộp phải khớp duy nhất theo cả hai chiều. Script bỏ qua hộp trùng, thiếu tọa độ, người chưa xác định và người suy luận gián tiếp. Mã người, lớp ngoại hình và thuộc tính được cập nhật theo hồ sơ. Số đếm, hành động, quan hệ và mô tả được giữ nguyên.

Mặc định script thống kê trên ba phần của mỗi nguồn, không ghi tệp. Với bản thi, 11.974 hộp STRUCT và 9.208 nút HOI đủ điều kiện và đã khớp. Các phần tử còn lại không được xác minh bằng phép ghép này.

~~~bash
python offline/people/repair_hoi_and_struct_from_roster_v2.py --source data/index_assets --write
~~~

Thư mục nguồn cần hai thư mục con `struct_v2/` và `hoi_sg/` với đủ 5.000 mã ở mỗi nguồn. Tùy chọn `--write` ghi bản đồng bộ vào thư mục đầu ra riêng. Nếu đã có kết quả khác, script dừng để tránh ghi đè.
