# Giao diện truy vấn

Nhóm dùng [giao diện web](../app/web/index.html) và [máy chủ FastAPI](../app/src/search_server.py) để tìm ảnh, xem các khung cùng giờ và nộp câu trả lời. [Trình khởi chạy](../scripts/ui.py) chọn dữ liệu và bộ mã hóa. Chạy lệnh tại thư mục gốc trong [môi trường Python 3.12](RUN.md#cài-đặt).

## Thử trong vài phút

```bash
python -m pip install -r requirements-text.txt
python scripts/ui.py demo
```

Mở [giao diện](http://127.0.0.1:8000). Nhập **thớt đỏ** rồi nhấn Enter. Trong bảy ảnh minh họa, ảnh `day1_Kitchen_09_770` đứng đầu. Rê chuột vào ảnh, nhấn E rồi bấm mũi tên trái để xem khung trước. Dừng bằng Ctrl+C. Nếu cổng đang bận, thêm `--port 8010` và đổi cổng trong địa chỉ.

## Tìm trên bộ ảnh

Tải [gói chỉ mục](RUN.md#tải-dữ-liệu) về thư mục gốc. Đặt JPEG tại `data/images/Batch1`, `Batch2`, `Batch3` dưới cùng thư mục images. Khi thiếu ảnh, kênh chữ hiện mô tả. Lần chạy đầu có ảnh sẽ tạo ảnh thu nhỏ ở `app/cache/thumbs`.

```bash
python scripts/data.py unpack castle5000_assets.zip
python scripts/ui.py text
```

Thử trên kênh **Chữ**, chọn **Cộng**, bật xếp lại 50 ảnh với hệ số 0,35. Nhập “Một người mở tủ lạnh” ở ô 1 và “Cửa tủ lạnh dán giấy” ở ô 2. Trong lần kiểm tra trên cấu hình mặc định, ảnh đầu là `day1_Kitchen_09_985`. Đây là ví dụ vận hành, không phải kết quả duy nhất.

Để xem [phiên bản dựng lại](JPEG.md) cạnh bản thi, mở terminal thứ hai rồi chạy `python scripts/ui.py jpeg --port 8001`. Mở [cổng 8001](http://127.0.0.1:8001) và lặp lại cùng gợi ý. Hai máy chủ chữ dùng BM25, STRUCT và xếp lại theo bằng chứng. Các nút kênh hình bị vô hiệu hóa.

## Máy chủ khi thi

Dùng môi trường riêng có PyTorch CUDA, JPEG, gói chỉ mục và [các gói vector](RUN.md#truy-vấn-mới-trên-gpu). Giải nén sao cho `manifest.json` nằm ngay dưới thư mục bộ mã hóa, tránh lồng hai thư mục trùng tên.

```bash
python -m pip install -r requirements-gpu.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python scripts/ui.py contest --check
python scripts/ui.py contest
```

`contest` dùng C-RADIOv4-H với vector người 1.536 chiều, chỉ mục chữ, hồ sơ, STRUCT, đồ thị HOI và bộ xếp lại `fine_grained`. Tham số `--check` kiểm đường dẫn và in lệnh thực tế, chưa nạp trọng số. Lần đầu cần mạng để tải mô hình. [Cấu hình](../app/configs/finalizing_fe.json) cung cấp giá trị mặc định. Người tìm có thể đổi chúng trên giao diện.

| Dưới `data/vectors/` | Tệp cần thấy | Chế độ |
|---|---|---|
| `castle5000_cradiov4h_siglip2g` | `global/embeddings.npy`, `global/keyframe_map.csv`, `manifest.json` | contest, dual |
| `castle5000_person_crops_cradiov4h_1536` | `emb/img_full.npy` | contest, dual |
| `castle5000_siglip2_naflex_cc24074` | `global/embeddings.npy`, `manifest.json` | dual |
| `castle5000_person_crops_siglip2_1152` | `emb/img_full.npy` | dual |

Dùng `python scripts/ui.py dual` để yêu cầu cả hai bộ mã hóa. Trình khởi chạy tách hai chế độ ngay cả khi bốn thư mục vector nằm cùng cấp. Trong `dual`, chọn C-RADIOv4-H hoặc SigLIP2 cho từng lượt tìm. Hai bộ mã hóa không tự cộng điểm. Kiểm tra [trạng thái thực tế](http://127.0.0.1:8000/api/health) và danh sách kênh trên màn hình. Nếu máy chủ báo thiếu nhánh người, đối chiếu thư mục `emb` và số chiều trước khi đánh giá. Trên Kaggle, dùng [notebook T4](../app/notebooks/kaggle_host_finalizing_fe_t4.ipynb). Ô cuối đặt `START_SERVER = True` để giữ máy chủ trong phiên Kaggle. Cổng nội bộ của Kaggle không tự chuyển về máy cá nhân.

## Kiểm tra toàn bộ kho ảnh

Đặt các ZIP vector trong `DS314_DATA/`. Thư mục này có thể ở ngoài repo. [Hướng dẫn cài GPU](RUN.md#truy-vấn-mới-trên-gpu) liệt kê các liên kết tải. Gói dữ liệu được giải nén bằng `python scripts/data.py unpack castle5000_assets.zip`. Ảnh JPEG của môn học nằm trong ba thư mục `data/images/Batch1`, `Batch2`, `Batch3`. Không đổi tên tệp.

**Cửa sổ thứ nhất** chuẩn bị hai gói C-RADIO và chạy máy chủ.

```bash
python scripts/prepare_vectors.py DS314_DATA --ui contest
python scripts/ui.py contest --check
python scripts/ui.py contest
```

**Cửa sổ thứ hai** dùng cùng môi trường Python. Mở [giao diện](http://127.0.0.1:8000), chọn **Hình+Chữ**, nhập “Một người mở tủ lạnh” rồi tìm. Chạy lệnh dưới đây khi máy chủ đã sẵn sàng.

```bash
python -m pip install playwright
python -m playwright install chromium
python scripts/verify_gpu_ui.py contest --browser --output data/derived/contest.json
```

Dừng máy chủ bằng Ctrl+C trong cửa sổ thứ nhất. Đặt thêm hai ZIP SigLIP2 vào cùng thư mục rồi chạy

```bash
python scripts/prepare_vectors.py DS314_DATA --ui dual
python scripts/ui.py dual
```

Ở cửa sổ thứ hai, chạy `python scripts/verify_gpu_ui.py dual --browser --output data/derived/dual.json`. Trên Linux thiếu thư viện Chromium, dùng `python -m playwright install --with-deps chromium`. Bỏ `--browser` để kiểm API riêng. Hai lệnh kiểm tra không gửi kết quả DRES.

Mỗi lần kiểm yêu cầu đúng bộ mã hóa, CUDA, số chiều vector người, 5.000 ID theo giờ, 5.000 ảnh gốc và 5.000 ảnh thu nhỏ. API giới hạn 500 kết quả mỗi lượt. Mười nhóm ứng viên rời nhau kiểm tra khả năng truy xuất từng ID. Các lượt tìm tự do dùng toàn kho và lấy 120 kết quả. Phép kiểm xếp lại đối chiếu thứ tự trước, trong và sau khi bật xếp lại 50 ảnh đầu. Đây là kiểm tra chức năng. Đánh giá độ chính xác cần kết quả theo từng truy vấn.

Nếu báo sai bộ mã hóa, kiểm tra tiến trình đang giữ cổng 8000. Nếu dùng cổng khác, truyền cùng `--port` cho cả hai lệnh. Khi đổi bộ JPEG, dùng thư mục cache trống để tránh ảnh thu nhỏ từ lần chạy trước. Nếu thiếu trọng số, cho phép tải từ Hugging Face ở lần đầu. Xem `splade_mode` trong JSON để phân biệt mô hình SPLADE với từ vựng dự phòng.

**Mặc định** khôi phục trọng số chữ và hình từ máy chủ. SPLADE dùng 0,15 khi có mô hình. Nếu `splade_mode` là `offline_vocab_fallback` và có kênh chữ khác, máy chủ đặt trọng số về 0. Thao tác tắt SPLADE khi thi là lựa chọn riêng của nhóm. Trình duyệt lưu từng thanh đã chỉnh. Khi đổi phiên bản, hãy đặt lại các tùy chỉnh cũ nếu cần.

Trong chế độ Fusion, thanh trượt biểu thị tỉ lệ vùng ảnh. Mức 80% tương ứng 20% toàn ảnh (`lam = 0.2`). Trong chế độ Hybrid, ba trọng số người, vùng và toàn ảnh lần lượt là 1,2, 0,8 và 0,3.

## Quy trình tìm kiếm

1. Chọn **Hình**, **Chữ** hoặc **Hình+Chữ**. Dùng hình cho bố cục và trang phục. Dùng chữ cho hành động, vị trí và số người.
2. Tách tối đa năm ô. Đặt gợi ý chắc nhất ở trọng số cao hơn, từ 1 đến 1,5. Tắt ô chưa chắc để xem ảnh nào trở lại. Nếu có nhiều hơn năm gợi ý, gộp chi tiết cùng đối tượng vào một ô.
3. Chọn **Cộng** nếu một chi tiết nổi bật có thể bù cho ô yếu. Chọn **Nhân** nếu ảnh cần khớp đồng thời nhiều ô. Phím G đổi cách gộp, T đổi kênh khi có nhiều kênh.
4. Với hai sự kiện, dùng ô pha sau và bật liên kết thời gian bằng L. Mở ảnh, đối chiếu người và diễn biến ở các khung trước và sau. Khoảng cách thời gian giữa các khung không cố định.
5. Với câu đếm, mở ảnh lớn để kiểm tra mép ảnh, người bị che và hộp trùng. Tránh dùng số người trong mô tả làm kết quả ngay.

| Phím ngoài ô nhập | Chức năng |
|---|---|
| / | Trở về ô đầu |
| E khi trỏ vào ảnh | Xem lớn |
| X khi trỏ vào ảnh | Xem tối đa 15 khung lân cận |
| ← và → | Đổi khung trong cùng giờ |
| Q | Thêm hoặc bỏ ảnh khỏi hàng chờ |
| Esc | Đóng cửa sổ đang mở |
| + và - | Đổi kích thước thẻ |
| F và Backspace | Tìm trong kết quả và quay lại |

## Nộp qua DRES

Nút **DRES** mở bảng đăng nhập. Nhập tài khoản được cấp, dán liên kết Viewer nếu có nhiều buổi. Kiểm tra đúng buổi và tên câu đang hoạt động trước khi nộp. Máy chủ mặc định để người dùng nhập gợi ý thủ công.

- Với KIS, chọn đúng ảnh, nhấn nút gửi hoặc S, kiểm tra mã ảnh trong hộp thoại rồi chọn **Nộp ảnh này**.
- Với QA, chọn **QA · trả lời bằng chữ**, nhập kết quả ngắn đúng ngôn ngữ và đơn vị rồi chọn **Nộp câu trả lời**.
- Khi thử giao diện, đóng bằng Esc trước khi xác nhận. Nếu kết nối gián đoạn sau lúc gửi, kiểm tra lịch sử trên DRES trước khi thử lại. Đăng xuất khi kết thúc.

Máy chủ thi ghi nhật ký JSONL ở `app/logs/` khi chạy cục bộ. Đổi thư mục bằng `DS314_LOG_DIR`. Giữ nhật ký, tài khoản và dữ liệu lớp ngoài Git. [Quy trình đánh giá](../evaluation/README.md) dùng bản nhật ký đã khóa, không thay thế bằng log vừa tạo.

## Kiểm tra giao diện

Giữ máy chủ đang chạy, mở terminal thứ hai. Dùng Edge trên Windows hoặc cài Chromium bằng `python -m playwright install chromium` trên Linux. Với bản demo thêm `--demo`. Bản chữ cần có ảnh để kiểm tra trình xem.

```bash
python -m pip install playwright
python scripts/check_ui.py --port 8000
```

[Kiểm tra trình duyệt](../scripts/check_ui.py) tìm ảnh, kiểm tra mã, mở ảnh gốc, đổi khung, thêm và bỏ ảnh khỏi hàng chờ, mở rồi đóng bảng DRES. Chương trình chặn yêu cầu ngoài máy chủ cục bộ. Không đăng nhập hoặc nộp bài.
