# CASTLE5000 · Truy vấn sự kiện đa phương thức

**SangeRen · DS314 · Trường Đại học Công nghệ Thông tin, ĐHQG-HCM**

[Báo cáo PDF](report/main.pdf) · [Slide PDF](report/slides.pdf) · [Kết quả theo câu](evaluation/results/README.md) · [Notebook tổng hợp](notebooks/00_results.ipynb) · [Mã nguồn](app/src) · [Hướng dẫn chạy](docs/RUN.md)

## Mở giao diện nhóm

[Giao diện và cách dùng DRES](docs/UI.md) · [Dựng dữ liệu trên Modal](docs/JPEG.md) · [Notebook kiểm tra thứ hạng](notebooks/05_jpeg_ui.ipynb)

| Mục đích | Lệnh sau khi cài đặt | Dữ liệu |
|---|---|---|
| Thử nhanh | `python scripts/ui.py demo` | Bảy ảnh trong repo |
| Tìm trên CPU | `python scripts/ui.py text` | Gói dữ liệu bản thi |
| Tìm trên CPU với mô tả mới | `python scripts/ui.py jpeg` | Chỉ mục dựng lại từ JPEG |
| Chạy giao diện thi trên GPU | `python scripts/ui.py contest` | Ảnh, gói chỉ mục, C-RADIO và vector người 1.536 chiều |
| Chuyển giữa hai bộ mã hóa | `python scripts/ui.py dual` | Thêm SigLIP2 NaFlex và vector người 1.152 chiều |

Các chế độ dùng chung [giao diện web](app/web/index.html). Mở [máy chủ cục bộ](http://127.0.0.1:8000) sau khi khởi động. Để thử tìm kiếm, nhập **Một người mở tủ lạnh** và **Cửa tủ lạnh dán giấy** vào hai ô rồi nhấn Enter. Không cần đăng nhập DRES để tìm ảnh.

## Cài đặt từ ZIP hoặc GitHub

Giải nén ZIP vào đường dẫn ngắn. Mở terminal tại thư mục có `requirements-text.txt`. Dùng **Python 3.12 64 bit**. Xem [thành viên](#thành-viên) và [cài đặt trên Linux, macOS](docs/RUN.md#cài-đặt).

Trên Windows PowerShell, tạo môi trường và giữ nguyên cửa sổ cho các lệnh tiếp theo.

```powershell
py -3.12 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONUTF8 = "1"
```

Cài thư viện và kiểm tra điểm thi trước khi mở giao diện.

```bash
python -m pip install -r requirements-text.txt
python -m pip check
python scripts/reproduce.py
python scripts/ui.py demo
```

Mở [127.0.0.1:8000](http://127.0.0.1:8000), nhập **thớt đỏ**. Giao diện tìm trong bảy ảnh đi kèm. Ảnh `09_770` đứng đầu. Dùng Ctrl+C để dừng máy chủ.

### Chạy trên 5.000 ảnh

[Tải castle5000_assets.zip](https://drive.google.com/file/d/1FSB7JHtGNI3jun5xt7j2SAnb8YyMQPWb/view) và đặt `castle5000_assets.zip` cạnh README. Kênh chữ chạy trên CPU và hiển thị mô tả khi chưa có tệp ảnh.

```bash
python scripts/reproduce.py --archive castle5000_assets.zip
python app/src/text_app.py "Một người mở tủ lạnh" "Cửa tủ lạnh dán giấy" --top 3
python app/src/text_app.py --serve
```

Dừng máy chủ bằng Ctrl+C trước khi chạy các bước riêng.

```bash
python app/src/build_5000_indexes.py --pure-visual-captions --refined-captions data/index_assets/captions_all_batches_ban_moi.csv --out-dir data/derived/index
python evaluation/summary.py
python evaluation/verify_t4.py
python evaluation/check_text_replay.py
```

[Bốn gói vector GPU](docs/RUN.md#truy-vấn-mới-trên-gpu) · [Dựng từ ảnh gốc](docs/FROM_IMAGES.md) · [Suy luận trên Modal](docs/JPEG.md) · [Bảy notebook](notebooks/README.md)

Gói dữ liệu gồm 35 tệp. Chương trình đối chiếu SHA-256, dựng lại BM25 và lọc tương tác trên ba lô. Chế độ tìm bằng chữ dùng CPU. Để xem toàn bộ ảnh, đặt JPEG gốc trong `data/images/` theo [hướng dẫn](docs/UI.md).

## Bài toán

Một camera cố định ghi lại 5.000 khung hình trong cùng một căn bếp. Hai ảnh có thể cùng cho thấy một người đang nấu ăn nhưng khác nhau ở người đứng cạnh. Hệ thống dùng gợi ý tiếng Việt để tìm đúng thời điểm, kết hợp đặc trưng hình ảnh với mô tả, vị trí, trang phục và tương tác giữa người với vật.

## Kết quả thi

**Hạng 1/16 đội. Nhóm giải 20/22 câu, trong đó 16 câu đúng ngay lần nộp đầu tiên.**

| Nhiệm vụ | Giải đúng | Đúng lần đầu | Lượt nộp | Điểm trung bình / 1.000 |
|---|---:|---:|---:|---:|
| Tìm ảnh theo gợi ý (KIS) | 14/16 | 11 | 24 | 727,14 |
| Hỏi đáp (QA) | 6/6 | 5 | 7 | 936,94 |
| **Toàn bộ** | **20/22** | **16** | **31** | **784,36** |

Điểm trung bình tính trên cả 22 câu, gồm hai câu 0 điểm. DRES chuẩn hóa điểm từng nhiệm vụ theo đội dẫn đầu. Nhóm đạt 1.000 điểm KIS và 1.000 điểm QA theo thang này. [Bảng điểm từng câu](evaluation/results/official.csv) · [Thời điểm 31 lượt nộp](evaluation/results/figures/official.png) · [Cách tính điểm](report/main.pdf#page=12)

Hai đội khác giải được 21 câu, nhưng nhóm nhanh hơn và nộp sai ít hơn. Ở 11 câu khó, xếp theo thời gian của 15 đội còn lại, nhóm đạt 740,3 điểm và đội cao thứ hai đạt 579,7. Ở 11 câu dễ, nhóm đứng thứ 5. [Phân tích trong báo cáo](report/main.pdf#page=13)

## Hệ thống


```mermaid
flowchart LR
    I["5.000 ảnh"] --> V["Toàn ảnh, vùng, người"]
    I --> T["Mô tả và STRUCT"]
    I --> G["Tương tác và thời gian"]
    Q["Gợi ý tiếng Việt"] --> A["Tách điều kiện"]
    A --> S["Truy hồi theo từng gợi ý"]
    V --> S
    T --> S
    S --> F["Hợp nhất thứ hạng"]
    F --> R["Xếp lại 50 ảnh đầu"]
    G --> R
    R --> U["Người dùng chọn kết quả"]
    U --> D["DRES"]
```

| Bước | Quyết định kỹ thuật | Mã nguồn |
|---|---|---|
| Chuẩn bị dữ liệu | Tách 50 bảng màu. Dùng cùng mã ảnh để ghép mô tả, người và tương tác trên 4.950 khung hoạt động. | [Xử lý ngoại tuyến](offline/README.md) · [Cấu trúc dữ liệu](data/README.md) |
| Biểu diễn hình ảnh | Đối chiếu toàn ảnh, 9 vùng, 15 cửa sổ và từng người. C-RADIOv4-H dùng 1.536 chiều, SigLIP2 NaFlex dùng 1.152 chiều. | [Tìm kiếm hình](app/src/siglip_search.py) · [Vùng ảnh](app/src/regions.py) |
| Đọc gợi ý | Tách hành động, vật, số lượng và vị trí. Ánh xạ 18 lớp trang phục về 12 người. | [Tiếng Việt](app/src/vendor_hao/query_vi.py) · [Kênh người](app/src/person_channel.py) |
| Tìm ứng viên | BM25 đối chiếu từ, BGE-M3 đo tương đồng ngữ nghĩa, STRUCT kiểm tra thuộc tính. RRF có trọng số kết hợp thứ hạng các kênh. | [Chỉ mục](app/src/text_index.py) · [Hợp nhất](app/src/search_channels.py) |
| Xếp lại | Kiểm tra quan hệ người–vật và chuỗi sự kiện. Khi bật xếp lại, hệ thống giữ nguyên phần sau hạng 50. | [Đồ thị](app/src/hoi_graph.py) · [Xếp hạng](app/src/reranker.py) |
| Tra cứu và nộp | Người dùng xem kết quả, kiểm tra các khung lân cận và chọn kết quả. Nhật ký lưu lại truy vấn và thứ hạng. | [Máy chủ](app/src/search_server.py) · [Giao diện](app/web) · [DRES](app/src/dres_client.py) |

[Cấu hình](app/configs/finalizing_fe.json) đặt hằng số RRF bằng 60. Với hạng `r` và trọng số `w`, một kênh đóng góp `w / (60 + r)`. Trọng số mặc định của STRUCT, BGE-M3, BM25 và SPLADE lần lượt là 0,65, 0,50, 0,30 và 0,15. Khi thi trực tiếp, nhóm tắt SPLADE. Để tái lập cấu hình thi, kéo thanh SPLADE về mức thấp nhất. Ở bước kết hợp các gợi ý, Sum dùng tổng điểm, Geo dùng trung bình nhân.

Nút **Mặc định** khôi phục trọng số do máy chủ trả về tại `/api/health`. Khi thiếu mô hình SPLADE và có kênh chữ khác, máy chủ tự đặt trọng số SPLADE về 0 để tránh tính trùng tín hiệu từ vựng. Kiểm tra `splade_mode` và `defaults.text_channel_weights.splade` để phân biệt chế độ dự phòng này với thao tác tắt khi thi.

## Xếp lại có giúp tìm đúng ảnh?

**Hiệu quả phụ thuộc vào lượng thông tin trong truy vấn.** Trên 16 câu KIS, khi dùng Sum ở mốc nộp, MRR giảm từ 0,1461 xuống 0,1358. Khi có đủ sáu gợi ý, MRR tăng từ 0,4994 lên 0,5454. Cả hai khoảng tin cậy 95% đều chứa 0. Với Geo ở mốc nộp, MRR giảm 0,0544, khoảng tin cậy từ −0,1449 đến −0,0010.

![Chênh lệch MRR khi bật xếp lại trên 16 câu KIS, với khoảng tin cậy 95%](evaluation/results/figures/replay.png)

[80 cặp thứ hạng](evaluation/results/replay.csv) · [Năm cấu hình](evaluation/results/mrr.csv) · [Phân tích đối chứng](notebooks/03_ablation.ipynb)

### Giao diện trên Tesla T4

[Hướng dẫn chạy hai chế độ](docs/UI.md#kiểm-tra-toàn-bộ-kho-ảnh) · [Notebook kiểm tra](notebooks/06_gpu_ui.ipynb) · [Kết quả](evaluation/results/README.md#giao-diện-trên-modal-t4)

Trên Modal T4, cả hai chế độ trả đủ 5.000 mã ảnh qua mười nhóm ứng viên, tải được 5.000 JPEG và 5.000 ảnh thu nhỏ. Kênh C-RADIO giữ nguyên thứ tự 120 kết quả khi chuyển từ `contest` sang `dual` trong sáu phép thử. Chế độ `dual` cho phép chọn SigLIP2 NaFlex ngay trong giao diện. Đồ thị HOI và mô tả tinh chỉnh phủ 4.950 ảnh. Các số liệu này đo khả năng truy xuất, không thay thế điểm thi.

### Độ ổn định trên Tesla T4

**Kaggle và Modal trả cùng thứ tự 120 ảnh ở cả sáu lượt**. Trên cả hai máy chủ, xếp lại làm đổi 47 trong 50 vị trí đầu của Sum và giữ nguyên hạng 51–120. Tắt xếp lại khôi phục thứ tự ban đầu. Phép kiểm này đo tính ổn định khi đổi môi trường. [Cấu hình, thời gian và giới hạn](evaluation/results/README.md#đối-chiếu-tesla-t4)

## Đọc và kiểm tra kết quả

| Nội dung | Nguồn | Cách kiểm tra |
|---|---|---|
| Điểm và thời gian | [Bảng điểm](evaluation/results/official.csv) | [Notebook DRES](notebooks/04_dres.ipynb) |
| Thứ hạng | [80 cặp](evaluation/results/replay.csv) | [Xếp hạng lại](notebooks/03_ablation.ipynb) |
| Dữ liệu ảnh | [Thống kê JPEG](evaluation/results/jpeg.json) | [Chỉ mục](notebooks/05_jpeg_ui.ipynb) |
| Thứ tự trên T4 | [Kaggle](evaluation/results/kaggle_t4.json) · [Modal](evaluation/results/modal_t4.json) | [Mã đối chiếu](evaluation/verify_t4.py) |

## Nguồn dữ liệu và công cụ

Bộ CASTLE5000 gồm 5.000 ảnh bếp trích từ CASTLE 2024. Tệp ban đầu chứa mã ảnh, thời gian, nhãn đối tượng, số lượng và mô tả tiếng Anh. Nhóm giữ nguyên tệp này trong [gói đầu vào](docs/FROM_IMAGES.md) để [dựng lại ba CSV](offline/metadata/rebuild_csv.py) theo mã ảnh. Hộp phát hiện cung cấp nhãn và số lượng mới. Mỗi mô tả trong ba CSV ghép phần nhóm bổ sung với mô tả ban đầu.

Nhóm xây dựng từ điển bếp, STRUCT, [danh sách người](evaluation/results/rebuild_results.json), đồ thị tương tác, vector và chỉ mục. DRES ghi nhận kết quả thi.

Nhóm thử Qwen3-VL-4B để sinh mô tả và dùng Codex viết lại và sửa lỗi theo lô. Kết quả thi dùng bản tiếng Việt đã lưu. Dữ liệu hiện có chưa xác định được mô hình sinh từng dòng. Sau kỳ thi, nhóm chạy [Qwen3-VL-30B-A3B-Instruct](docs/JPEG.md) trên Modal H200. [Kết quả](evaluation/results/jpeg.json) gồm 4.950 mô tả hợp lệ sau khi sửa 31 trường hợp. Điểm thi được tính với chỉ mục dùng lúc thi. [Quy trình K18](offline/people/README.md) huấn luyện từ nhãn đã duyệt và vector của ba vùng ảnh cắt.

## Thành viên

| Thành viên | MSSV | Phần việc |
|---|---|---|
| Huỳnh Gia Hào | 24520457 | Từ điển bếp, STRUCT, đọc và dịch gợi ý, danh sách người, lọc đồ thị tương tác, phân tích dữ liệu |
| Đào Tuấn Khanh | 24520778 | Giao diện, vector vùng SigLIP2 NaFlex, kết nối DRES |
| Hoàng Nguyễn Minh Khang | 24520735 | Kiến trúc truy hồi, chỉ mục chữ, C-RADIOv4-H, xếp hạng lại, nhật ký và phát lại |
