# Cài đặt và chạy CASTLE5000

[Trang chính](../README.md) · [Số liệu](../evaluation/results/README.md) · [Notebook](../notebooks/README.md) · [Dữ liệu](../data/README.md)

Dùng Python 3.12 64 bit. Chạy lệnh từ thư mục chứa `README.md` và `requirements.txt`. Bản ZIP mã nguồn và gói dữ liệu là hai tệp riêng. Trên Windows nên giải nén mã nguồn vào đường dẫn ngắn để tránh giới hạn chiều dài tên tệp.

| Mục tiêu | Đầu vào | Tài nguyên |
|---|---|---|
| Tính điểm và MRR từ CSV, đối chiếu T4 | Repo | Thư viện chuẩn |
| Thử giao diện và BM25 | Repo và bảy ảnh đi kèm | CPU, `requirements-text.txt` |
| Dựng lại chỉ mục chữ, lọc HOI-SG, tra cứu 5.000 ảnh | Thêm `castle5000_assets.zip` | CPU |
| Chạy bảy notebook, vẽ biểu đồ, kiểm thử | Cùng gói ZIP | CPU, `requirements.txt` |
| Tìm kiếm bằng cả hình và chữ với truy vấn mới | Ảnh gốc, dữ liệu và vector C-RADIO | GPU NVIDIA, tải trọng số lần đầu |

[Giao diện khi thi](UI.md) · [Chạy lại các mô hình từ JPEG](JPEG.md) · [Đối chiếu hai chỉ mục](../notebooks/05_jpeg_ui.ipynb)

## Cài đặt

Nếu chưa có mã nguồn, tải ZIP từ GitHub rồi giải nén, hoặc chạy các lệnh sau bằng tài khoản được cấp quyền.

```bash
git clone https://github.com/JH111334/ds314-castle5000.git
cd ds314-castle5000
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONUTF8 = "1"
```

**Linux và macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Dùng cùng cửa sổ terminal cho các bước sau. Khi mở cửa sổ mới, kích hoạt lại môi trường. Kiểm tra Python và cài bộ thư viện cho tìm kiếm chữ.

```bash
python -c "import sys; print(sys.executable, sys.version)"
python -m pip install -r requirements-text.txt
python -m pip check
python scripts/reproduce.py
```

Lệnh cuối tính lại điểm và năm chênh lệch MRR từ CSV, đọc hai biên nhận T4 và dựng BM25 cho bảy ảnh minh họa. Kết quả mong đợi gồm 14/16 KIS, 6/6 QA, 784,36 điểm và `khung_09_770.jpg` đứng đầu với “thớt đỏ”. Để kiểm tra riêng số liệu trước khi cài thư viện, chạy `python evaluation/summary.py` và `python evaluation/verify_t4.py`.

## Chạy demo trực tiếp

```bash
python scripts/demo.py --serve
```

Mở [127.0.0.1:8000](http://127.0.0.1:8000). Nhập **thớt đỏ** vào ô đầu và bấm **Tìm kiếm**. Thử tiếp “áo màu kem” và “khay trong suốt”. Giao diện dùng máy chủ của ứng dụng, bộ BM25 và bảy ảnh từ `report/hinh` với mô tả viết riêng cho minh họa. Các kết quả demo không được dùng để chấm 5.000 ảnh. Dừng bằng Ctrl+C trước khi mở máy chủ khác. Có thể thêm `--port 8010` nếu cổng 8000 đang được dùng.

## Tải dữ liệu

[Dựng lại từ JPEG](FROM_IMAGES.md) cần thêm gói đầu vào và vector người. Các bước bên dưới dùng kết quả đã lưu.

[Tải castle5000_assets.zip](https://drive.google.com/file/d/1FSB7JHtGNI3jun5xt7j2SAnb8YyMQPWb/view) vào thư mục gốc. Mã SHA-256 của gói là `ee23c73105455f16e6168c62297b909e85a3738c3c481d96dac798dd129970b5`.

```bash
python scripts/reproduce.py --archive castle5000_assets.zip --stress
```

Chương trình kiểm tra 35 tệp, dựng lại BM25, đối chiếu ba lô tương tác và chạy 135 lượt tìm nội bộ. Sau khi bật rồi tắt xếp hạng lại, danh sách phải trở về thứ tự ban đầu.

### 1. Dựng chỉ mục

Để chạy từng bước, có thể giải nén riêng rồi dùng các lệnh sau. Các lệnh từng bước dưới đây giả định dữ liệu ở `data/`.

```bash
python scripts/data.py unpack castle5000_assets.zip
python app/src/build_5000_indexes.py --pure-visual-captions --refined-captions data/index_assets/captions_all_batches_ban_moi.csv --out-dir data/derived/index
python app/src/build_5000_indexes.py --verify
python offline/interactions/filter_by_caption.py data/hoi_sg_raw data/index_assets/struct_v2 data/index_assets/captions_all_batches_ban_moi.csv data/derived/hoi_sg
python offline/people/rebuild_roster_v2.py
python offline/people/repair_hoi_and_struct_from_roster_v2.py
```

Bước dựng lại dùng mô tả đã lưu. Chương trình tổng hợp kiểm tra BM25 và ba tệp HOI-SG mới với bản dùng khi thi. BGE-M3 và SPLADE được nạp từ chỉ mục đã phát hành. Để dựng lại CSV, STRUCT, K18 và ứng dụng từ JPEG, xem [quy trình từ ảnh gốc](FROM_IMAGES.md).

### 2. Truy vấn

```bash
python app/src/text_app.py "Một người mở tủ lạnh" "Cửa tủ lạnh dán giấy" --top 3
python app/src/text_app.py --serve
```

### 3. Đánh giá

```bash
python evaluation/summary.py
python evaluation/verify_t4.py
python evaluation/check_text_replay.py
```

Hai lệnh đầu dùng các bảng trong repo. Lệnh cuối dùng chỉ mục chữ 5.000 ảnh.

## Notebook và kiểm thử

Cài bổ sung bộ thư viện CPU. Trên Windows và Linux, cài PyTorch CPU trước để tránh tải các thư viện CUDA. Trên macOS bỏ qua dòng đầu.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python notebooks/run.py
```

Các notebook chạy trong kernel riêng. Kết quả nằm trong `data/derived/notebooks/`.

## Truy vấn mới trên GPU

[Kiểm tra giao diện trên 5.000 ảnh](UI.md#kiểm-tra-toàn-bộ-kho-ảnh) dùng hai ZIP C-RADIO cho `contest` và thêm hai ZIP SigLIP2 cho `dual`. Các lệnh `--ui` không cần vector truy vấn đối chứng. Lưu các ZIP ngoài Git.

Lệnh cài PyTorch bên dưới dùng CUDA 12.8 trên Linux. Bỏ qua lệnh này nếu môi trường đã có cặp PyTorch và torchvision tương thích với GPU.

Để chạy GPU, tạo môi trường riêng với PyTorch hỗ trợ CUDA rồi cài các thư viện sau. Phần này dùng bộ ảnh thật. Nếu thiếu ảnh, dùng giao diện chữ ở mục 2.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python scripts/prepare_vectors.py DS314_DATA --ui contest
python scripts/ui.py contest
```

Mở http://127.0.0.1:8000 khi máy chủ báo sẵn sàng. Lần đầu chương trình tải mô hình từ Hugging Face. Bản chạy trên Kaggle cần bật GPU và Internet khi tải trọng số lần đầu.

[Tải các gói vector](https://drive.google.com/drive/folders/1QglAIvzDK_qL0kTJgrf9C7RiDCJaGLrD) vào `DS314_DATA/` trước khi chạy `prepare_vectors.py`. Mã băm nằm trong [chương trình kiểm tra](../scripts/prepare_vectors.py).

| Gói cần dùng | Thành phần |
|---|---|
| [`castle5000_cradiov4h_siglip2g.zip`](https://drive.google.com/file/d/1GG6F14j-xWT1zdMBhn7ubOVMeAtcYN5v/view) | C-RADIO toàn ảnh, vùng cắt và Spatial B3a |
| [`castle5000_person_crops_cradiov4h_1536.zip`](https://drive.google.com/file/d/1cYO15aboDU-u1F4X-o0dx7Glob0Zpf2H/view) | Nhánh người cho C-RADIO |
| [`castle5000_person_crops_siglip2_1152.zip`](https://drive.google.com/file/d/1dTQQBMk4fy2kuhvoWebZC0Opz2WfC_cy/view) | Nhánh người cho SigLIP2 |
| [`castle5000_siglip2_naflex_cc24074.zip`](https://drive.google.com/file/d/1cHhUIv3WAaoUmfpdjRtixWRkzbpY6ovX/view) | SigLIP2 NaFlex |

[Notebook Kaggle T4](../app/notebooks/kaggle_host_finalizing_fe_t4.ipynb) dùng ảnh, chỉ mục và hai gói C-RADIO đã giải nén. Sáu lượt tìm trên máy chủ nội bộ kiểm tra từng kênh, Sum, Geo và thứ tự tắt–bật–tắt xếp hạng lại. Notebook ghi `t4_search.json` và không nộp bài lên DRES. Kết quả thi dùng phiên bản trước. Hai lượt chạy trên [Kaggle](../evaluation/results/kaggle_t4.json) và [Modal](../evaluation/results/modal_t4.json) dùng cùng phiên bản mã nguồn. Chạy `python evaluation/verify_t4.py` để đối chiếu thứ tự 120 ảnh của từng cấu hình từ hai biên nhận. Điểm thi được đối chiếu riêng từ DRES.

## Kiểm thử

```bash
python -m pytest -q
```

## Khóa truy cập

Mã nguồn không chứa khóa. Khi biến môi trường `GOOGLE_TRANSLATE_API_KEY` có giá trị, hệ thống dịch gợi ý sang tiếng Anh cho kênh hình. Khi thiếu, kênh hình dùng câu tiếng Việt và hệ thống dùng thuật ngữ trong từ điển bếp. Mật khẩu DRES chỉ nằm trong bộ nhớ của máy chủ.

Các script Modal nhận khóa Hugging Face qua biến môi trường `HF_TOKEN` hoặc `HUGGINGFACE_HUB_TOKEN`. Không ghi khóa vào notebook hay tệp cấu hình trong kho mã.
