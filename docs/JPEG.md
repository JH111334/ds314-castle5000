# Dựng lại trên Modal

[Biên nhận tổng hợp](../evaluation/results/jpeg.json) · [Kiểm tra chỉ mục](../notebooks/05_jpeg_ui.ipynb) · [Mở ứng dụng](UI.md)

Quy trình này chạy lại các mô hình thị giác và sinh mô tả mới. Ba lô JPEG là đầu vào hình ảnh. Dữ liệu kèm theo gồm từ điển bếp, bảng màu, metadata gốc, nhãn đã duyệt và tọa độ cũ để chuyển nhãn sang hộp mới. Bản thi cung cấp mốc đánh giá. Không thể khôi phục nhãn duyệt tay từ điểm ảnh.

## Chuẩn bị

Dùng [Python 3.12](RUN.md#cài-đặt), ba lô JPEG và [ba ZIP được cấp quyền](FROM_IMAGES.md#đầu-vào). Chạy ở thư mục gốc với dữ liệu trong `data/`. Ba lệnh cuối tạo danh mục, kiểm ảnh và kiểm chỉ mục tham chiếu. Nhánh mới ghi riêng trong `data/jpeg_run/`.

```bash
python -m pip install -r requirements-text.txt "modal==1.6.3"
python scripts/data.py unpack castle5000_assets.zip
python scripts/from_images.py --archive ds314_rebuild_inputs.zip --bands ds314_people_bands.zip
```

Bước chuẩn bị dùng tệp đã lưu để kiểm tra nguồn. Lệnh `bands` bên dưới mã hóa lại ảnh cắt. Bước chuyển nhãn đọc tọa độ cũ từ `people_manifest_used.csv`, không lấy vector cũ để huấn luyện.

## Chạy suy luận

Các lệnh Modal phát sinh chi phí. Dùng tài khoản có quyền xử lý ảnh lớp. Khi chưa đăng nhập chạy `modal setup`. Dùng một Volume riêng, giữ nguyên tên trong tất cả terminal. Trên PowerShell đặt `$env:DS314_HOI_SG_VOLUME = "ds314-jpeg-full-v1"`. Trên Linux dùng `export DS314_HOI_SG_VOLUME=ds314-jpeg-full-v1`. Không trỏ tới Volume của dự án khác.

```bash
python offline/interactions/modal_build_hoi_sg.py --mode stage-images
python offline/metadata/modal_jpeg.py --backend both --pilot
python offline/metadata/modal_jpeg.py --backend both
python scripts/jpeg_pipeline.py scene crops bands
```

Nếu đã tải `images.zip` lên gốc Volume, có thể thay bước stage-images bằng [giải nén và kiểm SHA-256](../offline/interactions/stage_archive.py) với `python offline/interactions/stage_archive.py`. ZIP phải chứa đúng 5.000 tệp `images/BatchN/hh_frame.jpg`, không kèm mục thư mục. Dừng nếu thiếu ảnh hoặc sai mã băm.

Chạy OWLv2 trong terminal mới **không đặt** `DS314_HOI_SG_VOLUME` để truyền JPEG theo nhóm như lần đo. Hai mô hình dùng từ vựng và ngưỡng từ notebook trong [offline/struct](../offline/struct).

```bash
python offline/struct/modal_objects.py --mode pilot
python offline/struct/modal_objects.py --mode full
```

Quay lại terminal có Volume, chạy theo thứ tự sau.

```bash
python scripts/jpeg_pipeline.py structure people
python offline/interactions/modal_build_hoi_sg.py --mode pose --out-dir data/jpeg_run/hoi
python scripts/jpeg_pipeline.py hoi packets
python offline/captions/modal_caption.py --mode check
python offline/captions/modal_caption.py --mode pilot
python scripts/jpeg_pipeline.py caption
python scripts/jpeg_pipeline.py index
python evaluation/verify_jpeg.py
python scripts/ui.py jpeg
```

[Trình điều phối](../scripts/jpeg_pipeline.py) cho phép chạy từng bước. Khi mất kết nối, chạy lại lệnh đã dừng trong cùng thư mục với cùng phiên bản mã. Giữ các nhóm đã hoàn tất trong `metadata/parts`, `objects/parts`, `emb/parts`, `caption/full` và checkpoint HOI trên Volume. Nếu thay mô hình, prompt hoặc bộ ảnh, dùng thư mục dữ liệu mới để tránh trộn các lần chạy.

## Kiểm tra từng bước

| Thành phần | Tệp trong `data/jpeg_run/` | Điều kiện đối chiếu |
|---|---|---|
| [Florence và Qwen 4B](../offline/metadata/modal_jpeg.py) | `metadata/*_receipt.json`, ba cặp BBOX và CSV | Cùng 5.000 mã và SHA-256 ảnh |
| [OWLv2 và SigLIP2](../offline/struct/modal_objects.py) | `objects/receipt.json`, `verified.jsonl` | 50 nhóm, 125.860 hộp ứng viên được phân loại |
| [Nhận dạng người](../offline/people/train_roster.py) | `matches.json`, `trained/training.json` | Ghép hai chiều trong cùng ảnh, IoU ≥ 0,8, hơn ứng viên thứ hai ít nhất 0,05 |
| [HOI](../offline/interactions/modal_build_hoi_sg.py) | `hoi/pose.json`, `hoi/hoi_sg_full_receipt.json` | 5.000 ảnh qua pose, 4.950 đồ thị hợp lệ, 50 bảng màu |
| [Qwen 30B](../offline/captions/modal_caption.py) | `caption/full/summary.json`, `captions_qwen30b.csv` | 4.950 mô tả 40–75 từ và 50 dòng đánh dấu bảng màu |
| [Chỉ mục](../offline/people/assemble_runtime.py) | `runtime/index_assets/` | 5.000 mã, BM25 trên 4.950 khung hoạt động |

Lệnh `caption` chuyển sang `--mode repair` nếu đã có bản tổng hợp báo mô tả lỗi. Có thể chạy riêng `python offline/captions/modal_caption.py --mode repair` để xử lý tiếp từ lượt sinh đầu. Qwen 30B nhận JPEG, vị trí, danh sách người, sự kiện và quan hệ. Phần mô tả cũ trong CSV không được đưa vào prompt. Đồ thị sau cùng được lọc bằng mô tả mới.

[Kiểm tra đầu ra](../evaluation/verify_jpeg.py) đối chiếu số ảnh, nhận dạng người, mô tả và chỉ mục với kết quả lưu trong repo.
