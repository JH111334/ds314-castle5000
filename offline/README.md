# Dựng dữ liệu và chỉ mục

[Dựng từ ảnh gốc](../docs/FROM_IMAGES.md) hoặc dùng gói đã tính sẵn theo [hướng dẫn chạy](../docs/RUN.md). Các lệnh chạy từ thư mục gốc.

| Bước | Script | Chạy ở đâu | Đầu ra |
|---|---|---|---|
| 1. Hộp người, mô tả gốc | `metadata/castle5000_*.py` | Modal, GPU | CSV và hộp Florence-2 |
| 2. Vật, vị trí, tủ lạnh | `struct/kaggle_*.ipynb`, `struct/fridge_state.py`, `struct/build_struct.py`, `struct/people_places.py` | Kaggle T4, rồi CPU | STRUCT |
| 3. Định danh người | `people/link_crops.py`, `person_assign.py`, `roster_calib.py`, `build_roster.py`, `build_timeline.py` | CPU, khoảng 2 phút | Danh sách người, sự kiện |
| 4. Ghi người vào STRUCT | `struct/build_struct_people.py` | CPU | STRUCT v2 |
| 5. Tương tác | `interactions/modal_build_hoi_sg.py`, `interactions/filter_by_caption.py` | Modal, rồi CPU | HOI-SG |
| 6. Mô tả viết lại | `captions/prepare_fewshot_caption_packets.py` | CPU tạo gói, Codex hỗ trợ viết lại và sửa lỗi. GPU cho nhánh Qwen3-VL-30B | Mô tả tiếng Việt |
| 7. Vector ảnh | `embeddings/embed_naflex_modal.py`, `modal_embed_cradio_v4.py`, `modal_embed_cradio_extras.py` | Modal, GPU | `data/vectors/` |
| 8. Chỉ mục chữ | `app/src/build_5000_indexes.py` (BM25), `text_index/modal_build_5000_indexes.py` (SPLADE, BGE-M3) | CPU, rồi Modal | `data/index_assets/` |

Tệp `metadata_sample.csv` khôi phục từ tám cột đầu của danh mục ảnh khớp SHA-256 gốc. [Manifest](../scripts/rebuild_manifest.json) lưu mã băm của 18 đầu vào và bốn tệp vector, danh mục.

## Tái lập trên CPU

Sau khi giải nén theo [hướng dẫn](../docs/RUN.md), chạy `python scripts/reproduce.py --data`. Lệnh dựng lại BM25 từ mô tả đã lưu, lọc HOI-SG và đối chiếu 18 lớp với danh sách đã duyệt.

```bash
python offline/people/rebuild_roster_v2.py
python offline/people/repair_hoi_and_struct_from_roster_v2.py
```

Lọc đồ thị tương tác. Ba tệp đầu ra trùng SHA-256 với `data/index_assets/hoi_sg`.

```bash
python offline/interactions/filter_by_caption.py data/hoi_sg_raw data/index_assets/struct_v2 \
  data/index_assets/captions_all_batches_ban_moi.csv data/derived/hoi_sg
```

## Huấn luyện K15 và K18

`python scripts/from_images.py --train` dùng ba vùng ảnh và nhãn đã duyệt sau khi nạp [hai gói bổ sung](../docs/FROM_IMAGES.md). [Nhánh đối chiếu](people/README.md) đọc roster có sẵn. Các script cũ `person_assign.py`, `roster_calib.py` và `build_roster.py` thuộc thử nghiệm 15 lớp ban đầu.

## Mô tả ảnh với Qwen3-VL-30B

Trong quy trình ban đầu, Qwen3-VL-4B được thử ở bước metadata. Qwen3.5-9B hỗ trợ dự đoán tương tác. Codex hỗ trợ viết lại và sửa lỗi mô tả theo lô. CSV tiếng Việt dùng cho kết quả thi được xác định bằng mã băm trong `index_manifest_5000.json`.

Bản chạy lại dùng [Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct). Mỗi lượt nhận một ảnh và bằng chứng có cấu trúc của đúng mã ảnh. Mô tả cũ không được gửi vào lời nhắc. Bước kiểm tra trên CPU đọc 199 gói của ba lô.

```bash
python offline/captions/prepare_fewshot_caption_packets.py --mode build-packets --include-empty-hoi --split-by-batch
python offline/captions/qwen30b.py --check
```

Trên máy có đủ bộ nhớ GPU cho mô hình 30B, dùng môi trường vLLM riêng và máy chủ nội bộ. Mô hình đầy đủ không phù hợp một T4 16 GB. Lệnh đầu chạy ở cửa sổ riêng.

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct --host 127.0.0.1 --port 8001
python offline/captions/qwen30b.py --limit 5
python offline/captions/qwen30b.py
```

Chương trình ghi biên nhận từng ảnh vào `data/derived/qwen30b/`. Khi đủ 4.950 mô tả mới, chương trình giữ nguyên 50 bảng màu và xuất `captions_qwen30b.csv` cùng cấu trúc với bản thi. Để so sánh, dựng chỉ mục riêng và phát lại cùng truy vấn. Lần đo trên Modal dùng [mã chạy theo nhóm](captions/modal_caption.py). Xem [quy trình](../docs/JPEG.md) và [kết quả](../evaluation/results/README.md#dựng-lại-từ-jpeg).
