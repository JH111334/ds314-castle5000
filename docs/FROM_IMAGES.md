# Dựng lại từ 5.000 ảnh

Quy trình CPU kiểm tra JPEG, tính lại trạng thái cửa, số đếm và vị trí, huấn luyện bộ nhận dạng người rồi tạo bộ chỉ mục riêng. Các dự đoán tốn GPU được nạp từ tệp đã lưu. Phần cuối hướng dẫn cách thay từng nhóm dự đoán.

Để chạy lại Florence, OWLv2, SigLIP2, HOI và Qwen thay cho dự đoán lưu sẵn, xem [quy trình GPU](JPEG.md).

## Đầu vào

Dùng Python 3.12 theo [hướng dẫn cài đặt](RUN.md#cài-đặt). Chạy tại thư mục gốc. Đặt ba ZIP sau cạnh README bằng tài khoản được cấp quyền.

| Gói | Nội dung |
|---|---|
| [castle5000_assets.zip](https://drive.google.com/file/d/1FSB7JHtGNI3jun5xt7j2SAnb8YyMQPWb/view) | Nhãn nền, mô tả tiếng Việt, đồ thị tương tác thô, bản chỉ mục đối chiếu |
| [ds314_rebuild_inputs.zip](https://drive.google.com/file/d/1qu8M9Bde1GZtB6rPqwfuy2mAcANww9Ny/view) | 18 tệp gồm metadata gốc (`metadata_sample.csv`, 5.000 dòng), CSV và hộp từng lô, STRUCT, danh sách bảng màu, nhãn duyệt, hồ sơ, liên kết, biên nhận và 15 vùng bếp |
| [ds314_people_bands.zip](https://drive.google.com/file/d/1X6cBVQz7Zk4tm65zXYCVeg4fhXZrMbK0/view) | Danh mục và 39.510 vector SigLIP2 NaFlex 1.152 chiều đã mã hóa lại |

Giải nén ba lô của môn học vào `data/images/Batch1/`, `Batch2/`, `Batch3/` dưới cùng thư mục `images`. Ví dụ `data/images/Batch1/08_1002.jpg`. Mỗi ảnh giữ tên và nội dung JPEG gốc 1280 × 720. Tổng số ảnh từng lô là 1.853, 1.767 và 1.380. Giữ các gói dữ liệu ở chế độ riêng tư.

## Chạy trên CPU

```bash
python -m pip install -r requirements-text.txt
python scripts/data.py unpack castle5000_assets.zip
python scripts/from_images.py --archive ds314_rebuild_inputs.zip --bands ds314_people_bands.zip --crops --train
python evaluation/verify_from_images.py
python app/src/text_app.py --assets data/raw_rebuild/runtime/index_assets "Một người mở tủ lạnh" --top 3
python evaluation/check_text_replay.py --assets data/raw_rebuild/runtime/index_assets
```

Để xem ảnh trong trình duyệt, chạy `python app/src/text_app.py --assets data/raw_rebuild/runtime/index_assets --serve` rồi mở http://127.0.0.1:8000. Đặt `DS314_DATA_ROOT` thành đường dẫn tuyệt đối nếu dùng ổ khác và thay tiền tố `data/` trong đối số bằng thư mục đó. Các lệnh GPU bên dưới dùng vị trí mặc định.

Sau lần giải nén đầu, lệnh `python scripts/from_images.py --train` dùng lại vector và bỏ bước ghi 13.170 ảnh cắt. [Manifest](../scripts/rebuild_manifest.json) khóa từng tệp. Dùng thư mục dữ liệu riêng nếu đổi nguồn. Bản dùng khi thi nằm ở `data/index_assets/`.

## Kiểm tra đầu ra

Các đường dẫn sau tính từ `data/raw_rebuild/`.

| Đầu ra | Phép kiểm |
|---|---|
| `catalog.csv`, `keyframe_map.csv`, `batch1.jsonl` đến `batch3.jsonl` | So SHA-256 từng JPEG với hộp Florence, kiểm tra mã ảnh và thứ tự vector |
| `csv/`, `merged.csv` | Đếm lại nhãn theo hộp, lấy phần mô tả Qwen đã xử lý từ CSV lưu, ghép mô tả gốc rồi đối chiếu từng byte của ba CSV và bản gộp |
| `struct/`, `fridge.json` | Dùng vật đã xác nhận, tính lại người, vị trí và cửa từ quy tắc điểm ảnh. Đối chiếu 5.000 bản ghi trừ trường nguồn gốc. Giữ 50 bảng màu để bảo toàn thứ tự |
| `crops/`, `people_link.csv` | Kiểm danh mục và liên kết hộp cho 13.170 ảnh cắt khi bật `--crops` |
| `trained/training.json`, `trained/roster_k18.jsonl` | Học K15 và K18 từ nhãn đã duyệt, giữ lại từng giờ và tính độ chính xác sau liên kết |
| `runtime/index_assets/` | Ghép người vào STRUCT và HOI-SG, dựng dòng thời gian, sự kiện và BM25. Kiểm tra 5.000 mã, nạp ứng dụng và gửi truy vấn |
| `rebuild_results.json` | Đối chiếu với [biên nhận](../evaluation/results/rebuild_results.json). Sai khác do thư viện số hoặc phần cứng cần kiểm tra riêng |

Chạy 45 cấu hình tìm kiếm với ba trạng thái tắt, bật, tắt xếp hạng lại. Chương trình kiểm tra thứ tự khi trở về trạng thái ban đầu, tập ứng viên trong 50 vị trí đầu và phần còn lại của danh sách.

## Mã hóa lại vùng người

Dùng môi trường Modal có quyền xử lý dữ liệu. Lệnh sau gửi ảnh cắt lên GPU L4 và có tính phí. Chạy trong thư mục dữ liệu mới nếu muốn giữ cả hai lần huấn luyện.

```bash
python -m pip install "modal==1.6.3"
modal setup
python scripts/from_images.py --archive ds314_rebuild_inputs.zip --crops
modal run offline/people/embed_bands.py --crops data/raw_rebuild/crops --output data/raw_rebuild/emb_fresh
python offline/people/train_roster.py --emb data/raw_rebuild/emb_fresh
python offline/people/assemble_runtime.py --name runtime_fresh
python app/src/text_app.py --assets data/raw_rebuild/runtime_fresh/index_assets "Người áo xám" --top 3
```

Bỏ qua `modal setup` nếu đã đăng nhập. [Bộ mã hóa](../offline/people/embed_bands.py) lấy cả ảnh, vùng 10–55% và 50–95% theo chiều cao. PCA giảm 3.456 chiều xuống 256 chiều trên 4.000 ảnh cắt lấy mẫu với seed 0. [Kết quả](../evaluation/results/README.md#định-danh-từ-ảnh-gốc) dùng vector mới. Hai ma trận vùng trên và dưới của lần thi không còn trong các gói đã đối chiếu. Ma trận toàn thân mã hóa lại có cosine trung vị 0,99894 với bản cũ, 23/13.170 cặp dưới 0,99.

## Thay dự đoán đã lưu

Các nhánh này tạo kết quả thực nghiệm mới. Mô tả tiếng Việt đã qua biên tập và nhãn duyệt thủ công là đầu vào riêng. Không thể suy ra đúng từng chữ và từng nhãn từ JPEG. Lệnh CPU phía trên dùng các bản lưu đã kiểm tra, gồm cả hộp Florence, vật OWLv2 đã qua SigLIP2 và quan hệ HOI. Bộ so sánh SHA-256 dành cho nhánh dùng lại dữ liệu.

### Quan hệ và vector ảnh

Sau khi có `data/catalog.csv`, cài Modal và chạy ba phép kiểm đầu vào.

```bash
python offline/interactions/modal_build_hoi_sg.py --mode dry-run-pilot
python offline/embeddings/modal_embed_cradio_v4.py --mode dry-run
python offline/embeddings/modal_embed_cradio_extras.py --task dry-run
```

Đặt `DS314_HOI_SG_VOLUME` và `CASTLE_VOLUME` cùng một tên Volume riêng. Các lệnh sau tải ảnh và chạy GPU. Bước quan hệ dùng roster, hồ sơ và STRUCT của bản thi theo mặc định. Để dùng K18 mới, thêm `--roster-jsonl`, `--profiles-json` và `--struct-dir` trỏ đến `roster.jsonl`, `person_profiles.json` và `struct_v2/` trong `runtime/index_assets/`.

```bash
python offline/interactions/modal_build_hoi_sg.py --mode stage-images
python offline/interactions/modal_build_hoi_sg.py --mode pilot
python offline/interactions/modal_build_hoi_sg.py --mode full
python offline/people/assemble_runtime.py --hoi data/intermediate/hoi_sg --name runtime_hoi
python offline/embeddings/modal_embed_cradio_v4.py --mode full
python offline/embeddings/modal_embed_cradio_extras.py --task spatial-full --variant B3a_map_head_raw
python offline/embeddings/modal_embed_cradio_extras.py --task person-crops
```

C-RADIO dùng 125.000 vùng ảnh và 12.716 hộp người cho truy vấn. K18 dùng danh mục khác với 13.170 ảnh cắt. [NaFlex](../offline/embeddings/embed_naflex_modal.py) đọc Volume riêng `castle5000-keyframes` có các thư mục `Batch1`, `Batch2`, `Batch3` ở gốc.

```bash
modal run offline/embeddings/embed_naflex_modal.py --keyframe-map data/raw_rebuild/keyframe_map.csv --windows data/raw_rebuild/sources/windows15_spec.json
```

Xem [chạy đa phương thức](RUN.md) để nạp các gói vector đã đối chiếu. Ứng dụng chữ dựng ở trên dùng BM25, STRUCT và bộ xếp lại. SPLADE và BGE-M3 của bản thi được phân phối riêng trong `castle5000_assets.zip`.

### Hộp và mô tả

Sau bước `stage-images`, chạy ví dụ PowerShell sau cho ba lô. Giữ các đầu ra mới tách khỏi `sources/`.

```powershell
$env:PYTHONPATH = (Resolve-Path offline/metadata).Path
foreach ($i in 1..3) {
    $base = "data/raw_rebuild"
    $file = "$base/batch$i.jsonl"
    $hash = (Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant()
    $count = @(1853,1767,1380)[$i-1]
    foreach ($model in "florence","qwen") {
        modal run offline/metadata/castle5000_metadata_modal_final.py --backend $model --batch $i --manifest $file --manifest-sha256 $hash --root castle5000 --output "$base/$model$i.json"
        if ($LASTEXITCODE) { throw "Batch $i $model" }
    }
    python offline/metadata/castle5000_finalize_metadata.py --batch $i --manifest $file --original "$base/sources/metadata_sample.csv" --florence "$base/florence$i.json" --qwen "$base/qwen$i.json" --output "$base/new$i" --expected-rows $count
    if ($LASTEXITCODE) { throw "Batch $i" }
}
```

Với vật thể, chạy [OWLv2](../offline/struct/kaggle_explore_objects.ipynb) rồi [SigLIP2](../offline/struct/kaggle_verify_objects.ipynb). Đặt `owl_labels.json`, `verify_classes.json`, `verified.jsonl` vào `data/raw_rebuild/`. Để thay riêng vật và giữ hộp người, chạy lệnh sau.

```bash
python offline/struct/build_struct.py --verified data/raw_rebuild/verified.jsonl --owl-labels data/raw_rebuild/owl_labels.json --verify-classes data/raw_rebuild/verify_classes.json --bbox-dir data/raw_rebuild/sources --lexicon offline/struct/lexicon/kitchen_lexicon_v0.7.json --testcards data/raw_rebuild/sources/exclude_testcard.txt --fridge data/raw_rebuild/fridge.json --out-dir data/raw_rebuild/new_struct
```

[Quy trình mô tả](../offline/README.md) xuất bản đề xuất riêng. Khi đã duyệt đủ 5.000 mã, truyền đường dẫn CSV qua `python offline/people/assemble_runtime.py --captions data/raw_rebuild/captions_new.csv --name runtime_new`.
