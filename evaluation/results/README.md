# Kết quả CASTLE5000

[Điểm](official.csv) · [Thứ hạng](replay.csv) · [MRR](mrr.csv) · [Tổng hợp](report_tables.json) · [Từ JPEG](jpeg.json)

Từ thư mục gốc, chạy `python evaluation/summary.py` để tính điểm và MRR từ các CSV, `python evaluation/verify_t4.py` để đối chiếu hai máy chủ. Các số đo thời gian được ghi nhận ở môi trường chạy gốc.

## Dựng lại từ JPEG

[Chỉ mục](jpeg.json) được dựng từ 5.000 ảnh gồm 4.950 khung hoạt động và 50 bảng màu. [Quy trình](../../docs/JPEG.md) · [Notebook](../../notebooks/05_jpeg_ui.ipynb)

## Định danh từ ảnh gốc

| Phiên bản | Nhãn | Đúng theo người | Đúng theo lớp ngoại hình |
|---|---:|---:|---:|
| K15 sau duyệt, lần đầu | 775 | 752/770 (97,66%) | 95,45% |
| K15 mã hóa lại | 775 | 748/770 (97,14%) | 94,81% |
| K18 lần đầu | 816 | 789/811 (97,29%) | 93,83% |
| K18 mã hóa lại | 816 | 789/811 (97,29%) | 93,83% |

K18 ban đầu nhận đúng 555/566 ở cảnh thường và 234/245 ở cảnh đông. Lần chạy lại đạt 554/566 và 235/245. Hai tổng bằng nhau dù dự đoán khác nhau. Mỗi phiên bản giữ lại từng giờ khi học có giám sát, dùng PCA chung trên 4.000 ảnh cắt lấy mẫu từ mọi giờ. K15 và K18 có tập đánh giá khác nhau.

[Lệnh tái lập](../../docs/FROM_IMAGES.md) · [Biên nhận tổng hợp](rebuild_results.json) · [Mã đối chiếu](../verify_from_images.py)

## Điểm thi

Nhóm giải đúng 20/22 câu sau 31 lượt nộp. Điểm trung bình 784,36/1.000 tính cả hai câu chưa giải. Thời gian tính từ lúc mở câu đến lần nộp đúng đầu tiên. Dấu gạch ngang ở cột thời gian biểu thị chưa có lần nộp đúng.

![Thời điểm nộp đúng và sai của 22 câu](figures/official.png)

| Câu | Lượt nộp | Kết quả | Thời gian (s) | Điểm / 1.000 |
|---|---:|---|---:|---:|
| KIS01 | 1 | Đúng lần đầu | 106,36 | 822,73 |
| KIS02 | 1 | Đúng lần đầu | 43,16 | 928,07 |
| KIS03 | 5 | **Chưa giải** | — | 0,00 |
| QA01 | 1 | Đúng lần đầu | 69,99 | 927,09 |
| KIS04 | 2 | **Chưa giải** | — | 0,00 |
| KIS05 | 1 | Đúng lần đầu | 95,70 | 840,51 |
| QA02 | 1 | Đúng lần đầu | 12,63 | 986,84 |
| KIS06 | 2 | Đúng sau khi sửa | 43,11 | 828,15 |
| KIS07 | 1 | Đúng lần đầu | 58,29 | 902,86 |
| KIS08 | 1 | Đúng lần đầu | 85,31 | 857,81 |
| QA03 | 1 | Đúng lần đầu | 37,30 | 961,14 |
| KIS09 | 1 | Đúng lần đầu | 43,17 | 928,05 |
| KIS10 | 1 | Đúng lần đầu | 70,81 | 881,98 |
| QA04 | 1 | Đúng lần đầu | 26,33 | 972,57 |
| KIS11 | 1 | Đúng lần đầu | 72,20 | 879,67 |
| KIS12 | 2 | Đúng sau khi sửa | 98,91 | 735,15 |
| KIS13 | 2 | Đúng sau khi sửa | 168,42 | 619,30 |
| QA05 | 1 | Đúng lần đầu | 66,12 | 931,12 |
| KIS14 | 1 | Đúng lần đầu | 135,54 | 774,10 |
| KIS15 | 1 | Đúng lần đầu | 160,80 | 732,00 |
| KIS16 | 1 | Đúng lần đầu | 57,67 | 903,89 |
| QA06 | 2 | Đúng sau khi sửa | 54,86 | 842,85 |

[Nguồn CSV](official.csv) · [Biểu đồ PDF](figures/official.pdf) · [Tính điểm](../summary.py)

## Tác động của xếp lại

Mỗi dòng ghép cùng 16 câu trước và sau khi xếp lại. MRR là trung bình nghịch đảo hạng của ảnh đúng đầu tiên, bằng 0 cho câu không có ảnh đúng trong danh sách. Chênh lệch tính trên số chưa làm tròn. Khoảng tin cậy 95% lấy từ 10.000 mẫu bootstrap ghép cặp với seed 314.

| Truy vấn | MRR tắt | MRR bật | Chênh lệch | Khoảng 95% |
|---|---:|---:|---:|---:|
| Sum · lúc nộp | 0,1461 | 0,1358 | -0,0103 | [-0,0284, 0,0013] |
| Sum · gợi ý 6 | 0,4994 | 0,5454 | 0,0460 | [-0,0030, 0,1409] |
| Sum · 5 ô | 0,5353 | 0,5056 | -0,0297 | [-0,0934, 0,0033] |
| Geo · lúc nộp | 0,1726 | 0,1181 | -0,0544 | [-0,1449, -0,0010] |
| Geo · 5 ô | 0,4329 | 0,4606 | 0,0277 | [-0,0244, 0,1002] |

Chỉ khoảng của Geo tại mốc nộp nằm hoàn toàn dưới 0. Năm cấu hình cùng dùng một tập câu hỏi. Các khoảng được tính riêng cho từng cấu hình.

[Thứ hạng gốc](replay.csv) · [MRR](mrr.csv) · [Biểu đồ PDF](figures/replay.pdf) · [Mã tính lại](../summary.py)

## Giao diện trên Modal T4

[Trước khi tách chế độ](ui_t4_baseline.json) · [Sau khi tách chế độ](ui_t4.json) · [Notebook](../../notebooks/06_gpu_ui.ipynb) · [Mã kiểm tra](../../scripts/verify_gpu_ui.py)

Máy chủ chạy bằng Python 3.12, PyTorch 2.8.0+cu128 và Transformers 4.57.6 trên một Tesla T4. Lần đầu dùng hai gói vector cho `contest`, sau đó thêm hai gói cho `dual`. Lần sau nạp cả bốn gói ngay từ đầu. SHA-256 của hai tệp dữ liệu đầu vào được ghi trong từng biên nhận. Gói `inputs` gồm vector và chỉ mục. Gói `images` chứa ảnh JPEG. Ở lượt sau, máy gọi mất kết nối DNS khi nhận kết quả. Hai biên nhận đã được ghi trên Modal Volume. Nội dung của lần chạy `dual` khớp nhật ký máy chủ. Cả hai lần chạy cho cùng 17 danh sách top 120 trên ba tổ hợp chế độ và bộ mã hóa.

| Chế độ | Bộ mã hóa được chọn | Chiều vector người | ID truy xuất | Vị trí đổi trong top 50 | Ảnh đầu trên Chromium |
|---|---|---:|---:|---:|---|
| contest | C-RADIOv4-H | 1.536 | 5.000 | 45 | `day1_Kitchen_19_1002` |
| dual | C-RADIOv4-H | 1.536 | 5.000 | 45 | `day1_Kitchen_19_1002` |
| dual | SigLIP2 NaFlex | 1.152 | 5.000 | 45 | `day1_Kitchen_16_2054` |

- **Độ phủ.** Danh mục theo giờ khớp 5.000 ID trong `keyframe_map.csv`. Máy chủ trả đủ ảnh và ảnh thu nhỏ. Kênh toàn khung trả đúng từng nhóm 500 ứng viên. Dữ liệu HOI và mô tả tinh chỉnh có 4.950 dòng mỗi nguồn.
- **Xếp hạng.** Hai gợi ý tiếng Anh về người mặc áo xanh và việc rửa bát được tìm bằng kênh hình, chữ và kết hợp Sum. Bộ xếp lại `fine_grained_v2+hoi_sg` thay đổi 45 vị trí trong 50 ảnh đầu, giữ nguyên 70 vị trí sau và khôi phục thứ tự khi tắt. Kênh người dùng “người mặc áo xanh”. C-RADIO có thêm lần tìm theo vùng Spatial. SHA-256 được tính trên 120 ID nối bằng ký tự xuống dòng, không có dòng trống cuối.
- **Giao diện.** Chromium gửi “Một người mở tủ lạnh” qua Hình+Chữ và kiểm tra ảnh đầu hiển thị. Mã ảnh trong bảng là kết quả quan sát từ giao diện. Các lượt kiểm không nộp DRES.
- **Kênh chữ.** BGE-M3 chạy trên CUDA cùng BM25 và STRUCT. SPLADE có [trọng số mặc định](../../app/configs/finalizing_fe.json) 0,15 khi nạp được mô hình. Nhóm tắt kênh này khi thi trực tiếp. Ở chế độ từ điển dự phòng, giao diện tự tắt SPLADE nếu có kênh chữ khác.

## Đối chiếu Tesla T4

**Sáu cặp danh sách trùng nhau ở cả 120 hạng.** Hai máy chủ dùng cùng phiên bản mã nguồn, Transformers 4.57.6 và hai gợi ý “a man in a blue shirt”, “washing dishes near the sink”. Kaggle dùng PyTorch 2.11.0+cu130, Modal dùng 2.8.0+cu128. Cả hai nạp đủ 5.000 ảnh, 4.950 mô tả, 4.950 đồ thị tương tác và hai bộ vector người 1.152 và 1.536 chiều. Cả hai máy dùng từ điển dự phòng. Phép đo không đánh giá suy luận bằng mô hình SPLADE-v3.

| Lượt tìm | Kaggle (ms) | Modal (ms) | Thứ tự 120 ảnh |
|---|---:|---:|---|
| Hình | 257,1 | 221,8 | Trùng |
| Chữ | 265,1 | 226,1 | Trùng |
| Sum | 359,8 | 264,3 | Trùng |
| Sum xếp lại | 372,2 | 637,1 | Trùng |
| Geo xếp lại | 372,5 | 266,2 | Trùng |
| Sum lặp lại | 900,9 | 262,1 | Trùng |

Với Sum, xếp lại 50 ảnh đầu (α = 0,35) làm đổi 47 vị trí trên mỗi máy chủ. Tập 50 ảnh và phần sau hạng 50 giữ nguyên. Khi tắt xếp lại, danh sách trở về đúng thứ tự ban đầu.

Thời gian do [máy chủ ghi](../../app/src/search_ranking.py) cho từng lượt. Hai lần gọi Sum trên Kaggle mất 359,8 và 900,9 ms dù trả kết quả giống nhau. Số lượt đo còn ít để kết luận về tốc độ hai nền tảng. Sáu lượt dùng lại cùng một cặp gợi ý và không chấm kết quả DRES.

[Biên nhận Kaggle](kaggle_t4.json) · [Biên nhận Modal](modal_t4.json) · [Kiểm tra mã băm](../verify_t4.py) · [Notebook](../../notebooks/00_results.ipynb)


## Đối chiếu phiên bản

Trường `revision_sha256` là SHA-256 của chuỗi định danh phiên bản Git tại thời điểm đo. Hai máy chủ phải có cùng giá trị này. Các mã băm trong `files` đối chiếu các tệp đã xuất. Thời gian, số ảnh và thứ tự truy hồi được giữ nguyên từ lần đo trên T4.
