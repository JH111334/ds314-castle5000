# Đánh giá truy hồi

[Điểm và thứ hạng](results/README.md) · [Notebook](../notebooks/README.md) · [Cài đặt](../docs/RUN.md)

| Tác vụ | Lệnh từ thư mục gốc | Đầu vào |
|---|---|---|
| Điểm, MRR và hiệu theo cặp | `python evaluation/summary.py` | [Điểm](results/official.csv), [thứ hạng](results/replay.csv) và [MRR](results/mrr.csv) |
| So sánh thứ tự trên T4 | `python evaluation/verify_t4.py` | [Kaggle](results/kaggle_t4.json) và [Modal](results/modal_t4.json) |
| Kiểm tra độ ổn định | `python evaluation/check_text_replay.py` | Chỉ mục 5.000 ảnh |
| Dựng từ JPEG | [Quy trình](../docs/JPEG.md) | Ảnh gốc và gói dữ liệu |

Điểm trung bình tính trên 22 lượt. MRR tính trên 16 trường hợp KIS cho mỗi cấu hình. Ảnh ngoài danh sách có nghịch đảo hạng bằng 0. Thời gian GPU là số đo tại thời điểm thực nghiệm.
