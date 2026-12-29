"""Xác suất 13 lớp ngoại hình cho mọi crop, theo hai cách, để build_roster.py dùng.

P_loho: crop của giờ h lấy từ model học không có giờ h (đo trung thực, dùng để hiệu chỉnh ngưỡng).
P_full: model học trên mọi giờ (dùng để ghi bảng người).
Ra: roster_prob.npz (P_loho, P_full, có thứ tự theo people_manifest_used.csv).
"""
import numpy as np

import person_assign as pa

if __name__ == "__main__":
    n = len(pa.man)
    allc = np.array([i for fr in pa.frames.values() for i in fr])
    hours = sorted(set(pa.hour[pa.lab_idx]))
    loo_probs = np.full((n, pa.K), np.nan, np.float32)
    for h in hours:
        print("bỏ giờ", h, flush=True)
        p_by_crop, _ = pa.run([x for x in hours if x != h], rounds=2)[-1]
        for i in allc[pa.hour[allc] == h]:
            loo_probs[i] = p_by_crop[i]
    p_by_crop, _ = pa.run(hours, rounds=2)[-1]
    full_probs = np.full((n, pa.K), np.nan, np.float32)
    for i in allc:
        full_probs[i] = p_by_crop[i]
    miss = np.isnan(loo_probs[:, 0]) & ~np.isnan(full_probs[:, 0])
    loo_probs[miss] = full_probs[miss]          # giờ không có nhãn (10h): không dùng để đo, lấy bản đủ
    np.savez(f"{pa.OUT}/roster_prob.npz", P_loho=loo_probs, P_full=full_probs)
    print("xong", int((~np.isnan(full_probs[:, 0])).sum()), "crop")
