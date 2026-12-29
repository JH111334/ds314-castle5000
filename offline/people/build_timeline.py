"""Dòng thời gian từng người: các đoạn có mặt liên tục, trong mỗi đoạn là các chặng ở từng chỗ (place), và sự kiện
đến / rời đi / chuyển chỗ. Đọc bảng người (roster/roster.jsonl) + chỗ đứng của crop (people_link.csv).

Luật:
  - Một đoạn kết thúc khi người đó vắng >= MISS frame liên tiếp hoặc không thấy quá GAP_S giây.
  - Chỗ đứng đổi chỉ trong 1 frame rồi quay lại chỗ cũ -> coi như nhiễu, gộp vào chỗ cũ.
  - Người "suy ra" (không có crop) lấy chỗ của lần thấy trước.
Chạy: python offline/people/build_timeline.py
Ra:   data/people/roster/timeline.json  {người: [đoạn]}, data/people/roster/events.jsonl
"""
import csv
import json
import os

from paths import PEOPLE

MISS, GAP_S = 3, 120


def hms(t):
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def load():
    place = {r["crop"]: r["place"] for r in csv.DictReader(open(os.path.join(PEOPLE, "people_link.csv"), encoding="utf-8"))}
    frames = []
    for line in open(os.path.join(PEOPLE, "roster", "roster.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        t = r["hour"] * 3600 + r["sec"]
        seen = {}
        for it in r["items"]:
            if it["person"] is None:
                continue
            seen[it["person"]] = (place.get(it["crop"]) if it["crop"] else None, it["src"])
        frames.append((t, r["imageID"].split("Kitchen_")[-1], seen))
    frames.sort()
    return frames


def segments(frames, pid):
    out, cur, miss, last_place = [], None, 0, None
    for t, fr, seen in frames:
        if pid in seen:
            pl, src = seen[pid]
            pl = pl or last_place
            last_place = pl or last_place
            if cur is not None and t - cur["obs"][-1][0] > GAP_S:
                out.append(cur)
                cur = None
            if cur is None:
                cur = {"obs": []}
            cur["obs"].append((t, fr, pl, src))
            miss = 0
        elif cur is not None:
            miss += 1
            if miss >= MISS:
                out.append(cur)
                cur, miss = None, 0
    if cur is not None:
        out.append(cur)
    return [finish(s) for s in out]


def finish(seg):
    obs = seg["obs"]
    pls = [o[2] for o in obs]
    for i in range(1, len(pls) - 1):                    # nhiễu một frame
        if pls[i] != pls[i - 1] and pls[i - 1] == pls[i + 1]:
            pls[i] = pls[i - 1]
    legs = []
    for (t, fr, _, _), pl in zip(obs, pls):
        if legs and legs[-1]["place"] == pl:
            legs[-1].update(end=t, end_frame=fr, n=legs[-1]["n"] + 1)
        else:
            legs.append({"place": pl, "start": t, "end": t, "start_frame": fr, "end_frame": fr, "n": 1})
    return {"start": obs[0][0], "end": obs[-1][0], "start_frame": obs[0][1], "end_frame": obs[-1][1], "n": len(obs),
            "n_inferred": sum(1 for o in obs if o[3] != "seen"), "legs": legs}


def main():
    frames = load()
    pids = sorted({p for _, _, s in frames for p in s})
    tl, events = {}, []
    for pid in pids:
        segs = [s for s in segments(frames, pid) if s["n"] >= 2]        # thấy đúng 1 frame -> bỏ (dễ là nhầm)
        tl[pid] = segs
        for s in segs:
            events.append({"t": s["start"], "time": hms(s["start"]), "frame": s["start_frame"], "person": pid,
                           "type": "den", "place": s["legs"][0]["place"]})
            events.append({"t": s["end"], "time": hms(s["end"]), "frame": s["end_frame"], "person": pid,
                           "type": "roi_di", "place": s["legs"][-1]["place"]})
            for a, b in zip(s["legs"], s["legs"][1:]):
                if b["n"] >= 2:
                    events.append({"t": b["start"], "time": hms(b["start"]), "frame": b["start_frame"], "person": pid,
                                   "type": "chuyen_cho", "from": a["place"], "place": b["place"]})
    events.sort(key=lambda e: e["t"])
    out = os.path.join(PEOPLE, "roster")
    json.dump({str(k): v for k, v in tl.items()}, open(os.path.join(out, "timeline.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    with open(os.path.join(out, "events.jsonl"), "w", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    for pid in pids:
        segs = tl[pid]
        tot = sum(s["end"] - s["start"] for s in segs)
        print(f"người {pid:2d}: {len(segs):3d} đoạn, tổng {tot // 60:4d} phút, "
              f"dài nhất {max((s['end'] - s['start'] for s in segs), default=0) // 60:3d} phút")
    print("sự kiện:", {k: sum(1 for e in events if e["type"] == k) for k in ("den", "roi_di", "chuyen_cho")})


if __name__ == "__main__":
    main()
