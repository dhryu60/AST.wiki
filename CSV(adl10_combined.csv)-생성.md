좋아. 아래 **단일 파이썬 스크립트**는 AudioSet 메타데이터 CSV와 VGGSound 메타데이터 CSV를 읽어서, 네가 정의한 **ADL 10종(target_label)** 에 해당하는 항목만 자동 필터링해 **하나의 CSV(adl10_combined.csv)** 로 만들어줘.

* AudioSet: `YTID,start_seconds,end_seconds,positive_labels` 형식(일반적인 balanced/unbalanced/train_eval CSV) 가정
* VGGSound: `video_id,start_seconds,label` 또는 `video_id,start,label` 형식 가정
* 클래스 매핑은 아래 `LABEL_MAP`에서 자유롭게 수정 가능(별칭/유사 라벨 포함)

---

### 통합 스크립트: `build_adl10_from_audioset_vggsound.py`

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_adl10_from_audioset_vggsound.py

- AudioSet, VGGSound 메타데이터에서 10종 ADL 라벨만 뽑아 하나의 CSV로 병합
- 출력 컬럼: target_label, source_dataset, source_label, url_or_id, start_s, end_s, split, notes

사용 예:
  python build_adl10_from_audioset_vggsound.py \
      --audioset_csv audioset_balanced_train_segments.csv \
      --vgg_csv vggsound_train.csv \
      --out_csv adl10_combined.csv \
      --per_class_limit 300 \
      --seed 42

필수 파일 포맷 가정:
- AudioSet CSV: YTID,start_seconds,end_seconds,positive_labels
- VGGSound CSV: video_id,start_seconds,label (혹은 start 라벨명은 자동 감지)

주의:
- 이 스크립트는 메타데이터만 가공한다(다운로드/클리핑은 별도 스크립트로).
"""

import argparse
import csv
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple

# --------------------------
# 1) 프로젝트 타겟 라벨(10종)
# --------------------------
TARGET_LABELS = [
    "tv_watch",      # TV 시청
    "paper_rustle",  # 책/신문 넘김
    "clothes",       # 옷 마찰/입기
    "cooking_fry",   # 요리(지글지글/볶음)
    "dishwash",      # 설거지
    "eating",        # 식사(식기/씹기)
    "exercise",      # 체조/스트레칭(소리 약함)
    "face_wash",     # 세수/양치
    "smartphone",    # 스마트폰(터치/클릭/알림)
    "vacuum",        # 청소기
]

# -----------------------------------------------------------
# 2) 소스 라벨 → 타겟 라벨 매핑(LABEL_MAP)
#    - AudioSet/VGGSound 라벨명/별칭을 최대한 포함
#    - 필요시 아래에 항목 추가/수정
# -----------------------------------------------------------
LABEL_MAP: Dict[str, str] = {
    # tv_watch
    "television": "tv_watch",
    "tv": "tv_watch",
    "tv sound": "tv_watch",
    "speech television": "tv_watch",
    "news broadcast": "tv_watch",

    # paper_rustle
    "paper rustling": "paper_rustle",
    "paper_rustling": "paper_rustle",
    "paper": "paper_rustle",
    "book": "paper_rustle",
    "page turning": "paper_rustle",

    # clothes
    "clothes rustling": "clothes",
    "clothes_rustling": "clothes",
    "fabric rustle": "clothes",

    # cooking_fry
    "frying (food)": "cooking_fry",
    "frying": "cooking_fry",
    "sizzling": "cooking_fry",
    "cooking": "cooking_fry",
    "stir-fry": "cooking_fry",

    # dishwash
    "dishes": "dishwash",
    "cutlery clatter": "dishwash",
    "water tap": "dishwash",
    "sink": "dishwash",
    "washing dishes": "dishwash",

    # eating
    "eating": "eating",
    "eating sounds": "eating",
    "cutlery": "eating",
    "chewing": "eating",
    "tableware": "eating",

    # exercise (소리가 약해 VGG/AS 라벨이 모호 → 보수적 매핑)
    "breathing": "exercise",
    "clothes rustling": "exercise",  # 운동시 마찰 대체
    "footsteps": "exercise",

    # face_wash
    "toothbrush": "face_wash",
    "electric toothbrush": "face_wash",
    "electric_shaver_toothbrush": "face_wash",  # DESED 라벨명 참조용
    "water tap": "face_wash",
    "sink": "face_wash",

    # smartphone
    "typing": "smartphone",
    "keyboard": "smartphone",
    "click": "smartphone",
    "mouse click": "smartphone",
    "notification": "smartphone",

    # vacuum
    "vacuum cleaner": "vacuum",
    "vacuum_cleaner": "vacuum",
}

# 라벨 문자열 정규화용
def _norm(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^a-z0-9\s/()\-]+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

# LABEL_MAP 키들도 정규화 사전으로 바꿔두기
NORM_LABEL_MAP = {_norm(k): v for k, v in LABEL_MAP.items()}

# 여러 라벨 중 하나라도 매핑되면 해당 target 반환
def map_source_label_to_target(labels: List[str]) -> List[Tuple[str, str]]:
    """
    input labels: 원천 라벨 문자열 리스트
    return: (target_label, matched_source_label_norm) 리스트 (중복 제거)
    """
    out = []
    seen = set()
    for lab in labels:
        nlab = _norm(lab)
        if nlab in NORM_LABEL_MAP:
            tgt = NORM_LABEL_MAP[nlab]
            if (tgt, nlab) not in seen:
                out.append((tgt, nlab))
                seen.add((tgt, nlab))
    return out

def read_audioset_rows(csv_path: str) -> List[dict]:
    """
    AudioSet CSV 포맷 예:
        YTID,start_seconds,end_seconds,positive_labels
    positive_labels 예: "/m/0l14j_","/m/01b_21" 또는 사람이 읽을 수 있는 라벨일 수도 있음.
    이 스크립트는 사람이 읽을 수 있는 라벨 CSV(라벨 텍스트가 들어간 버전)를 권장.
    """
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.lower() for c in reader.fieldnames]
        # 필드명 스니핑
        ytid_col = "ytid" if "ytid" in cols else "youtube_id" if "youtube_id" in cols else None
        start_col = "start_seconds" if "start_seconds" in cols else "start" if "start" in cols else None
        end_col = "end_seconds" if "end_seconds" in cols else "end" if "end" in cols else None
        pos_col = "positive_labels" if "positive_labels" in cols else "labels" if "labels" in cols else None
        if not (ytid_col and start_col and end_col and pos_col):
            raise ValueError(f"[AudioSet] CSV 필드명을 확인하세요. 사용 가능한 필드: {reader.fieldnames}")

        for r in reader:
            ytid = r.get(ytid_col) or r.get("YTID") or r.get("Ytid")
            start = r.get(start_col, "").strip()
            end = r.get(end_col, "").strip()
            labs = r.get(pos_col, "")
            # 라벨들이 콤마/세미콜론/공백/따옴표 등으로 섞여 있을 수 있음 → 토큰화
            labs = re.split(r'[,;]+', labs)
            labs = [l.strip(' "\'') for l in labs if l.strip(' "\'')]
            if not ytid:
                continue
            rows.append({
                "source_dataset": "AudioSet",
                "id": ytid,
                "start_s": start or "",
                "end_s": end or "",
                "labels": labs,
            })
    return rows

def read_vgg_rows(csv_path: str) -> List[dict]:
    """
    VGGSound CSV 포맷 예:
        video_id,start_seconds,label
    혹은:  video_id,start,label
    """
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.lower() for c in reader.fieldnames]
        vid_col = "video_id" if "video_id" in cols else "ytid" if "ytid" in cols else None
        start_col = "start_seconds" if "start_seconds" in cols else "start" if "start" in cols else None
        label_col = "label" if "label" in cols else None
        if not (vid_col and start_col and label_col):
            raise ValueError(f"[VGGSound] CSV 필드명을 확인하세요. 사용 가능한 필드: {reader.fieldnames}")

        for r in reader:
            vid = r.get(vid_col)
            start = r.get(start_col, "").strip()
            label = r.get(label_col, "")
            if not vid or not label:
                continue
            # VGGSound는 보통 10초 샘플이므로 end_s = start + 10 으로 둔다.
            try:
                s = float(start)
                end = f"{s + 10.0:.3f}"
            except Exception:
                s = start
                end = ""  # 파싱 실패 시 비움
            rows.append({
                "source_dataset": "VGGSound",
                "id": vid,
                "start_s": f"{s}",
                "end_s": f"{end}",
                "labels": [label],
            })
    return rows

def build(args):
    random.seed(args.seed)

    # 읽기
    all_rows: List[dict] = []
    if args.audioset_csv and os.path.isfile(args.audioset_csv):
        all_rows += read_audioset_rows(args.audioset_csv)
    if args.vgg_csv and os.path.isfile(args.vgg_csv):
        all_rows += read_vgg_rows(args.vgg_csv)

    # 타겟 라벨별 버킷
    per_target: Dict[str, List[dict]] = defaultdict(list)

    for r in all_rows:
        mapped = map_source_label_to_target(r["labels"])
        if not mapped:
            continue
        # 여러 라벨이 매핑될 수도 있으므로, 타겟 라벨별로 복수 등록
        for tgt, matched_src in mapped:
            if tgt not in TARGET_LABELS:
                continue
            item = {
                "target_label": tgt,
                "source_dataset": r["source_dataset"],
                "source_label": matched_src,   # 정규화된 매칭 라벨
                "url_or_id": r["id"],
                "start_s": r.get("start_s", ""),
                "end_s": r.get("end_s", ""),
                "split": "train",              # 기본값(train). 필요시 후처리에서 stratified split
                "notes": "",
            }
            per_target[tgt].append(item)

    # 클래스별 샘플 제한/셔플
    final_rows: List[dict] = []
    for tgt in TARGET_LABELS:
        items = per_target.get(tgt, [])
        random.shuffle(items)
        if args.per_class_limit and args.per_class_limit > 0:
            items = items[: args.per_class_limit]
        final_rows.extend(items)

    # 간단한 분할 옵션(원하면 여기서 비율로 train/val/test 나눌 수 있음)
    if args.split_ratio:
        ratio = args.split_ratio
        # 입력: "8,1,1" → train:val:test
        try:
            t, v, te = [int(x) for x in ratio.split(",")]
            s = max(t + v + te, 1)
            tr_p, va_p = t / s, v / s
        except Exception:
            tr_p, va_p = 0.8, 0.1

        # 타겟별로 나눔(균형 유지)
        split_rows: List[dict] = []
        by_target = defaultdict(list)
        for r in final_rows:
            by_target[r["target_label"]].append(r)
        for tgt, items in by_target.items():
            n = len(items)
            n_tr = int(round(n * tr_p))
            n_va = int(round(n * va_p))
            # 나머지 test
            for i, it in enumerate(items):
                if i < n_tr:
                    it["split"] = "train"
                elif i < n_tr + n_va:
                    it["split"] = "val"
                else:
                    it["split"] = "test"
                split_rows.append(it)
        final_rows = split_rows

    # 중복 제거(동일 dataset+id+start+end+target)
    seen = set()
    uniq_rows = []
    for r in final_rows:
        key = (r["source_dataset"], r["url_or_id"], r["start_s"], r["end_s"], r["target_label"])
        if key in seen:
            continue
        seen.add(key)
        uniq_rows.append(r)

    # URL 형태로 변환(선호 시)
    def id_to_url(r):
        if r["source_dataset"] in ("AudioSet", "VGGSound"):
            vid = r["url_or_id"].strip()
            if not vid.startswith("http"):
                r["url_or_id"] = f"https://www.youtube.com/watch?v={vid}"
        return r

    if args.make_youtube_url:
        uniq_rows = [id_to_url(dict(r)) for r in uniq_rows]

    # 저장
    out_cols = ["target_label","source_dataset","source_label","url_or_id","start_s","end_s","split","notes"]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        for r in uniq_rows:
            w.writerow({k: r.get(k, "") for k in out_cols})

    # 요약
    tally = defaultdict(int)
    for r in uniq_rows:
        tally[r["target_label"]] += 1

    print(f"[DONE] Wrote: {args.out_csv}  (rows={len(uniq_rows)})")
    for tgt in TARGET_LABELS:
        print(f"  - {tgt:12s}: {tally.get(tgt,0)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audioset_csv", type=str, default="", help="AudioSet metadata CSV path")
    ap.add_argument("--vgg_csv", type=str, default="", help="VGGSound metadata CSV path")
    ap.add_argument("--out_csv", type=str, default="adl10_combined.csv", help="Output CSV")
    ap.add_argument("--per_class_limit", type=int, default=300, help="Max rows per target class (0=unlimited)")
    ap.add_argument("--split_ratio", type=str, default="", help="Optional split ratio '8,1,1' for train,val,test")
    ap.add_argument("--make_youtube_url", action="store_true", help="If set, convert ids to full https URLs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(args)

if __name__ == "__main__":
    main()
```

---

### 사용 팁

1. **라벨 매핑 손보기**

* `LABEL_MAP` 사전에 원하는 별칭을 마음껏 추가/수정하면 매칭 폭이 넓어져요.
* 예: “page turning”, “newspaper” 등을 `paper_rustle`에 더 붙이기.

2. **클래스별 개수 조절**

* `--per_class_limit 300`처럼 상한선을 두면 클래스 불균형을 완화하면서도 과도한 다운로드를 예방.

3. **데이터 분할(train/val/test)**

* `--split_ratio 8,1,1`을 주면 타겟 라벨별로 균형 있게 나눠 줍니다.
* 추후에 수동으로 교차검증 분할을 바꿔도 좋아요.

4. **YouTube URL로 변환**

* `--make_youtube_url` 옵션을 쓰면 `url_or_id`가 바로 `https://www.youtube.com/watch?v=...` 형태가 됩니다.
* 이후 내가 준 `yt-dlp` 스크립트에 바로 넣어 다운로드/구간 추출 가능.

필요하면 **AudioSet 메타데이터 샘플 파일 포맷** 맞춤 어댑터(라벨이 ID 코드 `/m/...`로만 있는 버전→사람 라벨로 치환)도 추가해서 바로 쓸 수 있게 손봐줄게.
