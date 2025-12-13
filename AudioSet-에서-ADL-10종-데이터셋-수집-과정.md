
### 1. ADL 10종 클래스 정의

AudioSet에서 추출하고자 하는 **일상 생활 활동(ADL)** $10$가지 클래스는 다음과 같다. 이들은 이전에 사용된 MID 코드에 대응된다.

1.  "tv\_watch" (TV 시청 소리)
2.  "paper\_rustle" (종이 부스럭거리는 소리)
3.  "clothes" (옷 입는 소리 또는 옷감 마찰 소리)
4.  "cooking\_fry" (요리 중 튀기는 소리)
5.  "dishwash" (설거지 소리)
6.  "eating" (음식 섭취 소리)
7.  "exercise" (운동 소리)
8.  "face\_wash" (세수 소리)
9.  "smartphone" (스마트폰 사용 소리)
10. "vacuum" (진공청소기 소리)

---

### 2. 단계: `adl10_combined.csv` 생성 (필터링 및 목록 확보)

이 단계는 AudioSet의 대규모 메타데이터 파일(`*.csv`)에서 위 $10$가지 클래스에 해당하는 YouTube 클립 정보만 필터링하여 최종 목록 파일인 `adl10_combined.csv`를 만드는 과정이다.

| # | 작업 내용 | 사용 스크립트/명령어 | 설명 |
| :--- | :--- | :--- | :--- |
| **2.1** | **필터링 스크립트 실행** | `python build_adl10_from_audioset_vggsound.py \
    --audioset_balanced_csv balanced_train_segments.csv \
    --audioset_unbalanced_csv unbalanced_train_segments.csv \
    --audioset_eval_csv eval_segments.csv \
    --out_csv adl10_combined.csv \
    --per_class_limit 300 \
    --split_ratio 8,1,1 \
    --make_youtube_url` | AudioSet CSV 파일을 읽어 ADL 10종 클래스에 해당하는 YouTube ID, 시작/종료 시간, 레이블, 분할 정보(Train/Val/Test)를 추출한다. |
| **2.2** | **결과 확인** | 출력 메시지 확인 | 총 $2,700$개의 행 (클래스당 최대 $300$개)이 포함된 `adl10_combined.csv` 파일이 생성된다. (`clothes` 클래스는 데이터 부족으로 $0$개가 나올 수 있다.) |

---

### 3. 단계: 데이터 다운로드 및 전처리 (최종 WAV 확보)

이 단계는 $2,700$개 클립 정보가 담긴 `adl10_combined.csv`를 기반으로, 실제 YouTube에서 오디오를 다운로드하고 AST 학습 사양에 맞게 $16\text{kHz}$ WAV 파일로 변환하는 과정이다.

| # | 작업 내용 | 사용 스크립트/명령어 | 전처리 사양 |
| :--- | :--- | :--- | :--- |
| **3.1** | **필수 환경 확인** | `ffmpeg -version` 확인 | FFmpeg이 **PATH에 등록**되어 있어야 스크립트가 `FFmpeg` 명령을 호출할 수 있다. |
| **3.2** | **다운로드 실행** | `python download_and_preprocess_adl10.py \
    --csv_file adl10_combined.csv` | `yt-dlp`를 사용하여 오디오를 다운로드하고, `FFmpeg`을 호출하여 전처리한다. |
| **3.3** | **전처리 상세** | 스크립트 내부 처리 | 오디오는 **$16\text{kHz}$ 샘플링 레이트**, **모노 채널**, **$10$초 길이**의 WAV 파일로 변환된다. |
| **3.4** | **결과 폴더 확인** | `adl10_data` 폴더 확인 | 최종 파일은 **`adl10_data/train/클래스명`**, **`adl10_data/val/클래스명`**, **`adl10_data/test/클래스명`** 구조로 저장된다. (다운로드 오류 클립은 제외된다.) |

---

### 4. 단계: 최종 학습용 메타데이터 준비

다운로드가 완료된 후, 실제 디스크에 존재하는 WAV 파일들만을 대상으로 AST 학습에 필요한 최종 **메타 CSV 파일**을 생성해야 한다. 이 파일에는 WAV 파일 경로와 레이블 정보만 포함되어야 한다.

| # | 작업 내용 | 사용 스크립트/명령어 | 목적 |
| :--- | :--- | :--- | :--- |
| **4.1** | **최종 목록 생성** | 별도의 스크립트 작성 필요. (예: `create_final_manifest.py`) | 디스크 상의 `adl10_data` 폴더를 탐색하여 존재하는 모든 `.wav` 파일의 경로와 그 상위 폴더 이름(레이블)을 추출한다. |
| **4.2** | **학습 파일 생성** | 결과 출력 | 최종 학습용 파일인 **`final_adl10_manifest.csv`** (또는 유사한 이름)가 생성된다. 이 파일이 **AST 학습 루틴의 입력**으로 사용된다. |

이 단계까지 완료하면 AST 모델 학습에 필요한 데이터셋 수집 및 정리가 모두 끝난다.