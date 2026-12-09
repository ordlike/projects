# Rest와 세 가지 과제의 EEG 분류

한 세션에서 8채널 EEG를 250 Hz로 17분 52초 기록했다. 네 조건은 Rest, 2-back, 행렬식 암산, 정답 음성 조건이다. 조건을 한 번씩 포함하는 블록이 네 개다. 1–2번 블록은 교차검증 및 학습, 3–4번 블록은 최종 평가에 사용했다.

## 결과

프로토콜의 4초 창에서 동일한 품질 기준으로 스펙트럼 모델을 비교했다. 1–2번 블록을 번갈아 빼고 얻은 균형 정확도의 평균으로 모델을 골랐다. 균형 정확도는 각 조건의 재현율을 동일 비중으로 평균한 값이다.

| Rest 대비 | 선택 모델 | 평가 균형 정확도 | 맞힌 창 | 블록 3 / 4 |
|---|---|---:|---:|---:|
| 2-back | 상대 대역 파워 RBF SVM | 75.0% | 12/16 | 87.5% / 62.5% |
| 행렬식 암산 | 전두 세타·후두 알파 축소 LDA | 71.4% | 10/14 | 66.7% / 70.8% |
| 정답 음성 조건 | 절대 대역 파워 축소 LDA | 67.0% | 10/15 | 75.0% / 58.3% |

행렬식 두 조건은 실제 문제 제시부터 선택지와 음성이 나오기 전까지의 4초를 분석했다. 정답 음성 조건의 점수는 음성을 기다리는 동안의 분류 결과다.

## 결과가 달라지는 조건

- 2-back의 4초 창을 조건 전반으로 넓힌 분석에는 평가 창이 53개 남았다. 그 분석의 학습 블록에서 선택한 로지스틱 모델은 평가 균형 정확도 55.1%였다. 앞선 측정에서 사용한 Fz 세타·PO8 알파 LDA를 고정해 평가하면 66.1%였다. 원신호 진폭과 60 Hz 파워만 사용한 잡음 지표 대조는 61.7%였다.
- 공분산 계열도 비교했다. 필터뱅크 CSP + 로지스틱의 Rest–2-back 균형 정확도는 75.0%였고 평가 창은 11개였다. Rest–정답 음성의 접공간 공분산 모델은 73.3%였으나, 해당 모델의 품질 기준에서 4번 블록의 Rest 창이 모두 제외됐다. 채널과 창 선택이 다른 계열의 점수는 각각의 품질 통과 수와 함께 해석한다.
- 8–56초 구간을 비중첩 4초 창으로 나눈 탐색에서 학습 블록으로 선택한 모델들의 평가 점수는 78.7%, 84.5%, 55.6%였다. 결정 점수를 최대 3개씩 평균한 12초 구간 점수는 80.4%, 87.5%, 71.4%였다. 이 분석에는 화면, 선택지, 음성 노출도 포함되며, 4번 블록에서는 Rest 창 12개 중 2개만 남았다.

이번 점수는 한 사람의 한 세션에서 얻었다. 시간 구간과 채널 품질에 따른 변화 폭이 크다. 후속 검증에서는 분석 구간과 모델을 미리 고정하고 별도의 재착용 세션을 통째로 평가에 사용한다.

## 신호 품질과 파일 구성

267,887개 샘플 중 363개에 장치 품질 플래그가 있었고, 카운터는 연속적이었다. 60 Hz 잡음이 뚜렷했다. 고유 프로토콜 창 80개에서 기존 8채널 원신호 200 µV 기준으로는 0개, 1–30 Hz 필터 후 동일 기준으로는 50개가 통과했다. 스펙트럼 비교에서는 1–30 Hz와 60 Hz 노치를 인과적으로 적용하고, 0.5–200 µV 범위를 만족하는 채널이 6개 이상인 창을 유지했다. 빠진 채널 특징은 훈련 자료의 중앙값으로 채웠다.

원본 세션의 `eeg.csv`는 EEG와 샘플 번호, 장치 플래그를 담는다. `segments.csv`는 조건 시작·종료와 학습·평가 구분, `windows_manifest.csv`는 계획 창과 절차상 품질 정보, `events.csv`는 자극·음성 시각을 담는다. `session.json`에는 수집 설정이 있다. 참가자 영상, 과제 화면, 합본 영상, 음성 파일은 세션 미디어다.

분석 코드를 이 폴더에서 읽을 수 있다. 공유 ZIP에는 `summary.json` 집계 수치와 `comparison.png` 그래프가 포함된다.

공유 ZIP의 `session/` 폴더에는 EEG 원본과 조건 구간, 창 목록이 원본 바이트 그대로 들어 있다. 이벤트와 설정은 분석 재현에 사용하는 열과 항목을 담은 사본이다. EEG 원본의 샘플 시각도 포함되어 있다.

## 재현

Python 환경에서 NumPy, SciPy, scikit-learn을 사용한다. 명령의 `SESSION_FOLDER`를 세션 경로로 바꾼다. 결과 JSON은 실행 폴더에 저장된다.

```text
python benchmark_preanswer.py SESSION_FOLDER short_results.json
python benchmark_preanswer.py SESSION_FOLDER dense_2back.json --dense-2back
python benchmark_spatial.py SESSION_FOLDER spatial_results.json
python benchmark_sustained.py SESSION_FOLDER --output sustained_results.json
```

## C–D 전용 분석

C와 D에서 행렬을 보는 동안의 EEG로 조건을 분류한다. `windows_manifest.csv`와 `events.csv`의 표본 번호를 사용해 선지와 음성 전에 끝나는 창만 사용한다. 0.5–30 Hz 대역통과와 60 Hz 노치를 인과적으로 적용한다. 장치 품질 플래그가 있거나 평평한 채널이 들어 있는 창은 제외하고, 진폭 상한은 해제했다. 표준화와 Shrinkage LDA는 각 학습 분할에서 적합한다.

| 모델 이름 | 특징 | 블록 1–2 교차검증 균형 정확도 | 블록 3–4 정확도 | 블록 3–4 균형 정확도 |
|---|---|---:|---:|---:|
| **0–2 s CAR relative-power LDA** | 8채널 공통 평균 참조, 0.5초 Welch, 1–30 Hz 전체 파워 대비 theta·alpha | 87.5% | 13/15 (86.7%) | 87.5% |
| **2–4 s Fz/PO8 band-power LDA** | Fz·PO8, 1초 Welch, 1–4·4–8·8–12·12–18·18–30 Hz 절대 파워 | 56.3% | 14/15 (93.3%) | 93.8% |

두 모델 모두 Hamming 창과 50% 중첩을 사용하고 파워를 로그 변환한다. 0–2초 모델은 각 창 길이의 후보를 학습 블록에서 고른 뒤 평가 블록을 비교하는 과정에서 발견했다. Fz·PO8 모델은 평가 블록의 점수를 직접 비교해 고른 탐색 조합이다. 두 점수의 재현성은 새 세션에서 설정을 고정해 평가한다.

두 모델을 함께 실행하거나, 새 세션에서 특정 조합을 고정해 실행할 수 있다.

```text
python benchmark_cd_preanswer.py SESSION_FOLDER cd_results.json
python benchmark_cd_preanswer.py SESSION_FOLDER cd_early.json --model early-car-relative-power-lda
python benchmark_cd_preanswer.py SESSION_FOLDER cd_late.json --model late-fz-po8-band-power-lda
```

분류 방법 문헌 · [EEG 블록 단위 검증](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346713/) · [공분산 기반 EEG 분류](https://pubmed.ncbi.nlm.nih.gov/22010143/)
