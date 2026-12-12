# Unicorn EEG Lab

Unicorn Hybrid Black의 EEG 파형과 스펙트럼을 확인하고, 과제를 실행하면서 기록한 세션을 디코딩합니다. 한 창에서 **Live EEG**, **Run experiment**, **Decoding**을 사용할 수 있습니다.

## Windows 실행 파일 빌드

Windows x64에서 **64비트 Python 3.12**를 설치하고, 이 README가 있는 저장소 루트에서 PowerShell을 엽니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe .\eeg_lab\build_windows.py --install-dependencies
```

빌드가 끝나면 `eeg_lab/dist/EEGDecoder-win-x64.exe`가 생성됩니다. PowerShell에서 다음 명령으로 실행하거나 탐색기에서 파일을 더블 클릭합니다.

```powershell
.\eeg_lab\dist\EEGDecoder-win-x64.exe
```

같은 가상환경에서 다시 빌드할 때는 `--install-dependencies`를 생략할 수 있습니다. 실행 확인은 **Decoding → Load demo → Run final evaluation** 순서로 진행합니다. **LDA weights** 탭에서 채널별 Theta·Alpha 계수, bias, 혼동행렬을 확인할 수 있습니다. [빌드 스크립트](eeg_lab/build_windows.py)

## 소스에서 실행

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app
```

앱을 실행할 때 `--stream "스트림 이름"`으로 Live EEG의 초기 스트림 이름을 지정할 수 있습니다.

## 실험과 디코딩

**Run experiment → Reset defaults**를 누르면 현재 과제의 EEG 창 길이, 타이밍, 난이도, 응답, 리허설 및 카메라 녹화 설정이 기본값으로 돌아가고 타임라인이 갱신됩니다. 과제 선택, 참가자 정보, 연결 장치, 저장 위치와 선택한 영상·CSV·음성 파일은 유지됩니다.

### 헤드셋 연결과 연속 측정

1. Unicorn Suite에서 **DevTools → Unicorn LSL**을 엽니다. 헤드셋을 선택하고 **Open**을 누른 뒤 **send all signals in one stream**을 선택하고 **Start**를 눌러 17채널, 250 Hz 스트림을 송출합니다. Streamname을 비워두면 이름은 `Unicorn`입니다. [Unicorn LSL 매뉴얼](https://github.com/unicorn-bi/Unicorn-Network-Interfaces-Hybrid-Black/blob/main/LSL/unicorn-lsl-interface.md)
2. 앱의 **Live EEG** 탭에서 같은 이름으로 연결합니다. EEG 8채널의 파형이 모두 갱신되는지 확인하고, 평평하거나 큰 잡음이 반복되는 채널은 전극 접촉을 점검합니다. 측정이 끝날 때까지 Unicorn LSL의 송출을 유지합니다.
3. **Run experiment**에서 **Task source → Interactive 3-back**, **EEG source → Current Unicorn LSL connection**을 선택합니다. **Participant code**와 **Output folder**를 입력하고 **EEG window length**는 기본 4초로 둡니다. 시작 전 영상 자리표시자를 건너뛰려면 **Intro placeholder (s)**에 `0`을 입력합니다.
4. **Start experiment**를 누르면 유효한 EEG 샘플을 받은 뒤 전체 화면 과제와 기록이 시작됩니다. **Rest**에서는 눈을 뜨고 중앙 십자를 봅니다. **3-back**에서는 처음 세 숫자를 보고, 네 번째부터 세 칸 전 숫자와 같은지 머릿속으로 판단합니다. 버튼 응답이 필요한 경우 실험 전에 **Participant response → O/X keys**를 선택합니다. 기본 설정으로 지시문과 연습부터 본 측정까지 약 14분입니다. 중간에 중단하려면 실험자가 `Esc`를 누릅니다. 앱은 그때까지 받은 데이터를 저장합니다.

한 번의 실행에서 블록 1~4는 Rest와 3-back을 각각 60초씩 기록합니다. 블록 5는 조건별 30초 구간 4개씩을 무작위 순서로 기록합니다. 기본 4초 창 기준으로 품질 제외 전 학습용 96개, 최종 평가용 32개가 생성됩니다.

### 측정 후 디코딩

1. 저장이 완료되면 **Analyze session**을 누릅니다. **Decoding** 탭에서 블록 1~4의 블록 단위 교차검증이 자동으로 계산됩니다.
2. **Analysis settings**를 확인하고 **Run final evaluation**을 누릅니다. 앱이 블록 1~4 전체로 다시 학습하고 블록 5에서 평가합니다. **Predictions** 탭에서 구간별 예측을, **LDA weights** 탭에서 계수, bias와 혼동행렬을 확인합니다.
3. 나중에 다시 분석하려면 **Decoding → Open EEG CSV**에서 같은 세션 폴더의 `eeg.csv`와 `segments.csv`를 차례로 엽니다. 측정에 다른 창 길이를 사용했다면 **Analysis settings → Window length**도 맞춥니다.

실험 도중 실험자가 `Esc`를 누르면 그때까지 받은 샘플과 종료된 시점까지의 조건 구간을 저장합니다. 완료 화면에 제시된 과제 trial 수, 별도의 연습 trial 수, 저장한 EEG window 수와 샘플 수가 표시됩니다. 영상에서 자극 CSV를 사용하면 해당 자극의 trial 수도 집계됩니다. EEG를 받은 세션은 **Analyze session → Full recording**에서 전체 파형을 확인할 수 있습니다. 모은 학습 블록과 평가 구간에 따라 교차검증과 최종 평가 가능 여부가 표시됩니다.

**Signal & PSD**에서는 선택한 구간과 채널의 스펙트럼을 **Filtered PSD**와 **Raw PSD**로 볼 수 있습니다. **Notch**를 `0`으로 설정하면 노치 필터가 꺼집니다.

### 4조건 실험

1. **Run experiment → Task source → Four-condition (A/B/C/D)**를 선택합니다. A는 가운데 점을 보는 휴식, B는 숫자 2-back, C는 행렬식 암산, D는 같은 형식의 행렬을 보며 음성 정답을 기다리는 과제입니다. **Number keys**에서는 B가 같으면 `1`, 다르면 `0`을 누릅니다. C와 D는 선지가 나온 뒤 `1` 또는 `2`를 누릅니다.
2. **EEG window length**(기본 4초), **Matrix trial length**(기본 15초), **Viewing distance**, **Random seed**를 확인합니다. **Participant number**가 홀수면 문제 세트 X를 C에, Y를 D에 배정하며 짝수면 배정이 반대입니다. **Matrix difficulty**는 파일럿에서 결정해 본 실험에서 동일하게 사용합니다. 카메라는 기본으로 켜져 있고 앱은 EEG, 카메라, 음성 출력 준비가 끝난 뒤 전체 화면을 엽니다.
3. D의 기본 **Answer cue**는 **Option number (one / two)**입니다. 선지가 나타나면 음성이 1번 또는 2번을 알려줍니다. **Answer value (Korean)**를 선택하면 한국어로 행렬식 값을 읽습니다. **Answer WAV folder**로 음성을 바꾸려면 16-bit PCM WAV를 선택한 방식에 맞게 준비합니다. 선지 번호는 `option_1.wav`, `option_2.wav`를 사용하고, 행렬식 값은 `det_+367.wav`, `det_-367.wav`처럼 저장합니다. 앱은 필요한 파일을 시작 전에 확인합니다. 헤드셋 없이 점검하려면 **Synthetic rehearsal**을 선택하고 사용 가능한 스피커나 이어폰을 기본 오디오 출력으로 지정하세요.
4. **Participant response**의 기본값은 **Number keys**입니다. **Mental only**를 선택하면 키를 누르지 않고 답을 속으로 판단합니다. D의 음성은 두 방식에서 재생되며, 시행과 정답은 `events.csv`에 저장됩니다.
5. 장치 준비가 끝나면 바로 블록 1의 첫 조건 안내를 띄웁니다. 참가자의 정답률과 상관없이 블록 1–4의 EEG를 수집합니다. 한 블록에는 60초짜리 A·B·C·D 구간이 하나씩 들어가며, 전체 일정은 **17분 49초**입니다.
6. **Analyze session**에서 **C–D**, **A–B**, **A–C**를 선택합니다. C–D는 선지와 음성 전에 해당하는 창을 비교합니다. 블록 1–2에서 교차검증하고 3–4에서 최종 평가합니다. 처음 **Run final evaluation**을 누르면 세션 설정이 확정됩니다. 최종 평가에는 선택한 두 조건의 각 평가 구간에 최소 한 창이 필요합니다. 전체 일정 배정 검정은 평가 구간 8개 모두에 유효 창이 있을 때 12가지 배정을 비교하며, p값의 최솟값은 1/12입니다. 기존 8블록 세션은 저장된 일정대로 읽어 블록 1–4로 학습하고 5–8에서 평가합니다.

4조건 세션은 `windows_manifest.csv`에 계획한 창, EEG 샘플 범위와 기록 단계의 제외 사유를 남깁니다. **Number keys**를 사용한 세션은 조건별 응답 결과를 `behavior_summary.csv`에 저장합니다. 평가 단계에서는 `decoding_C-D.json` 같은 보고서에 분석 설정, 창별 예측, 제외 사유, 표준화 값과 LDA 계수가 저장됩니다. 나중에 다시 분석할 때는 `session.json`과 `windows_manifest.csv`가 있는 같은 폴더에서 `eeg.csv`와 `segments.csv`를 엽니다.

4조건 분석에서는 분석 창 이전과 현재의 EEG만 사용하는 인과 필터를 적용합니다. 화면 시각은 앱의 제시 기록을, 음성 시각은 출력 스트림의 추정값을 사용합니다. 본 실험 전 실제 화면과 스피커에서 제시 지연과 음성 가청성을 확인하세요.

D가 포함된 합성 리허설은 1배속으로 진행하고, 선지가 나타날 때 기본 오디오 출력으로 정답을 읽습니다. **Visualize answer**를 켜면 읽은 번호 또는 값이 화면에 함께 표시됩니다. 앱은 오디오 출력이 준비된 뒤 시작합니다. 내장 영어 음성은 Piper의 미국 영어 모델로 두 단어를 각각 합성해 넣었습니다. [Piper 음성 모델](https://huggingface.co/rhasspy/piper-voices/tree/217ddc7/en/en_US/ljspeech/medium)

### 한 조건만 측정하기

**Run experiment → Task source**에서 **A · Rest**, **B · 2-back**, **C · Determinant**, **D · Listen and select**를 각각 선택할 수 있습니다. A와 B는 **Recording duration**을, C와 D는 **Matrix trial length**와 **Matrix trials**를 사용합니다. 기본값은 조건당 60초이며 시작 안내 화면 4초가 추가됩니다. B는 `0/1`, C와 D는 선지가 나타난 뒤 `1/2`로 응답합니다. D는 위와 같은 **Answer cue**를 사용합니다.

단독 세션도 EEG, 이벤트, 창 목록과 `review.mp4`를 저장합니다. B·C·D는 응답 요약도 저장합니다. **Analyze session**에서 전체 파형과 PSD를 볼 수 있습니다. 비교 결과가 필요할 때는 **Four-condition (A/B/C/D)** 또는 **B · Interactive 2-back with Rest**를 선택합니다.

### 세션 폴더

| 파일 | 내용 |
|---|---|
| `eeg.csv` | 연속 EEG 원신호와 샘플 시각, 유효성 표시 |
| `segments.csv` | 조건별 시작·종료 시각과 학습·평가 구분 |
| `events.csv` | 자극 시각과 정답. 버튼 응답을 켠 세션에서는 참가자 응답과 반응시간도 기록 |
| `windows.csv`, `windows/` | 분할한 EEG 파일과 구간별 기본 품질 정보 |
| `session.json` | 참가자 코드, 설정, 난수 시드와 완료 여부 |

### 피험자 카메라와 동기화 영상

1. 피험자 얼굴과 움직임도 기록하려면 **Run experiment**에서 **Record participant camera**를 켭니다. **Camera 0**이 기본값입니다. 여러 카메라가 연결돼 있으면 카메라 번호를 고릅니다.
2. **Task source**, **EEG source**와 **Output folder**를 선택하고 **Start experiment**를 누릅니다. 앱은 EEG와 선택한 카메라에서 프레임을 받은 뒤 과제를 시작합니다. 카메라를 사용하는 리허설은 실제 시간인 1배속으로 진행합니다.
3. 측정 후 합본 생성이 끝나면 **Open session folder**를 누릅니다. `review.mp4`에는 왼쪽에 과제 화면, 아래에 8채널 원시 EEG의 최근 4초, 상단에 경과시간과 조건을 표시합니다. 오른쪽은 카메라를 켜면 피험자 영상, 끄면 검은 화면입니다.

합본 생성 중 **Close / Stop**을 누르면 생성을 중단하고 세션 파일 저장이 끝난 뒤 실험 창을 닫습니다. 같은 세션 폴더의 EEG와 원본 영상은 계속 사용할 수 있습니다. 디코딩은 **Decoding → Open EEG CSV**에서 `eeg.csv`와 `segments.csv`를 차례로 열어 진행합니다.

| 파일 | 내용 |
|---|---|
| `participant.mp4` | 덧씌우기 없이 저장한 피험자 카메라 영상 |
| `task_screen.mp4` | 앱에서 제시한 과제 영상 또는 지시문·자극 화면 |
| `*_frames.csv` | 영상별 프레임 번호, PC 기록 시각, 영상 내 위치 |
| `review.mp4` | 실험 시작을 0초로 두고 두 영상과 8채널 EEG를 맞춘 영상 |

4조건 실험의 정답 음성은 `task_audio.wav`와 `review.mp4`에 저장됩니다. 카메라와 과제 화면 원본은 영상 트랙으로 저장합니다. 동기화는 EEG 샘플의 시각과 앱에서 기록한 카메라 수신·과제 표시 시각을 사용합니다. 카메라 처리 지연은 장비마다 다를 수 있습니다. 녹화나 합본 생성 중 오류가 발생하면 완료 화면과 `session.json`에서 상태를 확인할 수 있습니다.

합본의 EEG 그래프는 채널마다 중앙값을 기준선으로 삼고, 세션 내내 같은 µV 눈금을 사용합니다. 품질 표시가 붙은 샘플은 주황색으로 보입니다. EEG 시각을 과제 시간축에 맞출 수 없어 샘플 번호로 추정한 경우, 영상에 **Estimated timing**이 표시됩니다.

### 리허설과 다른 과제

- **B · Interactive 2-back with Rest**는 휴식과 기존 숫자 2-back을 번갈아 실행합니다. 처음 두 숫자를 본 뒤 두 칸 전 숫자와 같은지 판단합니다. **Participant response**의 기본값은 **Mental only**이고, **O/X keys**를 선택하면 일치할 때 `O`, 다를 때 `X`로 응답을 기록할 수 있습니다.
- **2-digit multiplication**, **3-digit multiplication**, **3-digit addition**에서는 참가자가 문제를 머릿속으로 풉니다. 설정한 시간이 지나면 다음 문제로 자동 진행됩니다. `events.csv`에 제시한 문제와 정답, 제시 시각이 기록됩니다.
- 앱에서 직접 제시하는 과제는 **Protocol timing**에서 준비·연습·블록 사이 휴식, 학습 블록 수와 평가 조건 쌍 수, 조건별 길이와 EEG 앞뒤 제외 시간, 숫자·십자 또는 곱셈 문제의 표시 시간을 조정할 수 있습니다. **Timeline preview**에서 구간별 시작·종료 시각과 화면 내용을 확인합니다.
- **Random seed**에 `0`부터 `4294967295`까지의 정수를 입력하면 같은 과제와 설정으로 숫자·문제 및 평가 순서를 다시 생성할 수 있습니다. 비워두면 시작할 때 뽑은 seed를 `session.json`에 저장합니다. Seed가 비어 있을 때 미리보기는 평가 순서의 예시를 보여줍니다.
- **Direct Unicorn**을 선택하면 실험 창에서 장비에 직접 연결할 수 있습니다.
- 헤드셋 없이 진행해 보려면 **Synthetic rehearsal**을 선택하세요. **Rehearsal speed**의 기본값은 **1×**이며, 빠르게 점검할 때는 **2×**, **5×**, **10×**를 선택할 수 있습니다. D 음성이나 영상 파일을 재생하는 리허설은 1×로 진행합니다.
- **Custom task → Save timeline template**로 만든 CSV에서 `condition`, `cue`, `start_s`, `end_s`를 편집하세요. 서로 다른 조건 두 개, 학습 블록 두 개 이상, 평가 블록 한 개를 지정할 수 있습니다. `split`으로 `train`과 `test`를 지정하고, 필요하면 `trim_start_s`, `trim_end_s`를 조정하세요.

## Live EEG에서 수동 기록

1. 클래스와 **공통 녹음 시간**을 선택합니다. 기본값은 60초이고, 0을 입력하면 수동으로 종료할 수 있습니다.
2. **기록 시작**을 누릅니다. 시간이 지나면 앱이 기록을 종료하고 CSV 저장 위치를 묻습니다. 기록 중 파형은 계속 갱신됩니다.
3. **클래스 비교 → 기록 목록**에서 저장한 파일을 선택해 원본 파형을 보거나 분석에 포함합니다. **특징 비교**에서 클래스별 밴드 파워와 차이를 확인합니다.

CSV는 녹음 블록마다 하나씩 생성됩니다. 한 스트림으로 받은 EEG 8채널과 보조 신호를 시간 열과 함께 기록하며, 클래스를 지정한 블록에는 `condition` 열이 추가됩니다. 클래스 분석은 250 Hz 입력의 공통 4초 구간에서 계산합니다. 녹음 시작 후 첫 4초는 분석에서 제외합니다.

## 시각화 데모

`demo/`는 앱과 별개로 동작하는 웹 페이지입니다. 2026-12-09 기록 4번 블록에서 참가자가 행렬식을 직접 푸는 구간(C)과 음성 정답을 듣고 고르는 구간(D)을 재생합니다. 그리고 C/D 분류 후보가 문제마다 낸 판정으로 나루토 중급닌자 1차 필기시험 형식의 "컨닝 적발" 장면을 보여줍니다. 영상, EEG, 판정은 실제 기록과 모델 출력이고 적발 연출만 꾸민 것입니다.

1. 참가자 얼굴 영상이 들어 있는 `demo/session/`은 Git에 포함하지 않습니다. 팀에서 공유한 `chunin-demo-session_1211.zip`을 `demo/` 안에 풀어 `demo/session/1209_b4.js`가 생기게 합니다.
2. `demo/index.html`을 더블 클릭해 Chrome 또는 Edge에서 엽니다. 서버나 설치는 필요 없습니다. 세션 파일이 없으면 시작 화면에 생성 방법이 표시됩니다.
3. **Enter**로 시작합니다. **Space**는 C와 D를 바꾸고 바꾼 구간을 처음부터 다시 재생합니다. **S**는 1배속과 2배속을 전환하고, **R**은 처음 화면, **M**은 소리, **F**는 전체 화면입니다.

판정은 문제마다 선지가 나타나기 전 2.2초와 나타난 뒤 2.2초의 Fz·PO7 EEG에서 구한 파워 변화 세 가지를 로지스틱 회귀로 계산합니다(`cd_final_candidate.zip`). 두 날짜의 블록 1–3으로 다시 학습한 모델로 4번 블록을 판정하며, 8문제를 모두 맞혔습니다. 인지부하 없음 판정이 2문제 연속이면 적발 1회, 적발 2회면 실격입니다. 이 블록은 가장 잘 나온 예이므로 발표할 때 전체 평가 결과(균형 정확도 68–83%)를 함께 밝힙니다.

세션 파일을 다시 만들려면 `data/` 폴더에 2026-12-07·12-09 세션 폴더와 12-09 원본 영상 폴더를 두고, 앱의 가상환경으로 다음을 실행합니다. 폴더 이름이 다르면 `--old`, `--session`, `--media`로 경로를 지정합니다.

```powershell
.\.venv\Scripts\python.exe .\demo\tools\build_session.py
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app/unicorn_eeg_plotter.py` | 통합 앱, 실시간 플로터, 녹음, 파형 미리보기 |
| `app/unicorn_workload.py` | 신호 품질 검사, 특징 추출, 클래스 비교와 기록 목록 |
| `app/unicorn_lsl_reader.py` | 터미널에서 LSL 수신 확인 |
| `eeg_lab/` | 실험 실행, 이진 EEG 디코더와 Windows 빌드 |
| `cd_final_candidate.zip` | C/D 분류 후보의 코드, 학습된 모델, 한글 설명서 |
| `DATA_1207.zip`, `DATA_1209.zip` | 파일럿 세션 두 개 (영상 제외) |
| `demo/` | 시각화 데모 웹 페이지. `demo/tools/build_session.py`가 데모 세션 파일을 만듭니다 |

Git은 소스, 실행 안내, 의존성 목록을 관리합니다. 빌드 결과물, 로컬 EEG 데이터와 실험 영상, 세션 폴더, 데모 세션 파일(`demo/session/`), `work/`의 로컬 기록 목록, 가상환경은 `.gitignore`에 포함되어 있습니다.
