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

| 파일 | 내용 |
|---|---|
| `participant.mp4` | 덧씌우기 없이 저장한 피험자 카메라 영상 |
| `task_screen.mp4` | 앱에서 제시한 과제 영상 또는 지시문·자극 화면 |
| `*_frames.csv` | 영상별 프레임 번호, PC 기록 시각, 영상 내 위치 |
| `review.mp4` | 실험 시작을 0초로 두고 두 영상과 8채널 EEG를 맞춘 영상 |

MP4는 영상 전용입니다. 동기화는 EEG 샘플의 시각과 앱에서 기록한 카메라 수신·과제 표시 시각을 사용합니다. 카메라 처리 지연은 장비마다 다를 수 있습니다. 녹화나 합본 생성 중 오류가 발생하면 완료 화면과 `session.json`에서 상태를 확인할 수 있습니다.

합본의 EEG 그래프는 채널마다 중앙값을 기준선으로 삼고, 세션 내내 같은 µV 눈금을 사용합니다. 품질 표시가 붙은 샘플은 주황색으로 보입니다. EEG 시각을 과제 시간축에 맞출 수 없어 샘플 번호로 추정한 경우, 영상에 **Estimated timing**이 표시됩니다.

### 리허설과 다른 과제

- **Interactive 2-back**은 처음 두 숫자를 본 뒤 두 칸 전 숫자와 같은지 판단합니다. **Participant response**의 기본값은 **Mental only**이고, **O/X keys**를 선택하면 일치할 때 `O`, 다를 때 `X`로 응답을 기록할 수 있습니다.
- **2-digit multiplication**, **3-digit multiplication**, **3-digit addition**에서는 참가자가 문제를 머릿속으로 풉니다. 설정한 시간이 지나면 다음 문제로 자동 진행됩니다. `events.csv`에 제시한 문제와 정답, 제시 시각이 기록됩니다.
- 앱에서 직접 제시하는 과제는 **Protocol timing**에서 준비·연습·블록 사이 휴식, 학습 블록 수와 평가 조건 쌍 수, 조건별 길이와 EEG 앞뒤 제외 시간, 숫자·십자 또는 곱셈 문제의 표시 시간을 조정할 수 있습니다. **Timeline preview**에서 구간별 시작·종료 시각과 화면 내용을 확인합니다.
- **Random seed**에 `0`부터 `4294967295`까지의 정수를 입력하면 같은 과제와 설정으로 숫자·문제 및 평가 순서를 다시 생성할 수 있습니다. 비워두면 시작할 때 뽑은 seed를 `session.json`에 저장합니다. Seed가 비어 있을 때 미리보기는 평가 순서의 예시를 보여줍니다.
- **Direct Unicorn**을 선택하면 실험 창에서 장비에 직접 연결할 수 있습니다.
- 헤드셋 없이 진행해 보려면 **Synthetic rehearsal**을 선택하세요. **Rehearsal speed**의 기본값은 실제 실험과 같은 **1×**이며, 영상 파일 없이 빠르게 점검할 때는 **2×**, **5×**, **10×**를 선택할 수 있습니다. 영상 파일은 1×로 재생됩니다.
- **Custom task → Save timeline template**로 만든 CSV에서 `condition`, `cue`, `start_s`, `end_s`를 편집하세요. 서로 다른 조건 두 개, 학습 블록 두 개 이상, 평가 블록 한 개를 지정할 수 있습니다. `split`으로 `train`과 `test`를 지정하고, 필요하면 `trim_start_s`, `trim_end_s`를 조정하세요.

## Live EEG에서 수동 기록

1. 클래스와 **공통 녹음 시간**을 선택합니다. 기본값은 60초이고, 0을 입력하면 수동으로 종료할 수 있습니다.
2. **기록 시작**을 누릅니다. 시간이 지나면 앱이 기록을 종료하고 CSV 저장 위치를 묻습니다. 기록 중 파형은 계속 갱신됩니다.
3. **클래스 비교 → 기록 목록**에서 저장한 파일을 선택해 원본 파형을 보거나 분석에 포함합니다. **특징 비교**에서 클래스별 밴드 파워와 차이를 확인합니다.

CSV는 녹음 블록마다 하나씩 생성됩니다. 한 스트림으로 받은 EEG 8채널과 보조 신호를 시간 열과 함께 기록하며, 클래스를 지정한 블록에는 `condition` 열이 추가됩니다. 클래스 분석은 250 Hz 입력의 공통 4초 구간에서 계산합니다. 녹음 시작 후 첫 4초는 분석에서 제외합니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app/unicorn_eeg_plotter.py` | 통합 앱, 실시간 플로터, 녹음, 파형 미리보기 |
| `app/unicorn_workload.py` | 신호 품질 검사, 특징 추출, 클래스 비교와 기록 목록 |
| `app/unicorn_lsl_reader.py` | 터미널에서 LSL 수신 확인 |
| `eeg_lab/` | 실험 실행, 이진 EEG 디코더와 Windows 빌드 |

Git은 소스, 실행 안내, 의존성 목록을 관리합니다. 빌드 결과물, 로컬 EEG 데이터와 실험 영상, 세션 폴더, `work/`의 로컬 기록 목록, 가상환경은 `.gitignore`에 포함되어 있습니다.
