# Unicorn EEG Plotter

Unicorn Hybrid Black에서 들어오는 LSL 신호를 Windows에서 확인하고 기록하는 Python 플로터입니다. EEG 8채널의 파형, FFT, 밴드 파워와 스펙트로그램을 표시하며, Class1~Class4에 저장한 녹음의 특징을 비교합니다.

## 실행

Windows x64와 Python 3.9~3.12를 사용합니다. Windows의 Python 3.9에서 실행을 확인했습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\app\unicorn_eeg_plotter.py
```

Unicorn Suite의 **DevTools → Unicorn LSL**에서 장치를 연결합니다. **send all signals in one stream**을 선택하고 **Start**를 누릅니다. 플로터의 **LSL 스트림**에 Unicorn LSL 창에 표시된 이름을 입력한 뒤 **연결**을 누릅니다. 실행할 때 `--stream "스트림 이름"`으로 지정할 수도 있습니다. [Unicorn LSL 매뉴얼](https://github.com/unicorn-bi/Unicorn-Network-Interfaces-Hybrid-Black/blob/main/LSL/unicorn-lsl-interface.md)

## 기록과 분석

1. 클래스와 **공통 녹음 시간**을 선택합니다. 기본값은 60초이고, 0을 입력하면 수동으로 종료할 수 있습니다.
2. **기록 시작**을 누릅니다. 시간이 지나면 앱이 기록을 종료하고 CSV 저장 위치를 묻습니다. 기록 중 파형은 계속 갱신됩니다.
3. **클래스 비교 → 기록 목록**에서 저장한 파일을 선택해 원본 파형을 보거나 분석에 포함합니다. **특징 비교**에서 클래스별 밴드 파워와 차이를 확인합니다.

CSV는 녹음 블록마다 하나씩 생성됩니다. 한 스트림으로 받은 EEG 8채널과 보조 신호를 시간 열과 함께 기록하며, 클래스를 지정한 블록에는 `condition` 열이 추가됩니다. 클래스 분석은 250 Hz 입력의 공통 4초 구간에서 계산합니다. 녹음 시작 후 첫 4초는 분석에서 제외합니다.

## EEG Lab에서 실험과 디코딩

[EEG Lab](eeg_lab/eeg_decoder.py)은 전체화면 과제 진행, EEG 수집, 구간별 저장과 shrinkage LDA 분석을 제공합니다. Windows x64에서 저장소 루트의 다음 명령으로 빌드한 뒤 `eeg_lab/dist/EEGDecoder-win-x64.exe`를 실행합니다.

```powershell
py -3.12 -m venv .\eeg_lab\.venv
.\eeg_lab\.venv\Scripts\python.exe .\eeg_lab\build_windows.py --install-dependencies
```

- **Unicorn LSL**을 먼저 시작하세요. 플로터와 EEG Lab에서 같은 스트림 이름을 선택하면 한 장비에서 나오는 신호를 두 프로그램이 함께 사용할 수 있습니다. EEG Lab에서는 **Run experiment → EEG source → Unicorn LSL**을 선택합니다.
- 헤드셋 없이 진행해 보려면 **Synthetic rehearsal**을 선택하세요. 기본 3-back 외에 단일 영상, 블록별 영상, 사용자 지정 과제를 실행할 수 있습니다.
- **Custom task → Save timeline template**로 만든 CSV에서 `condition`, `cue`, `start_s`, `end_s`를 편집하세요. 서로 다른 조건 두 개, 학습 블록 두 개 이상, 평가 블록 한 개를 지정할 수 있습니다. `split`으로 `train`과 `test`를 지정하고, 필요하면 `trim_start_s`, `trim_end_s`를 조정하세요.
- 실험을 마치면 **Analyze session**에서 `eeg.csv`와 `segments.csv`를 열어 분석합니다. `events.csv`에는 자극과 응답 기록이, `windows.csv`에는 분할 결과와 품질 정보가 저장됩니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app/unicorn_eeg_plotter.py` | 플로터, 녹음, 파형 미리보기 |
| `app/unicorn_workload.py` | 신호 품질 검사, 특징 추출, 클래스 비교와 기록 목록 |
| `app/unicorn_lsl_reader.py` | 터미널에서 LSL 수신 확인 |
| `eeg_lab/` | 실험 실행, 이진 EEG 디코더와 Windows 빌드 |

Git은 소스, 실행 안내, 의존성 목록을 관리합니다. CSV 기록, `work/`의 로컬 기록 목록, 가상환경은 `.gitignore`에 포함되어 있습니다.
