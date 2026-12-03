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

Unicorn Suite의 **DevTools → Unicorn LSL**에서 장치를 연결합니다. **send all signals in one stream**을 선택하고 **Start**를 누릅니다. 플로터의 **LSL 스트림**에 Unicorn LSL 창에 표시된 이름을 입력한 뒤 **연결**을 누릅니다. 실행할 때 `--stream "스트림 이름"`으로 지정할 수도 있습니다. [Unicorn LSL 매뉴얼](https://github.com/unicorn-bi/Unicorn-Network-Interfaces-Hybrid-Black/blob/main/LSL/unicorn-lsl-interface.md)

## 기록과 분석

1. 클래스와 **공통 녹음 시간**을 선택합니다. 기본값은 60초이고, 0을 입력하면 수동으로 종료할 수 있습니다.
2. **기록 시작**을 누릅니다. 시간이 지나면 앱이 기록을 종료하고 CSV 저장 위치를 묻습니다. 기록 중 파형은 계속 갱신됩니다.
3. **클래스 비교 → 기록 목록**에서 저장한 파일을 선택해 원본 파형을 보거나 분석에 포함합니다. **특징 비교**에서 클래스별 밴드 파워와 차이를 확인합니다.

CSV는 녹음 블록마다 하나씩 생성됩니다. 한 스트림으로 받은 EEG 8채널과 보조 신호를 시간 열과 함께 기록하며, 클래스를 지정한 블록에는 `condition` 열이 추가됩니다. 클래스 분석은 250 Hz 입력의 공통 4초 구간에서 계산합니다. 녹음 시작 후 첫 4초는 분석에서 제외합니다.

## 실험과 디코딩

- **Live EEG**에서 17채널, 250 Hz **Unicorn LSL** 스트림을 연결하세요. **Run experiment → Current Unicorn LSL connection**을 선택하면 실험 기록이 같은 연결의 원본 샘플을 사용합니다. **Direct Unicorn**으로 실험에서 장비를 직접 연결할 수도 있습니다.
- 헤드셋 없이 진행해 보려면 **Synthetic rehearsal**을 선택하세요. **Rehearsal speed**의 기본값은 실제 실험과 같은 **1×**이며, 영상 파일 없이 빠르게 점검할 때는 **2×**, **5×**, **10×**를 선택할 수 있습니다. 영상 파일은 1×로 재생됩니다.
- **Custom task → Save timeline template**로 만든 CSV에서 `condition`, `cue`, `start_s`, `end_s`를 편집하세요. 서로 다른 조건 두 개, 학습 블록 두 개 이상, 평가 블록 한 개를 지정할 수 있습니다. `split`으로 `train`과 `test`를 지정하고, 필요하면 `trim_start_s`, `trim_end_s`를 조정하세요.
- 실험이 끝난 뒤 **Analyze session**을 누르면 `eeg.csv`와 `segments.csv`가 **Decoding** 탭에 바로 열립니다. `events.csv`에는 자극과 응답 기록이, `windows.csv`에는 분할 결과와 품질 정보가 저장됩니다.
- **Signal & PSD**에서 구간과 채널을 선택한 뒤 **Filtered PSD**로 현재 대역통과·노치 설정을 적용한 스펙트럼을, **Raw PSD**로 원신호의 스펙트럼을 확인할 수 있습니다. **Notch**를 `0`으로 설정하면 노치 필터가 꺼집니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app/unicorn_eeg_plotter.py` | 통합 앱, 실시간 플로터, 녹음, 파형 미리보기 |
| `app/unicorn_workload.py` | 신호 품질 검사, 특징 추출, 클래스 비교와 기록 목록 |
| `app/unicorn_lsl_reader.py` | 터미널에서 LSL 수신 확인 |
| `eeg_lab/` | 실험 실행, 이진 EEG 디코더와 Windows 빌드 |

Git은 소스, 실행 안내, 의존성 목록을 관리합니다. CSV 기록, `work/`의 로컬 기록 목록, 가상환경은 `.gitignore`에 포함되어 있습니다.
