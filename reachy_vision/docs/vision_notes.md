> 이전 버전(v1~v6)의 개발 기록이다. 보고서에 실험 과정·결과를 쓸 때 참고한다. 여기 나오는 rstep·step·run_*_demo 스크립트는 v7에서 demo.py와 tools/로 정리되어 없어졌으니, 실행 방법은 맨 위 README.md를 따른다.

# 시각 정보 인식 (생활 지원 리치 – 기본 기능)

> 추가 기능(분리배출 안내)은 [README_recycling.md](README_recycling.md), 팀 통합 예시는 `integration_example.py`.

사용자가 웹캠 앞에 물체를 들고 "내가 들고 있는 게 뭐야?"라고 물으면, 사전학습 객체 탐지 모델로 물체를 찾아 리치가 한국어로 답하고 동작으로 반응한다. 카메라 미리보기는 계속 켜져 있고, 질문하면 바로(또는 3초 카운트다운 뒤) 답한다.

```
사용자: 내가 들고 있는 게 뭐야?
리치:   (thinking) → 최근 1초 프레임 → 프레임마다 탐지·대상 선택 → 투표 → "휴대폰이에요. 옆에 컵도 보여요." (nod → look_front)
실패:   "정확하게 인식하지 못했어요. 물체를 조금 더 가까이 보여주세요." (tilt)
```

## 인식 모델: hybrid (COCO 우선 + 생활용품 어휘 보완)

| 모델 | 대상 물체 | 특징 |
|---|---|---|
| `yolov8n.pt` (COCO) | 67종 (80종 중 사람·가구 제외) | 신뢰도가 안정적. 손에 들 만한 물체는 20여 종뿐 |
| `yoloe_household.pt` | 130종 (`household_vocab.py`, v6에서 분리배출 물건 37개 추가) | YOLOE nano에 생활용품 이름을 텍스트로 지정한 오픈 어휘 모델. 지갑, 안경, 열쇠, 펜, 마스크, 면봉, 이어폰, 배달 용기, 샴푸 통 등 COCO에 없는 물체도 찾는다. 대신 이름이 자주 틀린다 (README_recycling.md 7장) |
| **`hybrid` (기본)** | **163종** (두 목록 합집합) | 프레임마다 COCO 모델이 먼저 보고, 대상을 못 찾았을 때만 YOLOE 어휘 모델로 찾는다 |

둘 다 사전학습 모델이고 새로 학습하지 않는다. YOLOE는 CLIP 계열 텍스트 인코더로 만든 단어 임베딩을 탐지 헤드에 넣어 원하는 이름의 물체를 찾는다. `build_vocab_model.py`가 어휘 임베딩을 미리 계산해 모델 파일에 저장해 두므로, 실행할 때는 텍스트 인코더가 필요 없다.

hybrid로 정한 이유 (샌드박스 시험 사진 기준):
- 과일 사진: COCO는 오렌지 0.83, YOLOE 단독은 '빵' 0.54(오답)
- 축구공 사진: COCO는 공 0.95, YOLOE 단독은 0.33(임계값 미달)

즉 COCO에 있는 물체는 COCO 모델이 확실히 강하다. 그래서 COCO의 안정성은 그대로 두고, COCO가 못 찾는 물체만 확장 어휘로 보완한다. 실제 물체에서 어느 쪽이 나은지는 `eval_demo_objects.py`로 세 방식을 같은 프레임에서 나란히 측정해 확인한다.

### 여러 프레임 투표

질문 직전 약 1초 분량의 프레임(최대 6장)마다 물체를 고르고, 과반이 같은 물체일 때만 답한다. 프레임 한 장으로 판단하면 물체를 움직이는 순간이나 한두 프레임짜리 오탐에 흔들리기 때문이다. 결과의 `data["votes"]`에 표 수가 남는다(예: `{"cup": 5, "(없음)": 1}`).

## 파일 구성

| 파일 | 역할 | 통합 시 |
|---|---|---|
| `camera.py` | 웹캠 열기(OpenCV, Windows는 DSHOW→MSMF 순), 프레임 캡처, 평균 밝기·어두움 판단, 카메라 번호 찾기 | 메인이 `Camera`를 한 번만 연다. 분리배출 기능도 재사용 |
| `object_detection.py` | 모델 로딩(hybrid/COCO/YOLOE), 탐지, 대상 선택, 투표, 미리보기 그리기(한글), 한글 경로 이미지 저장 | 그대로 사용 |
| `object_mapping.py` | COCO 80종 한국어 이름, 조사(이에요/예요, 과/와) | 그대로 사용 |
| `household_vocab.py` | YOLOE에 넣을 생활용품 130종(영어 프롬프트, 한국어 이름) + 대상에서 뺄 손·얼굴·가구 22종 | 어휘를 바꿀 때만 수정 |
| `build_vocab_model.py` | 어휘로 `models/yoloe_household.pt` 생성. 보내 준 파일을 쓰면 실행할 필요 없음 | 사용 안 함 |
| `vision_assistant.py` | **`handle(text, frame) -> dict`** 진입점, `init()`, `is_vision_question()` | 메인이 호출 |
| `motions_stub.py` | 단독 테스트용 동작 5종(`play_motion(mini, name)`), 단독 테스트용 리치 연결 | 감정 표현 담당의 동작 함수로 교체 |
| `run_vision_demo.py` | 단독 시연 (미리보기 계속 켜짐 + 질문하면 답 + 리치 동작) | 사용 안 함 |
| `step0`~`step6_*.py` | 단계별 확인 스크립트 | 사용 안 함 |
| `eval_demo_objects.py` | 시연용 물체 인식률·신뢰도를 세 방식으로 측정, 표 출력 | 사용 안 함 |
| `models/` | `yoloe_household.pt`(12MB, 기본), `yoloe_household_s.pt`(31MB, 선택), `yolov8n.pt`(자동 다운로드) | |

## 설치

이미 설치한 `ultralytics`만 있으면 된다(PyTorch, OpenCV, Pillow 포함). TensorFlow는 쓰지 않는다. 이 PC는 가상환경 없이 `C:\Python312`를 쓰므로 설치 명령은 다음 형태다.

```powershell
uv pip install --python "C:\Python312\python.exe" ultralytics
```

`yoloe_household.pt`는 zip에 들어 있어 추가 설치가 필요 없다. `household_vocab.py`의 어휘를 바꿔서 모델을 다시 만들 때만 CLIP 패키지 설치와 텍스트 인코더 다운로드(약 254MB)가 필요하다(`build_vocab_model.py` 상단 참고).

## 실행 순서

`C:\reachy-mini\reachy_vision\reachy_vision\` 처럼 폴더가 두 번 겹쳐 있으면 안쪽 내용을 `C:\reachy-mini\reachy_vision\`으로 옮겨 한 단계로 맞춘다(그대로 둬도 동작은 한다). 아래 명령은 그 폴더에서 실행한다.

| 단계 | 명령 | 확인할 것 |
|---|---|---|
| 1 환경 | `python step0_check_env.py` | 버전, `models/`에 `yoloe_household.pt` 있음 |
| 2 카메라 | `python step2_camera_test.py` | 미리보기, 밝기, 렌즈를 가리면 "너무 어두움". 번호를 모르면 `--scan` |
| 3 탐지 | `python step3_detect_test.py` | 박스·한글 이름·신뢰도. `--compare`로 세 방식 비교 |
| 4 선택·투표·문장 | `python step4_select_test.py` | 모두 PASS |
| 5 동작 | 데몬 켜고 `python step5_motion_test.py` | 시뮬레이터에서 동작 5종 |
| 6 handle | `python step6_handle_test.py` | 예외 3종 메시지, 3초 카운트다운 후 마지막 1초 프레임으로 판단 |
| 측정 | `python eval_demo_objects.py 휴대폰` … `--summary` | 시연용 물체 표 |
| 시연 | 아래 참고 | |

### 시연

```powershell
# PowerShell 1
reachy-mini-daemon --sim

# PowerShell 2
python run_vision_demo.py                 # 질문하면 바로 답 (질문 직전 1초 프레임으로 판단)
python run_vision_demo.py --countdown 3   # 질문하면 화면에 3, 2, 1을 띄우고 카운트다운 마지막 1초 프레임으로 판단
```

- 질문: 콘솔에 입력 후 Enter(빈 줄이면 "내가 들고 있는 게 뭐야?"), 또는 미리보기 창 클릭 후 Space
- 종료: 콘솔에 `q`, 미리보기 창에서 Q/ESC, 또는 창 닫기
- 대기 중에는 실시간 탐지가 표시되고(초록 = 대상으로 고를 물체), 답한 뒤 4초간 판단에 쓴 프레임, 투표 결과, 리치의 답을 보여 준다.
- thinking 동작은 프레임을 모으는 동안 함께 실행된다.
- 옵션: `--model yolov8n.pt`(COCO만), `--model yoloe_household.pt`(어휘 모델만), `--conf 0.45`, `--no-robot`, `--no-live`(CPU가 느릴 때), `--index 1`

## 팀 통합 방법

```python
import vision_assistant

vision_assistant.init()                       # 시작할 때 한 번 (모델 로딩 수 초)

# 메인 루프는 카메라 프레임을 최근 1초 정도 보관해 둔다 (예: collections.deque)
# 라우터가 시각 질문으로 판단했을 때
play(vision_assistant.PRE_MOTION)             # "thinking"
result = vision_assistant.handle(text, recent_frames)   # 프레임 리스트. 1장(ndarray)도 가능
tts(result["speech"])
play(result["motion"])                        # 성공 "nod", 실패 "tilt"
play(vision_assistant.POST_MOTION)            # "look_front"
```

- `handle()`은 카메라와 리치를 열지 않는다. `frame`이 `None`이거나 빈 리스트면 "카메라 연결을 확인해 주세요."를 반환한다.
- `result["data"]`: `status`(ok / no_camera / too_dark / not_found / model_error), `target`(name_en, name_ko, conf, box, source), `others`, `votes`, `frames`, `candidates`, `model`, `brightness`, `elapsed_ms`. `_frame`, `_detections`, `_selection`은 미리보기 그리기용 객체라 JSON으로 바꿀 때 빼야 한다.
- 화면에 박스를 그리려면 `object_detection.draw_detections(data["_frame"], data["_detections"], data["_selection"])`.
- 라우팅 참고용으로 `is_vision_question(text)`(키워드 판별)가 있다.
- 탐지 함수에 잠금을 걸어 두어서, 미리보기 루프와 질문 처리를 다른 스레드에서 돌려도 된다.

## 구현하면서 확인한 것 (reachy-mini 1.15.1 기준)

- **시뮬레이션에서 `mini.media.get_frame()`은 PC 웹캠이 아니라 MuJoCo 가상 카메라(eye_camera) 화면을 준다.** 그래서 웹캠은 OpenCV로 열고, 단독 테스트에서는 리치를 `ReachyMini(media_backend="no_media")`로 연결해 SDK가 미디어를 따로 열지 않게 했다.
- SDK의 SLEEP 자세 행렬로 보면 pitch 양수가 고개 숙이기다. 동작은 모두 ±20° 이내.
- 대상 선택 규칙에 두 가지를 더했다.
  - **배경·신체 제외**: person 외에 의자, 식탁, TV 같은 COCO 배경 가구, YOLOE 어휘의 손·얼굴·책상·모니터 등. 박스가 커서 신뢰도 × 면적 규칙으로는 손에 든 물체를 이기기 때문이다. YOLOE에는 일부러 이 단어들을 넣어 두는데, 넣지 않으면 손을 가장 비슷한 생활용품 이름으로 부를 수 있다.
  - **최소 면적 0.5%**: 멀리 있는 아주 작은 오탐이 대상으로 뽑히는 것을 막는다.
  - **손에 들 가능성이 낮은 클래스는 0.7 이상**: 테니스 라켓, 야구 방망이, 스키, 연, 넥타이, 소화전, 탈것·동물 등. COCO에 없는 물건을 이런 이름으로 잘못 부르는 경우가 많아서다(실제 웹캠에서 빗 → 테니스 라켓 0.51). 틀린 이름보다 "정확하게 인식하지 못했어요"가 낫다.
- Windows의 OpenCV `imwrite`/`imread`는 경로에 한글이 있으면 조용히 실패한다. 저장은 `save_image`, 읽기는 `load_image`를 쓴다.

## 시연용 물체 인식 결과

웹캠으로 측정해서 채운다. 물체마다 `python eval_demo_objects.py 휴대폰 --note "30cm"`처럼 거리·각도를 바꿔 2~3회 측정하고, `python eval_demo_objects.py --summary` 출력을 붙여 넣는다. 정답 이름이 여럿이면 쉼표로 쓴다(`페트병,병`). 인식률은 측정 프레임 중 그 물체가 대상으로 선택된 비율이다.

| 물체 | 모델 | 측정 프레임 | 인식률 | 평균 신뢰도 | 주로 나온 결과 |
|---|---|---|---|---|---|
| (측정 후 붙여 넣기) | | | | | |

추천 후보: COCO 쪽은 휴대폰, 컵, 병, 책, 가위, 리모컨, 마우스, 바나나. 확장 어휘 쪽은 지갑, 안경, 열쇠, 펜, 마스크, 이어폰, 칫솔. 시연에는 hybrid 인식률이 높은 물체를 COCO 쪽과 확장 쪽에서 2~3개씩 고른다.

## 한계

- hybrid는 COCO 모델이 무언가로 인식하면 그 답을 쓴다. 그래서 COCO에 없는 물체를 COCO가 비슷한 클래스로 잘못 부르면 확장 어휘가 끼어들지 못한다(예: 면봉 통 → 컵 0.78). 이런 물체는 `--model yoloe_household.pt`로 따로 측정해 보고, 시연 물체에서 뺀다.
- 오픈 어휘 모델은 비슷한 이름끼리 헷갈린다(컵/머그컵/종이컵, 페트병/유리병/소주병). 그래서 확장 어휘 결과는 신뢰도가 낮으면(0.7 미만) "○○ 같아요"로 말한다. 어휘가 너무 많아지면 정확도가 떨어지므로, 시연에 필요한 물체 위주로 어휘를 줄이는 것도 방법이다.
- 들고 있는지는 판단하지 않는다. 사람·손·배경을 뺀 나머지 중 신뢰도 × 면적이 가장 큰 것을 들고 있는 물체로 본다.
- 시뮬레이션에는 사용자 위치 정보가 없어 "사용자 바라보기"는 정면 복귀로 대신한다.

## 자주 나는 오류와 해결

| 증상 | 원인·해결 |
|---|---|
| `uv pip install` 시 `No virtual environment found` | 가상환경을 쓰지 않으면 `--python "C:\Python312\python.exe"`로 설치할 파이썬을 지정한다 |
| `uv` 설치 중 `액세스가 거부되었습니다 (os error 5)` | 백신이 캐시 파일을 잡고 있는 경우. 데몬을 끄고 `$env:UV_CACHE_DIR = "C:\uv-cache"` 후 재시도, 안 되면 `python -m pip install ...` |
| `dns error`, `getaddrinfo failed` | 인터넷 연결 문제. 와이파이 재연결·VPN 끄기·`ipconfig /flushdns`·핫스팟 |
| `카메라를 열 수 없습니다` / 검은 화면 | 다른 프로그램(Zoom, Teams, 카메라 앱, 다른 파이썬 창)이 웹캠을 쓰고 있다. 테스트 스크립트를 두 개 동시에 켜지 않는다. 번호는 `step2_camera_test.py --scan`으로 확인 |
| `--scan` 할 때 `Camera index out of range` 같은 로그 | 없는 번호를 열어 보는 과정의 로그라 무시해도 된다(지금은 숨김 처리) |
| 처음 몇 프레임이 검게 나옴 | 자동 노출 때문. `camera.py`가 열 때 5프레임을 버린다 |
| 모델 다운로드 실패 | 네트워크 문제. https://github.com/ultralytics/assets/releases 에서 `yolov8n.pt`를 받아 `models/`에 넣는다. 깨진 파일은 지우고 다시 실행 |
| `yoloe_household.pt 가 없어 COCO 모델만 씁니다` | zip의 `models/yoloe_household.pt`를 `models/` 폴더에 넣는다 |
| `리치 연결 실패` | 다른 PowerShell에서 `reachy-mini-daemon --sim`이 켜져 있어야 한다 |
| `MoveBusyError` | 다른 곳에서 리치를 움직이는 중. `play_motion`이 잡아서 출력만 하고 넘어간다 |
| 미리보기가 느림 | hybrid는 COCO가 못 찾은 프레임에서 모델을 하나 더 돌린다. `--no-live`로 대기 중 탐지를 끄거나 `--model yolov8n.pt` |
| 콘솔에 입력이 안 됨 | 미리보기 창이 포커스를 가져간 상태. 콘솔 창을 클릭하거나 미리보기 창에서 Space |
| 데몬 터미널의 장치 관련 메시지, 버전 경고 | 실기기가 없어서 나는 메시지라 무시해도 된다 |
