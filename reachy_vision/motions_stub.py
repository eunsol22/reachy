"""단독 테스트용 동작 구현. 통합할 때는 감정 표현 담당의 동작 함수로 바꿔 끼운다.

play_motion(mini, name) 하나만 바깥에서 쓴다. 바꿔 끼울 때는 같은 시그니처의 함수를 넘기면 된다.
goto_target(head=create_head_pose(...), antennas=[오른쪽, 왼쪽](rad), body_yaw=..., duration=...)
범위 안에서만 구현했다.

자세 부호 (SDK 1.15.1 SLEEP_HEAD_POSE로 확인): pitch 양수 = 고개 숙임. 각도 단위는 degree.
"""

from __future__ import annotations

from reachy_mini.utils import create_head_pose

NEUTRAL_ANTENNAS = [-0.17, 0.17]   # SDK의 INIT_ANTENNAS_JOINT_POSITIONS와 같은 값(약 10°)


def _go(mini, pitch=0.0, roll=0.0, yaw=0.0, antennas=None, duration=0.4, body_yaw=0.0):
    mini.goto_target(
        head=create_head_pose(pitch=pitch, roll=roll, yaw=yaw, degrees=True),
        antennas=antennas if antennas is not None else NEUTRAL_ANTENNAS,
        body_yaw=body_yaw,
        duration=duration,
    )


def look_front(mini):
    """정면 복귀. 시뮬레이션에는 사용자 위치가 없어서 '사용자 바라보기'를 이것으로 대신한다."""
    _go(mini, duration=0.5)


def thinking(mini):
    """고개를 살짝 숙이고 옆으로 기울여 들여다보는 동작."""
    _go(mini, pitch=12, roll=6, antennas=[-0.5, 0.1], duration=0.6)


def nod(mini):
    """끄덕끄덕 두 번 후 정면."""
    for _ in range(2):
        _go(mini, pitch=14, duration=0.25)
        _go(mini, pitch=-4, duration=0.25)
    look_front(mini)


def tilt(mini):
    """갸우뚱. 고개를 옆으로 기울이고 안테나를 살짝 내린다."""
    _go(mini, roll=18, antennas=[-0.7, 0.4], duration=0.5)
    _go(mini, roll=18, antennas=[-0.5, 0.6], duration=0.4)


def antenna_wiggle(mini):
    for _ in range(2):
        mini.goto_target(antennas=[0.5, -0.5], duration=0.2, body_yaw=None)
        mini.goto_target(antennas=[-0.5, 0.5], duration=0.2, body_yaw=None)
    mini.goto_target(antennas=NEUTRAL_ANTENNAS, duration=0.2, body_yaw=None)


MOTIONS = {
    "thinking": thinking,
    "nod": nod,
    "tilt": tilt,
    "look_front": look_front,
    "antenna_wiggle": antenna_wiggle,
}


def connect_for_standalone_test():
    """시연 PC에서 실행 중인 MuJoCo 데몬에 연결한다 (SDK 1.15.1)."""
    from reachy_mini import ReachyMini

    return ReachyMini(host="127.0.0.1", connection_mode="localhost_only", media_backend="no_media")


def play_motion(mini, name: str | None) -> None:
    """motion 이름을 리치 동작으로 실행. 리치가 없거나(None) 이름이 None이면 아무것도 안 한다."""
    if mini is None or not name:
        return
    fn = MOTIONS.get(name)
    if fn is None:
        print(f"[motion] 모르는 동작 이름: {name}")
        return
    try:
        fn(mini)
    except Exception as e:  # 동작 실패가 데모 전체를 멈추지 않게
        print(f"[motion] {name} 실행 실패: {e!r}")
