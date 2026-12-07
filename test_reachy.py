from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

with ReachyMini(media_backend="no_media") as mini:

    print("Reachy Mini 연결 성공!")

    mini.goto_target(
        head=create_head_pose(
            pitch=10,
            degrees=True
        ),
        antennas=[0.5, -0.5],
        duration=1.0
    )

    mini.goto_target(
        head=create_head_pose(),
        antennas=[0, 0],
        duration=1.0
    )