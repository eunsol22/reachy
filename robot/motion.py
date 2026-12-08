from reachy_mini.utils import create_head_pose


def listening(mini):

    mini.goto_target(
        head=create_head_pose(pitch=5, degrees=True),
        antennas=[0.3, -0.3],
        duration=0.5
    )


def thinking(mini):

    mini.goto_target(
        head=create_head_pose(roll=10, degrees=True),
        antennas=[0.5, 0.5],
        duration=0.5
    )


def speaking(mini):

    mini.goto_target(
        head=create_head_pose(pitch=-5, degrees=True),
        antennas=[0.4, -0.4],
        duration=0.4
    )

    mini.goto_target(
        head=create_head_pose(pitch=5, degrees=True),
        antennas=[-0.4, 0.4],
        duration=0.4
    )


def idle(mini):

    mini.goto_target(
        head=create_head_pose(),
        antennas=[0, 0],
        duration=0.5
    )