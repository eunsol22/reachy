"""Reachy Mini joint targets for conversational gestures."""

from dataclasses import dataclass
from math import radians

from .dialogue import Emotion


@dataclass(frozen=True)
class Pose:
    duration: float
    roll: float = 0
    pitch: float = 0
    body_yaw: float = 0
    antennas: tuple[float, float] = (-10, 10)


GESTURES = {
    Emotion.HAPPY: (
        Pose(0.28, antennas=(-24, 9)), Pose(0.32, antennas=(-9, 24)),
        Pose(0.28, antennas=(-24, 9)),
    ),
    Emotion.CURIOUS: (Pose(0.45, roll=12, antennas=(-6, 21)), Pose(0.35, roll=12, antennas=(-6, 21))),
    Emotion.EMPATHETIC: (Pose(0.55, pitch=8, antennas=(-6, 6)), Pose(0.45, pitch=-3)),
    Emotion.CELEBRATE: (
        Pose(0.5, roll=-4, body_yaw=12, antennas=(-23, 23)),
        Pose(0.6, roll=4, body_yaw=-12, antennas=(-23, 23)),
    ),
}
NEUTRAL = Pose(0.45)


class RobotGestures:
    def __init__(self, robot):
        from reachy_mini.utils import create_head_pose

        self.robot = robot
        self.create_head_pose = create_head_pose

    def play(self, emotion: Emotion) -> None:
        poses = GESTURES.get(emotion)
        if not poses:
            return
        for pose in (*poses, NEUTRAL):
            self.robot.goto_target(
                head=self.create_head_pose(roll=pose.roll, pitch=pose.pitch),
                antennas=[radians(angle) for angle in pose.antennas],
                body_yaw=radians(pose.body_yaw),
                duration=pose.duration,
            )
