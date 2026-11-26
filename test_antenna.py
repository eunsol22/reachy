from reachy_mini import ReachyMini
with ReachyMini() as mini:
 mini.goto_target(
        antennas=[0.0, 1.5],
        duration=0.5,
        )
print("Done!")