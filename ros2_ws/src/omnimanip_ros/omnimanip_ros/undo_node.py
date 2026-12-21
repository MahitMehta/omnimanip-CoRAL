"""Take an execute back (as rekep.undo): <run>/exec.json's joint paths reversed, last first, opening the gripper where
the grasp had closed it (the held object is left where it was grasped), until the arm is where the execute began.
execute prints the command at its end, completed or not. It MOVES THE ARM as soon as it starts, without gates:

    ros2 run omnimanip_ros undo --run $RUNS_DIR/<stamp> [--speed 0.1]

The gripper never closes: an object the execute had already released stays there, and the arm goes back without it.
Paths only retrace where the arm has been; nothing checks them against a scene changed since. The arm must be on one of
the logged paths (each is taken back from its waypoint nearest the arm, so a stopped execute or undo can be taken back
from there), else it refuses. exec.json holds the last execute of the run only. Ctrl-C cancels the running path; the
e-stop stops at once.
"""

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

from .execute_node import OPEN_GAP, Executor, Stop

NEAR = 0.03  # rad: the arm this close to a logged waypoint is on its path (cuRobo's waypoints are up to 0.031 apart)
OPEN_WAIT = 1.5  # s: gripper-control can answer before the fingers move
EFFORT = 60.0  # N, execute's default


def steps(log, q):
    """The execute's events taken back from joints q: joint paths (arrays) and "open" where the grasp closed."""
    close = log["grasp"].get("close")
    if close is not None and "t" not in close:
        raise Stop(
            "this exec.json has no time for the gripper's close (an execute from before undo)"
        )
    ev = sorted(
        [(m["t"], np.asarray(m["q"], float)) for m in log["motions"]]
        + ([(close["t"], "open")] if close is not None else []),
        key=lambda e: e[0],
    )
    on = [
        k
        for k, (_, s) in enumerate(ev)
        if not isinstance(s, str) and np.abs(s - q).max(1).min() <= NEAR
    ]
    if not on:
        raise Stop("the arm is on none of this execute's paths (moved since?)")
    after = [
        s for _, s in ev[on[-1] + 1 :] if isinstance(s, str)
    ]  # closed after its last path
    return after + [s for _, s in reversed(ev[: on[-1] + 1])]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument(
        "--speed",
        type=float,
        default=0.1,
        help="fraction of the UR5e joint limits (pi rad/s, rad/s^2)",
    )
    ap.add_argument("--controller", default="scaled_joint_trajectory_controller")
    a, ros_args = ap.parse_known_args()
    log = json.loads((a.run / "exec.json").read_text())
    rclpy.init(args=ros_args)
    node = Executor([], a.controller)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        t_end = time.time() + 5.0
        while node.q is None and time.time() < t_end:
            time.sleep(0.05)
        todo = steps(log, node.joints())
        for n, s in enumerate(todo, 1):
            if isinstance(s, str):
                print(f"undo {n}/{len(todo)}: open the gripper", flush=True)
                node.gripper(OPEN_GAP, EFFORT)
                time.sleep(OPEN_WAIT)
                continue
            q = node.joints()
            off = np.abs(s - q).max(1)
            if off.min() > NEAR:
                raise Stop(f"the arm is {off.min():.3f} rad off the next path")
            Q = np.vstack([q, s[: off.argmin() + 1][::-1]])
            print(f"undo {n}/{len(todo)}: path, {len(Q)} waypoints", flush=True)
            node.send(Q, a.speed)
        print("undo: done, the arm is where the execute began")
    except Stop as e:
        print(f"undo: stopped: {e}; not moving")
    except KeyboardInterrupt:
        print("undo: interrupted")
    finally:
        ex.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
