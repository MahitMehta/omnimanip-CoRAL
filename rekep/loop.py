"""ReKep's closed loop (paper Alg. 1, Sec. 3.3; A.2, A.7–A.9): its released main loop (main.Main._execute: stages,
backtracking, sub-goal and path solves, `action_steps_per_iter` actions between solves) on an arm server (the
sim's sim/rekep_arm.py or the robot's omnimanip_ros rekep_arm), with our environment: tracked keypoints (rekep/
tracker.py at up to 20 Hz), the scene SDF from the latest frame, the gripper and held object's points, and the
grasp stage's sub-goal from AnyGrasp (the grasp closest to the grasp keypoint, paper footnote 1).

Arm server protocol (msgpack, REQ/REP; frames on port + 1 so they keep coming during a move):
    {"cmd": "capture"}                  -> {"rgb", "depth", "K", "packet", "robot_mask"}   the planning frame packet
    {"cmd": "frame"}       (port + 1)   -> {"rgb", "depth", "q", "t"[, "robot_mask"]}       the latest frame
    {"cmd": "joints"}                   -> {"q"}
    {"cmd": "move", "path", "speed"}    -> {"ok", "q"}      a joint path (path[0] = where the arm is), to its end
    {"cmd": "gripper", "close"}         -> {"ok", "grasped"}
"""

import json
import signal
import subprocess
import sys
import threading
import time
import types

import cv2
import numpy as np
from manip_bridge.zmq_client import SidecarClient, SidecarError
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from omnimanip import grasp as AG
from omnimanip import motion

from . import core as C
from .tracker import Tracker

# ReKep's main.py imports its OmniGibson environment; only its loop is used here
for _m, _cls in (
    ("environment", "ReKepOGEnv"),
    ("omnigibson", None),
    ("omnigibson.robots", None),
    ("omnigibson.robots.fetch", "Fetch"),
    ("ik_solver", "IKSolver"),
    ("visualizer", "Visualizer"),
):
    _mod = sys.modules.setdefault(_m, types.ModuleType(_m))
    if _cls:
        setattr(_mod, _cls, object)
from main import Main
from path_solver import PathSolver
from subgoal_solver import SubgoalSolver
from utils import get_linear_interpolation_steps, linear_interpolate_poses

STEP_T, STEP_R = (
    0.005,
    np.radians(1.0),
)  # paper A.2: interpolation to each target pose, 5 mm and 1 degree
TRACK_HZ = 20  # paper A.7
HELD_TOL, HELD_WAIT = (
    0.05,
    1.0,
)  # held keypoints corrected by the tracker: m from the gripper's prediction; s for a frame at rest
HELD_CLEAR = 0.02  # m: scene points this close to the held object's points leave the SDF (rekep/DEVIATIONS.md)
GRASPED_GAP = 0.002  # m: a close that stops wider than this holds something
IK_STEPS = 300  # damped least-squares steps an action's waypoint may take
IK_ACCEPT = 0.01  # m: an unconverged waypoint closer than this is still taken
IK_ACCEPT_ROT = np.radians(5.0)  # rad: ... and turned less than this from its target
IK_JUMP = 0.2  # rad: most a joint may move between two waypoints (5 mm / 1 deg apart); more stops the path


class Arm:
    def __init__(self, addr):
        host, port = addr.rsplit(":", 1)
        self.cmd = SidecarClient(addr, 600_000)
        self.frames = SidecarClient(f"{host}:{int(port) + 1}", 10_000)

    def __call__(self, cmd, **kw):
        return self.cmd.call({"cmd": cmd, **kw})

    def frame(self):
        return self.frames.call({"cmd": "frame"})


class Env:
    """ReKep's environment interface (environment.ReKepOGEnv's methods main.Main uses) on an arm server."""

    def __init__(
        self,
        arm,
        cfg,
        packet,
        masks,
        pixels,
        proposer,
        log,
        speed,
        cap_depth,
        tracking=True,
    ):
        self.speed, self.cap_depth, self.grasp_keypoint = speed, cap_depth, -1
        self.top_down_deg, self.down_cam = (
            None,
            -np.asarray(packet["plane"]["n"], float),
        )
        self.grasp_extra_depth, self.live_grasp = 0.0, None
        self.plane, self.sim_mesh = packet["plane"], False
        self.table = C.table(packet)  # filled solid in the SDF
        self.tracking, self.held_on, self.held_kps = tracking, [], np.zeros((0, 3))
        self.groups = None  # --own-mask: keypoints.json's groups (each keypoint's object is its own mask)
        self.ride_held = True  # False: the held object's riding keypoints corrected by the tracker (not --ride-held)
        self.still_since = 0.0  # when the arm last came to rest
        self.stage_kps = np.zeros(
            (0, 3)
        )  # the keypoints as the current stage began (Main._update_stage)
        self.stop = threading.Event()
        self.table_z = cfg["path_solver"]["table_z"]
        self.arm, self.cfg, self.log = arm, cfg, log
        self.K, self.T = np.array(packet["K"]), np.array(packet["t_base_cam"]["T"])
        self.lo, self.hi = (
            np.array(cfg["main"]["bounds_min"]),
            np.array(cfg["main"]["bounds_max"]),
        )
        self.masks, self.pixels = masks, np.asarray(pixels)
        self.tracker, self.step_counter, self.held = (
            Tracker(proposer, self.K, self.T),
            0,
            None,
        )
        self.curobo = motion.cli(30)
        self.ik = C.IK(self.q())
        self.reset_joint_pos = self.q()
        # one iteration's actions go to the arm as one joint path (paper A.2 streams; stops between them are ours)
        self.pending, self.n_pending = [], 0

    # --- perception: tracked keypoints at up to TRACK_HZ, on a thread
    def register_keypoints(self, keypoints):
        self.kp_obj = C.objects(
            self.masks,
            self.pixels,
            self.cfg["keypoint_proposer"]["max_mask_ratio"],
            self.groups,
        )
        f = self.arm.frame()
        if (
            not self.tracking
        ):  # the planning frame's keypoints; the held object's ride with the gripper
            self.last, self.kps = f, np.array(keypoints, float)
            self.kps0 = self.kps.copy()
            return
        self.last, self.kps = (
            f,
            self.tracker.start(f["rgb"], f["depth"], self._robot_mask(f), keypoints),
        )
        self.kps0 = self.kps.copy()
        threading.Thread(target=self._track, daemon=True).start()

    def _track(self):
        curobo = motion.cli(
            30
        )  # the robot mask: this thread's own socket (the loop's is in use concurrently)
        while not self.stop.is_set():
            t0 = time.time()
            try:
                f = self.arm.frame()
                robot = self._robot_mask(f, curobo)
                self.kps, self.last = (
                    self.tracker.update(f["rgb"], f["depth"], robot, t0),
                    f,
                )
            except Exception as e:  # noqa: BLE001 -- a lost frame; the last keypoints stand
                self.log["events"].append({"t": time.time(), "track_error": str(e)})
            time.sleep(max(0.0, 1 / TRACK_HZ - (time.time() - t0)))

    def get_keypoint_positions(self):
        """Tracked (or, --no-tracking, the planning frame's) keypoints; the held object's ride with the gripper from
        where they were as its grasp stage began (hidden in its fingers, the tracker loses them), corrected by the
        tracker (_held_tracked) unless --ride-held or --no-tracking."""
        K = self.kps.copy()
        if self.held is not None:
            E = C.mat(self.get_ee_pose())
            K[self.held_on] = self.held_kps @ E[:3, :3].T + E[:3, 3]
            if not self.ride_held:
                K[self.held_on] = self._held_tracked(K[self.held_on], E)
        return K

    def _held_tracked(self, pred, E):
        """A held keypoint the tracker matched on a frame taken with the arm at rest (waiting up to
        HELD_WAIT for one), within HELD_TOL of where riding the gripper puts it (pred), is where the tracker saw it, and
        rides the gripper from there on (a slow slip is followed); the others keep pred, the tracker restarted there
        (lost in the fingers, it had left them behind or put them on other surfaces)."""
        t_end = time.time() + HELD_WAIT
        t, hit, raw = self.tracker.latest()
        while t < self.still_since and time.time() < t_end:
            time.sleep(0.02)
            t, hit, raw = self.tracker.latest()
        if t < self.still_since:
            return pred
        on = np.asarray(self.held_on)
        ok = hit[on] & (np.linalg.norm(raw[on] - pred, axis=1) <= HELD_TOL)
        K = np.where(ok[:, None], raw[on], pred)
        Ei = np.linalg.inv(E)
        self.held_kps = K @ Ei[:3, :3].T + Ei[:3, 3]
        self.tracker.place(on[~ok], K[~ok])
        self.log["events"].append(
            {
                "t": time.time(),
                "held_tracked": on[ok].tolist(),
                "held_riding": on[~ok].tolist(),
            }
        )
        return K

    # --- robot state
    def q(self):
        return np.asarray(self.arm("joints")["q"], float)

    def get_arm_joint_postions(self):
        return self.q()

    def get_ee_pose(self):
        return C.ee_pose(self.q())

    def get_ee_pos(self):
        return self.get_ee_pose()[:3]

    # --- collision geometry (paper A.8): the scene SDF without the arm and the held object; gripper + held points
    def _robot_mask(self, f, curobo=None):
        if "robot_mask" in f:
            return np.asarray(f["robot_mask"], bool)
        rep = (curobo or self.curobo).call(
            {
                "cmd": "robot_mask",
                "depth": np.asarray(f["depth"], np.float32),
                "intrinsics": self.K.astype(np.float32),
                "T_base_cam": self.T.astype(np.float32),
                "q": [float(x) for x in f["q"]],
                "joint_names": motion.UR_JOINTS,
            }
        )
        return np.asarray(rep["mask"], bool)

    def _held_points(self):
        if self.held is None:
            return np.zeros((0, 3))
        E = C.mat(self.get_ee_pose())
        return self.held[1] @ E[:3, :3].T + E[:3, 3]

    def refresh_grasp(self):
        """Once per loop iteration (ReKep's environment asks its physics): an arm server that can tell (the sim's
        `grasping`) whether the held object is still in the fingers; one that can't keeps the close's answer."""
        if self.held is None or self.live_grasp is False:
            return
        try:
            if not self.arm("grasping")["grasping"]:
                self.log["events"].append(
                    {"t": time.time(), "dropped": int(self.held[0])}
                )
                self.held = None
        except SidecarError:
            self.live_grasp = False

    def get_sdf_voxels(self, res):
        self.refresh_grasp()  # main.Main reads the SDF once per iteration, before solving
        if not self.tracking:  # no tracker thread refreshing the frame
            self.last = self.arm.frame()
        f = self.last
        P = C.points(f["depth"], self.K, self.T)[
            (f["depth"] > 0) & ~self._robot_mask(f)
        ]
        H = self._held_points()
        if len(H):
            P = P[KDTree(H).query(P, distance_upper_bound=HELD_CLEAR)[0] > HELD_CLEAR]
        return C.sdf_voxels(P, self.lo, self.hi, res, self.table)

    def get_collision_points(self):
        return np.vstack([C.gripper_points(self.get_ee_pose()), self._held_points()])

    # --- objects (rigid groups, rekep/DEVIATIONS.md) and grasping
    def get_object_by_keypoint(self, i):
        """The keypoint's object; while an object is held, the held one for every keypoint it carries (on_object: its
        own object may be another mask, e.g. one the held object's mask leaves out)."""
        if self.held is not None and i in self.held_on:
            return self.held[0]
        return self.kp_obj[i]

    def is_grasping(self, candidate_obj=None):
        return self.held is not None and candidate_obj in (None, self.held[0])

    # --- actions (paper A.2): clip to the workspace, interpolate 5 mm / 1 deg, IK from where the previous action
    # ends; an iteration's actions (main.Main runs action_steps_per_iter, the last of a path `precise`) are sent as
    # one joint path, so the arm stops once per iteration, before the loop next reads the keypoints and the scene
    def execute_action(self, action, precise=True):
        target = np.asarray(action[:7], float).copy()
        target[:3] = np.clip(target[:3], self.lo, self.hi)
        q = self.pending[-1] if self.pending else self.q()
        cur = C.ee_pose(q)
        n = get_linear_interpolation_steps(cur, target, STEP_T, STEP_R)
        Q = [q]
        for pose in linear_interpolate_poses(cur, target, max(n, 2))[1:]:
            r = self.ik.solve(C.mat(pose), IK_STEPS, Q[-1])
            rot = (
                Rotation.from_quat(C.ee_pose(r.cspace_position)[3:])
                * Rotation.from_quat(pose[3:]).inv()
            ).magnitude()
            jump = np.abs(r.cspace_position - Q[-1]).max()
            if (
                not r.success or jump > IK_JUMP
            ):  # best effort, as ReKep's PyBullet IK; a far miss, a wrong turn or a joint jump stops the path here
                self.log["events"].append(
                    {
                        "t": time.time(),
                        "ik_failed_at": pose.tolist(),
                        "pos_err_m": r.position_error,
                        "rot_err_deg": float(np.degrees(rot)),
                        "jump_rad": float(jump),
                        "target": target.tolist(),
                        "steps_done": len(Q) - 1,
                        "steps": n,
                    }
                )
                if (
                    r.position_error > IK_ACCEPT
                    or rot > IK_ACCEPT_ROT
                    or jump > IK_JUMP
                ):
                    break
            Q.append(r.cspace_position)
        self.pending += Q[1:] if self.pending else Q
        self.n_pending += 1
        self.step_counter += 1
        if (
            precise
            or self.n_pending >= self.cfg["main"]["action_steps_per_iter"]
            or action[7]
            in (self.get_gripper_close_action(), self.get_gripper_open_action())
        ):
            self.send_pending()
        if action[7] == self.get_gripper_close_action():
            self.close_gripper()
        elif action[7] == self.get_gripper_open_action():
            self.open_gripper()

    def send_pending(self):
        Q, self.pending, self.n_pending = self.pending, [], 0
        if len(Q) > 1:
            self.log["events"].append(
                {"t": time.time(), "sent_q": np.round(Q, 4).tolist()}
            )
            rep = self.arm("move", path=np.array(Q), speed=self.speed)
            if "held_drift" in rep:  # the sim's grip diagnostics
                self.log["events"].append(
                    {"t": time.time(), "held_drift": rep["held_drift"]}
                )
            if not rep["ok"]:
                raise RuntimeError(f"move failed: {rep}")
            self.still_since = time.time()

    def close_gripper(self):
        rep = self.arm("gripper", close=True)
        self.still_since = time.time()
        self.log["events"].append({"t": time.time(), "close": rep})
        if rep[
            "grasped"
        ]:  # the grasp keypoint's object, its capture points moved with its keypoints as tracked when the grasp
            # stage began (closing in, the fingers hide them and the tracker drifts them)
            obj = self.kp_obj[self.grasp_keypoint]
            on = C.on_object(self.masks[obj], self.pixels)
            P = C.points(self.cap_depth, self.K, self.T)[
                self.masks[obj] & (self.cap_depth > 0)
            ]
            P = P + (self.stage_kps[on] - self.kps0[on]).mean(0)
            E = np.linalg.inv(C.mat(self.get_ee_pose()))
            self.held = (obj, P @ E[:3, :3].T + E[:3, 3])
            self.held_on, self.held_kps = (
                on,
                self.stage_kps[on] @ E[:3, :3].T + E[:3, 3],
            )

    def open_gripper(self):
        self.log["events"].append(
            {"t": time.time(), "open": self.arm("gripper", close=False)}
        )
        self.still_since = time.time()
        K = (
            self.get_keypoint_positions()
        )  # the released object's keypoints stay where the gripper left them
        if self.tracking and self.held is not None:
            self.tracker.place(self.held_on, K[self.held_on])
        self.kps = K
        self.held = None

    def get_gripper_open_action(self):
        return -1.0

    def get_gripper_close_action(self):
        return 1.0

    def get_gripper_null_action(self):
        return 0.0

    def sleep(self, s):
        time.sleep(s)

    def save_video(self):
        self.stop.set()


SUBGOAL_POS, SUBGOAL_ROT, SUBGOAL_RETRIES = (
    0.02,
    np.radians(10),
    3,
)  # paper Sec. 3.3's tolerance (no value given)


class Loop(Main):
    """main.Main with our environment and solvers; the grasp stage's sub-goal from AnyGrasp."""

    def __init__(self, env, cfg):
        self.config, self.env, self.visualize = cfg["main"], env, False
        self.subgoal_solver = SubgoalSolver(
            cfg["subgoal_solver"], env.ik, env.reset_joint_pos
        )
        self.path_solver = PathSolver(cfg["path_solver"], env.ik, env.reset_joint_pos)
        self.grasp = None

    def _update_stage(self, stage):
        super()._update_stage(stage)
        self.grasp, self.retries = None, 0
        self.env.grasp_keypoint = self.program_info["grasp_keypoints"][stage - 1]
        self.env.stage_kps = self.env.get_keypoint_positions()
        self.env.log["stages"].append({"t": time.time(), "stage": stage})

    def _reached_subgoal(self):
        """Paper Sec. 3.3: a stage ends once the end effector is within a small tolerance of the sub-goal (ReKep's code
        ends it once the path has run). With the path run, the sub-goal is solved again on the current keypoints; farther
        than SUBGOAL_POS / SUBGOAL_ROT from it (the scene moved during the solves or the move), the loop goes on toward it,
        at most SUBGOAL_RETRIES times a stage."""
        self.keypoints = np.concatenate(
            [[self.env.get_ee_pos()], self.env.get_keypoint_positions()], axis=0
        )
        self.curr_ee_pose = self.env.get_ee_pose()
        self.curr_joint_pos = self.env.get_arm_joint_postions()
        self.sdf_voxels = self.env.get_sdf_voxels(self.config["sdf_voxel_size"])
        self.collision_points = self.env.get_collision_points()
        goal = self._get_next_subgoal(from_scratch=False)
        pos = float(np.linalg.norm(goal[:3] - self.curr_ee_pose[:3]))
        rot = float(
            2 * np.arccos(min(1.0, abs(float(goal[3:] @ self.curr_ee_pose[3:]))))
        )
        reached = pos <= SUBGOAL_POS and rot <= SUBGOAL_ROT
        self.env.log["events"].append(
            {
                "t": time.time(),
                "subgoal_check": {
                    "pos_m": pos,
                    "rot_deg": np.degrees(rot),
                    "retry": self.retries,
                },
            }
        )
        if reached or self.retries >= SUBGOAL_RETRIES:
            return True
        self.retries += 1
        return False

    def _get_next_subgoal(self, from_scratch):
        t0 = time.time()
        if not self.is_grasp_stage:
            pose = super()._get_next_subgoal(from_scratch)
        else:
            k = self.keypoints[1 + self.env.grasp_keypoint]
            if self.grasp is None:
                self.grasp = (choose_grasp(self.env, k), k)
            T = self.grasp[0].copy()
            T[:3, 3] += k - self.grasp[1]  # the grasp rides with its keypoint
            # main executes a grasp stage by reaching the sub-goal, then moving grasp_depth along its approach: the
            # sub-goal is the grasp grasp_depth back, so the fingertips close where AnyGrasp put them
            T[:3, 3] -= self.config["grasp_depth"] * T[:3, 0]
            pose = np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]
        self.env.log["solves"].append(
            {
                "t": t0,
                "stage": self.stage,
                "kind": "subgoal",
                "s": time.time() - t0,
                "from_scratch": from_scratch,
                "pose": pose.tolist(),
                "keypoints": np.round(
                    self.keypoints[1:], 4
                ).tolist(),  # what it solved with
            }
        )
        return pose

    def _get_next_path(self, next_subgoal, from_scratch):
        t0 = time.time()
        path = super()._get_next_path(next_subgoal, from_scratch)
        self.env.log["solves"].append(
            {
                "t": t0,
                "stage": self.stage,
                "kind": "path",
                "s": time.time() - t0,
                "from_scratch": from_scratch,
                "n": len(path),
            }
        )
        return path


def choose_grasp(env, k, radius=0.10, near_m=0.01):
    """Paper footnote 1: AnyGrasp's grasp closest to the grasp keypoint k (its fingertips' centre): of the grasps IK
        reaches, that face down as the sub-goal's rotation bounds require (A.8: approach z <= 0), inside the
        --top-down-deg cone if set, and whose open gripper stays above the table plane (the push-in to a grasp is not
        collision-checked), AnyGrasp's highest-scoring within near_m of the closest one's distance (the strictly closest
        was often a near-zero-score fingertip pinch). AnyGrasp sees the latest frame's points within `radius` of k, without
        the arm: its detections (after its NMS and scoring) first, its dense proposals when none of those passes (its output
        varies call to call). -> base_T_grasp (AnyGrasp frame: x approach, fingertips at the origin), --grasp-extra-depth
        further in. SIM ONLY with --sim-mesh-grasps: OmniManip's antipodal grasps on the true mesh of the object nearest k
    (from the sim's arm server) in place of AnyGrasp's, under the same checks."""
    f = env.last
    P = C.points(f["depth"], env.K, env.T)
    near = (
        (np.linalg.norm(P - k, axis=-1) < radius)
        & (f["depth"] > 0)
        & ~env._robot_mask(f)
    )
    steer = {}
    if (
        env.top_down_deg is not None
    ):  # straight down the table's normal, as OmniManip's --top-down-deg
        steer = {"approach": env.down_cam, "approach_deg": env.top_down_deg}
    down = env.T[:3, :3] @ env.down_cam
    if env.sim_mesh:  # SIM ONLY: OmniManip's privileged antipodal grasps on the nearest object's true mesh, pose now
        m = env.arm("mesh", point=k)
        cam_T_obj = np.linalg.inv(env.T) @ np.asarray(m["base_T_obj"], float)
        env.log["events"].append({"t": time.time(), "mesh": m["name"]})
        src = [("mesh", lambda: AG.mesh_grasps(m["V"], m["F"], cam_T_obj, env.plane))]
    else:
        src = [
            (
                dense,
                lambda dense=dense: AG.anygrasp(
                    f["rgb"], f["depth"], env.K, near, dense=dense, **steer
                ),
            )
            for dense in (False, True)
        ]
    seen = []
    for dense, propose in src:
        rep = propose()
        seen.append(rep["n"])
        tips = [env.T @ AG.pose(rep, i) @ _tips(rep, i) for i in range(rep["n"])]
        dist = np.array([np.linalg.norm(T[:3, 3] - k) for T in tips])
        ok = []  # (index, off-vertical) of passing grasps, nearest first, up to near_m past the nearest passing one
        for i in np.argsort(dist):
            if ok and dist[i] > dist[ok[0][0]] + near_m:
                break
            T = tips[i]
            z = C.gripper_points(
                np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]
            )[:, 2]
            off = np.degrees(np.arccos(np.clip(T[:3, 0] @ down, -1, 1)))
            cone = env.top_down_deg is None or off <= env.top_down_deg
            if (
                cone
                and T[2, 0] <= 0
                and z.min() >= env.table_z
                and env.ik.solve(T, 100).success
            ):
                ok.append((int(i), float(off)))
        if not ok:
            continue
        i, off = max(ok, key=lambda o: rep["scores"][o[0]])
        T = tips[i]
        env.log["grasp"] = {  # the latest; every choice is kept in "grasps"
            "t": time.time(),
            "base_T_grasp": T.tolist(),
            "dense": dense,
            "off_vertical_deg": off,
            "depth_m": float(rep["depths"][i]),
            "width_m": float(rep["widths"][i]),
            "score": float(rep["scores"][i]),
            "keypoint": k.tolist(),
            "index": i,
            "n": int(rep["n"]),
            "candidates": len(ok),
            "dist_m": float(dist[i]),
            "closest_dist_m": float(dist[ok[0][0]]),
        }
        env.log.setdefault("grasps", []).append(env.log["grasp"])
        G = T.copy()
        G[:3, 3] += (
            env.grasp_extra_depth * G[:3, 0]
        )  # --grasp-extra-depth (temporary): further in
        return G
    raise RuntimeError(
        f"none of the grasps near the keypoint ({' + '.join(map(str, seen))}) faces down, "
        "clears the table and is reachable"
    )


def _tips(rep, i):
    T = np.eye(4)
    T[0, 3] = float(
        rep["depths"][i]
    )  # AnyGrasp's fingertips sit `depth` along the approach from its grasp point
    return T


def execute(d, a, cfg, packet, masks, kp, proposer):
    """Run the program in d on the arm server a.arm (SIDECARS["rekep_arm"]). Into the run dir: exec_<stamp>.json
    (exec.json = the latest) and videos/exec_<stamp>.mp4, the arm server's camera recorded by rekep.record in its own process."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = {
        "args": {k: str(v) for k, v in vars(a).items()},
        "events": [],
        "stages": [],
        "solves": [],
    }
    depth = cv2.imread(str(d / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
    assert depth is not None, d / "depth_mm.png"
    env = Env(
        Arm(a.arm),
        cfg,
        packet,
        masks,
        kp["pixels"],
        proposer,
        log,
        a.speed,
        depth.astype(np.float32) / 1000,
        tracking=not a.no_tracking,
    )
    env.top_down_deg, env.grasp_extra_depth = a.top_down_deg, a.grasp_extra_depth
    env.sim_mesh = a.sim_mesh_grasps
    env.ride_held = a.ride_held or a.no_tracking
    env.groups = kp["groups"] if a.own_mask else None
    env.tracker.hold = a.occlusion_hold

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)  # as Ctrl-C: exec.json is still written
    rec = subprocess.Popen(  # its own process: a thread here starves while the solvers hold the GIL
        [
            sys.executable,
            "-m",
            "rekep.record",
            a.arm,
            str(d / "videos" / f"exec_{stamp}.mp4"),
        ]
    )
    try:
        Loop(env, cfg)._execute(str(d / "program"))
        log["status"] = "completed"
    except KeyboardInterrupt:
        log["status"] = "interrupted"
    except Exception as e:
        log["status"] = f"error: {e}"
        raise
    finally:
        env.save_video()
        rec.terminate()
        text = json.dumps(log, indent=1, default=lambda x: np.asarray(x).tolist())
        for name in (f"exec_{stamp}.json", "exec.json"):
            (d / name).write_text(text)
        rec.wait(timeout=10)  # the recorder closes its file
        print("exec:", log["status"], "->", d / f"exec_{stamp}.json")
