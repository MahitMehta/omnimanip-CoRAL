"""ReKep's pipeline (README "ReKep pipeline"), into one run directory, stage by stage, on the arm server
SIDECARS["rekep_arm"] (the robot's omnimanip_ros rekep_arm, or sim/rekep_arm.py):

python -m rekep.run --out $RUNS_DIR --task "Pour tea into the cup" --plan     # plan: <out>/rekep_<stamp>, no motion
python -m rekep.run --run $RUNS_DIR/rekep_<stamp> --from execute             # execute it
python -m rekep.run --out $RUNS_DIR --task ...                                # both at once
python -m rekep.run --out outputs/rekep --bag | --sim FRAME | --omni-run DIR  # offline frames: planning only
python -m rekep.run --run DIR --from preview                                   # the open-loop preview of a plan
"""

import argparse
import base64
import builtins
import dis
import json
import time
import types
from pathlib import Path

import cv2
import litellm
import numpy as np
from constraint_generation import ConstraintGenerator
from path_solver import PathSolver
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from scipy.spatial.transform import Rotation
from subgoal_solver import SubgoalSolver
from utils import (
    get_linear_interpolation_steps,
    load_functions_from_txt,
    spline_interpolate_poses,
)

from omnimanip import shared_perception as S
from omnimanip import viz
from omnimanip.config import HOST, ROOT, SIDECARS, VLM_MODEL, VLM_REASONING
from omnimanip.run import dump, save

from . import core as C

ROBOT_SHARE = 0.5  # a SAM mask this much on the robot mask proposes no keypoints
STAGES = ("capture", "keypoints", "program", "preview", "execute")
PROMPT = ROOT / "third_party" / "ReKep" / "vlm_query" / "prompt_template.txt"
# the released template's note on what a constraint may use, and the sentence we add after it (DEVIATIONS row 8)
USE_NOTE = "- Inside of each function, you may use native Python functions, any NumPy functions, and the provided `get_grasping_cost_by_keypoint_idx` function.\n"
SELF_CONTAINED = "- Each constraint function must be self-contained: it may not call helper functions or use variables defined outside it (only `np` and `get_grasping_cost_by_keypoint_idx` are available to it), so repeat any shared code inside each function.\n"
# the template's note on locations no keypoint marks, and the sentence we add after it (DEVIATIONS row 11)
LOCATION_NOTE = "- If you would like to specify a location not marked by a keypoint, try using multiple keypoints to specify the location (e.g., you may take the mean of multiple keypoints if the desired location is in the center of those keypoints).\n"
ON_SURFACE = "- Every keypoint lies on a surface the camera sees (an object or the table), never in empty space, even where its mark appears to float (e.g., a mark inside a container's opening is on the far inner wall or rim, not at the opening's center).\n"
CAPTURE_SRV = ROOT / "ros2_ws" / "src" / "omnimanip_interfaces" / "srv" / "Capture.srv"


def run_packet(run):
    """An OmniManip run directory's frame: rgb, depth, packet, and the robot mask from its saved capture reply
    (calls/000_capture.bin, CDR), read without ROS. -> (rgb, depth (m), K, packet, robot mask)."""
    run = Path(run)
    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register(
        get_types_from_msg(
            CAPTURE_SRV.read_text().split("---")[1],
            "omnimanip_interfaces/msg/CaptureReply",
        )
    )
    m = ts.deserialize_cdr(
        (run / "calls" / "000_capture.bin").read_bytes(),
        "omnimanip_interfaces/msg/CaptureReply",
    ).robot_mask  # type: ignore[attr-defined]
    rmask = (
        np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width] > 0
        if m.width
        else None
    )
    packet = json.loads((run / "packet.json").read_text())
    depth = (
        S.imread(run / "depth_mm.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    )
    return rgb_of(run, "rgb.png"), depth, np.array(packet["K"]), packet, rmask


def arm_packet(addr):
    """The planning frame from an arm server (rekep/loop.py): the robot's /omnimanip/capture, or the sim's.
    -> (rgb, depth (m), K, packet, robot mask or None)."""
    from .loop import Arm

    r = Arm(addr)("capture")
    packet = json.loads(r["packet"]) if isinstance(r["packet"], str) else r["packet"]
    m = np.asarray(r["robot_mask"], bool)
    return (
        np.asarray(r["rgb"], np.uint8),
        np.asarray(r["depth"], np.float32),
        np.array(r["K"]),
        packet,
        (m if m.size else None),
    )


def rgb_of(d, name):
    return cv2.cvtColor(S.imread(d / name), cv2.COLOR_BGR2RGB)


def frame(d):
    """-> rgb, depth (m), K, packet, SAM masks (N x H x W bool, only pixels with depth: a pixel without has no point,
    and every stage then sizes a mask the same way against max_mask_ratio), robot mask, T_base_cam."""
    packet = json.loads((d / "packet.json").read_text())
    depth = S.imread(d / "depth_mm.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    masks = np.load(d / "masks.npz")["masks"] & (depth > 0)
    rmask = S.imread(d / "robot_mask.png", cv2.IMREAD_GRAYSCALE) > 127
    return (
        rgb_of(d, "rgb.png"),
        depth,
        np.array(packet["K"]),
        packet,
        masks,
        rmask,
        np.array(packet["t_base_cam"]["T"]),
    )


def masks_sheet(rgb, masks, max_ratio=0.5, cols=6, s=0.4):
    """One tile per SAM mask (the mask's id = its index in masks.npz, its % of the image; red = over max_ratio,
    which the keypoint proposer skips)."""
    tiles = []
    for i, m in enumerate(masks):
        t = (rgb * 0.35).astype(np.uint8)
        t[m] = rgb[m]
        t = cv2.resize(t, None, fx=s, fy=s)
        big = m.mean() > max_ratio
        cv2.putText(
            t,
            f"{i}  {100 * m.mean():.1f}%",
            (4, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 64, 64) if big else (255, 255, 255),
            1,
        )
        tiles.append(
            cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        )
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.vstack(
        [np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)]
    )


def capture(d, a):
    """Frame packet (OmniManip's stage 1), then every mask in the scene from SAM (paper A.5)."""
    rgb, depth, _, packet, rmask = (
        run_packet(a.omni_run)
        if a.omni_run
        else S.sim_packet(a.sim)
        if a.sim
        else S.bag_packet(a.extracted, a.start)
        if a.bag
        else arm_packet(a.arm)
    )
    r = S.cli("sam", 120).call({"cmd": "everything", "rgb": rgb})
    save(rgb, d / "rgb.png")
    cv2.imwrite(str(d / "depth_mm.png"), np.round(depth * 1000).astype(np.uint16))
    np.savez_compressed(d / "masks.npz", masks=r["masks"], scores=r["scores"])
    save(masks_sheet(rgb, r["masks"]), d / "masks.png")
    rmask = np.zeros(depth.shape, bool) if rmask is None else rmask
    cv2.imwrite(str(d / "robot_mask.png"), rmask.astype(np.uint8) * 255)
    dump(packet, d / "packet.json")
    print(len(r["masks"]), "SAM masks")


def keypoints(d, a):
    """ReKep's keypoint proposal on the SAM masks; each keypoint keeps the mask it came from (its rigid group)."""
    rgb, depth, K, packet, masks, rmask, T = frame(d)
    cfg = C.config(*C.workspace(packet))
    kp = C.proposer(cfg)
    # k-means needs at least k points per mask; masks at least ROBOT_SHARE the robot's are the arm, not the scene;
    # groups stay indices into masks.npz
    n = masks.sum((1, 2))
    robot = (masks & rmask).sum((1, 2)) >= ROBOT_SHARE * np.maximum(n, 1)
    keep = np.flatnonzero(
        (n >= cfg["keypoint_proposer"]["num_candidates_per_mask"]) & ~robot
    )
    kp.behind = C.occluded(depth)
    kps, img = kp.get_keypoints(rgb, C.points(depth, K, T), masks[keep])
    save(img, d / "keypoints.png")
    dump(
        {"positions": kps, "pixels": kp.pixels, "groups": keep[kp.groups]},
        d / "keypoints.json",
    )
    print(
        len(kps),
        "keypoints from",
        len(set(kp.groups.tolist())),
        "of",
        len(masks),
        "masks",
    )


def unloadable(p):
    """{stage function: names it uses that ReKep's loader (utils.load_functions_from_txt) doesn't give it}. The loader
    runs each stage{N}_{subgoal,path}_constraints.txt with only np and get_grasping_cost_by_keypoint_idx, so a helper
    the VLM wrote beside the stage functions (its parser files it apart, e.g. _on_board_constraints.txt) is missing."""
    given = {"np", "get_grasping_cost_by_keypoint_idx", *dir(builtins)}
    bad = {}
    for f in sorted(p.glob("stage*_constraints.txt")):
        fns = {}
        exec(f.read_text(), {"np": np}, fns)  # as the loader does; defines only
        for name, fn in fns.items():
            codes, used = [fn.__code__], set()
            while codes:  # the function and any lambda or inner function in it
                c = codes.pop()
                used |= {
                    i.argval
                    for i in dis.get_instructions(c)
                    if i.opname in ("LOAD_GLOBAL", "LOAD_NAME")
                }
                codes += [k for k in c.co_consts if isinstance(k, types.CodeType)]
            if used - given:
                bad[name] = sorted(used - given)
    return bad


def carried(d, meta, own_mask=False):
    """What each held stage can move, and the constraints it can't satisfy. A grasp carries the keypoints of its
    keypoint's object (rekep/DEVIATIONS.md row 3: its largest SAM mask, or with own_mask the mask it was proposed
    from), as execute does. A constraint of a stage
    holding it (after the grasp stage, up to its release) that no rigid motion of those keypoints and the gripper
    changes, but that the capture keypoints violate, stays violated whatever the robot does.
    -> ({grasp keypoint: carried keypoints}, [(stage, function, value at capture, carried keypoints)])."""
    _, _, _, packet, masks, _, _ = frame(d)
    kp = json.loads((d / "keypoints.json").read_text())
    K0, px = np.array(kp["positions"]), kp["pixels"]
    ratio = C.config(*C.workspace(packet))["keypoint_proposer"]["max_mask_ratio"]
    obj = C.objects(masks, px, ratio, kp["groups"] if own_mask else None)
    rng = np.random.default_rng(0)
    moves = [  # rigid motions about the grasp keypoint: 5 cm, 30 deg
        (
            Rotation.from_rotvec(rng.normal(size=3) * 0.3).as_matrix(),
            rng.normal(size=3) * 0.05,
        )
        for _ in range(4)
    ]
    carry, unmovable = {}, []
    for g_stage, g in enumerate(meta["grasp_keypoints"], 1):
        if g == -1:
            continue
        on = C.on_object(masks[obj[g]], px)
        carry[g] = on
        rel = [
            s
            for s, k in enumerate(meta["release_keypoints"], 1)
            if k == g and s >= g_stage
        ]
        for s in range(g_stage + 1, min(rel + [meta["num_stages"]]) + 1):
            for kind in ("subgoal", "path"):
                f = d / "program" / f"stage{s}_{kind}_constraints.txt"
                for fn in (
                    load_functions_from_txt(str(f), lambda i: 0.0) if f.exists() else []
                ):
                    v0 = float(fn(K0[g], K0))
                    moved = []
                    for Rm, t in moves:
                        K = K0.copy()
                        K[on] = (K0[on] - K0[g]) @ Rm.T + K0[g] + t
                        moved.append(float(fn(K0[g] + t, K)))
                    if v0 > 0 and np.allclose(moved, v0, atol=1e-6):
                        unmovable.append((s, fn.__name__, round(v0, 3), on))
    return carry, unmovable


def program(d, a):
    """ReKep's constraint generation: its prompt template and parser, our VLM."""
    png = (d / "keypoints.png").read_bytes()
    template = PROMPT.read_text()
    assert template.count(USE_NOTE) == template.count(LOCATION_NOTE) == 1, (
        "ReKep's prompt template changed"
    )
    prompt = (
        template.replace(USE_NOTE, USE_NOTE + SELF_CONTAINED)
        .replace(LOCATION_NOTE, LOCATION_NOTE + ON_SURFACE)
        .format(instruction=a.task)
    )
    r = litellm.completion(
        model=VLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + base64.b64encode(png).decode()
                        },
                    },
                ],
            }
        ],
        reasoning_effort=VLM_REASONING,
    )
    assert isinstance(r, litellm.ModelResponse)
    out = r.choices[0].message.content  # type: ignore[union-attr]
    p = d / "program"
    p.mkdir(exist_ok=True)
    (p / "prompt.txt").write_text(prompt)
    (p / "output_raw.txt").write_text(out)
    ConstraintGenerator._parse_and_save_constraints(None, out, str(p))  # type: ignore[arg-type]
    kp = json.loads((d / "keypoints.json").read_text())
    meta = {
        "task": a.task,
        "init_keypoint_positions": kp["positions"],
        "num_keypoints": len(kp["positions"]),
        "vlm": {
            "model": VLM_MODEL,
            "returned_model": r.model,
            "reasoning_effort": VLM_REASONING,
        },
        **ConstraintGenerator._parse_other_metadata(None, out),  # type: ignore[arg-type]
    }
    dump(meta, p / "metadata.json")
    print(json.dumps({k: v for k, v in meta.items() if k != "init_keypoint_positions"}))
    bad = unloadable(p)
    if bad:
        raise RuntimeError(
            f"program: the stage functions use names ReKep's loader doesn't provide (only np and "
            f"get_grasping_cost_by_keypoint_idx), so execute would fail: {bad}; see {p / 'output_raw.txt'}"
        )
    carry, unmovable = carried(d, meta, a.own_mask)
    for g, on in carry.items():
        print(f"program: grasping keypoint {g} carries keypoints {on}")
    for s, name, v, on in unmovable:
        print(
            f"WARNING program: stage {s}'s {name} is {v} at capture and no motion of the held keypoints {on} or "
            f"the gripper changes it, so it stays violated (a keypoint it needs isn't on the grasped object?)"
        )


def preview(d, a):
    """The program open loop on the captured frame: each stage's subgoal and path from ReKep's solvers, executed
    as main.py does (grasp: back off grasp_depth / 2, then in grasp_depth; the held object's keypoints ride with
    the end effector), with no tracking. preview.png: keypoints.png with each stage's path, its solved end-effector
    point (cross) and the gripper where the stage ends (at the grasp itself for a grasp stage), beside top and side
    views of the same."""
    rgb, depth, K, packet, masks, rmask, T_bc = frame(d)
    kp = json.loads((d / "keypoints.json").read_text())
    meta = json.loads((d / "program" / "metadata.json").read_text())
    lo, hi = C.workspace(packet)
    cfg = C.config(lo, hi)
    P = C.points(depth, K, T_bc)
    q = np.array(packet["joints"]["q"])
    ik = C.IK(q)
    sub = SubgoalSolver(cfg["subgoal_solver"], ik, q)
    path = PathSolver(cfg["path_solver"], ik, q)
    kps, px = np.array(kp["positions"], float), np.array(kp["pixels"])
    # the held object's mask: keypoints whose pixel lies in it ride with the end effector (rekep/DEVIATIONS.md)
    state = {"held": np.zeros_like(rmask)}
    on_held = lambda: state["held"][px[:, 0], px[:, 1]]
    grasp_cost = lambda i: float(
        not on_held()[i]
    )  # utils.get_callable_grasping_cost_fn
    fns = {
        s: {
            t: load_functions_from_txt(
                f
                if (f := d / "program" / f"stage{s}_{t}_constraints.txt").exists()
                else None,
                grasp_cost,
            )
            for t in ("subgoal", "path")
        }
        for s in range(1, meta["num_stages"] + 1)
    }
    pose, held_pts, report, drawn = C.ee_pose(q), np.zeros((0, 3)), [], []
    kps0 = kps.copy()
    img = rgb_of(d, "keypoints.png")
    cam_T_base = np.linalg.inv(T_bc)
    for s in range(1, meta["num_stages"] + 1):
        is_grasp, is_release = (
            meta["grasp_keypoints"][s - 1] != -1,
            meta["release_keypoints"][s - 1] != -1,
        )
        movable = np.r_[True, on_held()]
        keys = np.vstack([pose[:3], kps])
        scene = P[(depth > 0) & ~rmask & ~state["held"]]
        sdf = C.sdf_voxels(
            scene, lo, hi, cfg["main"]["sdf_voxel_size"], C.table(packet)
        )
        cpts = np.vstack([C.gripper_points(pose), held_pts])
        goal, gd = sub.solve(
            pose,
            keys,
            movable,
            fns[s]["subgoal"],
            fns[s]["path"],
            sdf,
            cpts,
            is_grasp,
            q,
            from_scratch=True,
        )
        solved = goal.copy()
        if is_grasp:
            goal[:3] += Rotation.from_quat(goal[3:]).as_matrix() @ [
                -cfg["main"]["grasp_depth"] / 2,
                0,
                0,
            ]
        ctrl, pd = path.solve(
            pose, goal, keys, movable, fns[s]["path"], sdf, cpts, q, from_scratch=True
        )
        full = np.vstack([pose, ctrl])
        n = get_linear_interpolation_steps(
            full[0],
            full[-1],
            cfg["main"]["interpolate_pos_step_size"],
            cfg["main"]["interpolate_rot_step_size"],
        )
        dense = spline_interpolate_poses(full, n)
        report.append(
            {
                "stage": s,
                "subgoal": goal,
                "subgoal_debug": gd,
                "path_control": ctrl,
                "path_debug": pd,
                "dense": dense,
            }
        )
        print(
            f"stage {s}: subgoal {gd['msg']} ({gd['solve_time']:.1f} s) | path {pd['msg']} ({pd['solve_time']:.1f} s)"
        )
        # execute: the held object's keypoints and points ride with the end effector
        D = C.mat(goal) @ np.linalg.inv(C.mat(pose))
        if state["held"].any():
            m = on_held()
            kps[m] = kps[m] @ D[:3, :3].T + D[:3, 3]
            held_pts = held_pts @ D[:3, :3].T + D[:3, 3]
        pose, q = goal, ik.solve(C.mat(goal), 100, q).cspace_position
        if is_grasp:  # main._execute_grasp_action, then the keypoint's object is held
            pose = pose.copy()
            pose[:3] += Rotation.from_quat(pose[3:]).as_matrix() @ [
                cfg["main"]["grasp_depth"],
                0,
                0,
            ]
            q = ik.solve(C.mat(pose), 100, q).cspace_position
            state["held"] = masks[
                C.objects(
                    masks,
                    px,
                    cfg["keypoint_proposer"]["max_mask_ratio"],
                    kp["groups"] if a.own_mask else None,
                )[meta["grasp_keypoints"][s - 1]]
            ]
            held_pts = P[state["held"] & (depth > 0)]
        if is_release:
            state["held"], held_pts = np.zeros_like(rmask), np.zeros((0, 3))
        # the path, then (grasp) the move in to the grasp; the solved point; the gripper where the stage ends
        drawn.append(
            (
                np.vstack([dense[:, :3], pose[None, :3]]),
                solved[:3],
                C.gripper_points(pose)[::40],
            )
        )
    ok = depth > 0
    views = ortho_views(P[ok][::7], rgb[ok][::7], drawn, kps0)
    project = lambda X: viz.project(K, cam_T_base, X)
    img = np.hstack([draw(img, project, drawn, kps0, numbers=False), views])
    save(img, d / "preview.png")
    dump(report, d / "preview.json")


COLORS = [(255, 64, 64), (64, 200, 64), (64, 128, 255), (255, 160, 0)]


def draw(img, f, drawn, kps, numbers=True):
    """Each stage's path (line), solved end-effector point (cross) and end gripper (dots), mapped to pixels by f;
    keypoint numbers if `numbers`."""
    for s, (path, solved, grip) in enumerate(drawn):
        c = COLORS[s % 4]
        cv2.polylines(img, [f(path).astype(int).reshape(-1, 1, 2)], False, c, 2)
        for x, y in f(grip).astype(int):
            cv2.circle(img, (int(x), int(y)), 1, c, -1)
        x, y = f(solved[None])[0].astype(int)
        cv2.drawMarker(img, (int(x), int(y)), c, cv2.MARKER_CROSS, 12, 2)
    if numbers:
        for i, (x, y) in enumerate(f(kps).astype(int)):
            cv2.putText(
                img,
                str(i),
                (int(x) - 4, int(y) + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (200, 0, 0),
                1,
            )
    return img


def ortho_views(P, colors, drawn, kps, size=480):
    """Top view (y right, x down: toward the camera) and side view (x right, z up) of the scene points, keypoints
    and the stages, at one scale around the keypoints and paths."""
    X = np.vstack([kps] + [p for p, _, _ in drawn])
    c, r = (X.min(0) + X.max(0)) / 2, (X.max(0) - X.min(0)).max() / 2 + 0.1
    out = []
    for name, h, v, vs, depth_axis in (("top", 1, 0, 1, 2), ("side", 0, 2, -1, 1)):
        f = lambda X, h=h, v=v, vs=vs: (
            np.c_[(X[:, h] - c[h] + r), (vs * (X[:, v] - c[v]) + r)] / (2 * r) * size
        )
        img = np.full((size, size, 3), 255, np.uint8)
        o = np.argsort(
            P[:, depth_axis] * (1 if name == "top" else -1)
        )  # nearer the viewer drawn last
        uv = f(P[o]).astype(int)
        m = np.all((uv >= 0) & (uv < size), axis=1)
        img[uv[m, 1], uv[m, 0]] = colors[o][m]
        draw(img, f, drawn, kps)
        cv2.putText(img, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        out.append(
            cv2.copyMakeBorder(
                img[:, :-2], 0, 0, 2, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
        )
    return np.hstack(out)


def execute(d, a):
    """ReKep's closed loop (rekep/loop.py) on the arm server --arm, from this run's keypoints and program."""
    from . import loop

    _, _, _, packet, masks, _, _ = frame(d)
    cfg = C.config(*C.workspace(packet))
    cfg["main"]["constraint_tolerance"] = a.backtrack_tol
    cfg["main"]["action_steps_per_iter"] = a.steps_per_solve
    import subgoal_solver

    subgoal_solver.POSE_REG = a.pose_reg
    kp = json.loads((d / "keypoints.json").read_text())
    loop.execute(d, a, cfg, packet, masks, kp, C.proposer(cfg))


def main():
    ap = argparse.ArgumentParser()
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--out", help="runs root; the run goes to <out>/rekep_<timestamp>"
    )
    where.add_argument(
        "--run", help="an existing run dir, to continue (--from) or execute"
    )
    ap.add_argument("--task", default="Pour tea into the cup")
    ap.add_argument(
        "--plan",
        action="store_true",
        help="stop before execute (planning only, no motion)",
    )
    ap.add_argument(
        "--preview",
        action="store_true",
        help="also run the open-loop preview (every stage's solves on the captured frame, ~1 min); --from preview runs it too",
    )
    ap.add_argument(
        "--speed", type=float, default=0.1, help="fraction of the UR5e joint limits"
    )
    ap.add_argument(
        "--pose-reg",
        type=float,
        default=1.0,
        help="weight of the sub-goal's stay-near-the-current-pose cost (ReKep's 1.0; higher keeps the hand's orientation)",
    )
    ap.add_argument(
        "--steps-per-solve",
        type=int,
        default=5,
        help="actions run between re-solves (ReKep's action_steps_per_iter, 5)",
    )
    ap.add_argument(
        "--backtrack-tol",
        type=float,
        default=0.2,
        help="a path constraint above this sends the loop back a stage (ReKep's constraint_tolerance; paper: > 0, "
        "code: 0.10; rekep/DEVIATIONS.md row 9)",
    )
    ap.add_argument(
        "--grasp-extra-depth",
        type=float,
        default=0.0,
        help="TEMPORARY: m to move the chosen grasp further along its approach than AnyGrasp's",
    )
    ap.add_argument(
        "--top-down-deg",
        type=float,
        default=None,
        help="grasps only within this many degrees of straight down the table's normal (AnyGrasp steered, as OmniManip's)",
    )
    ap.add_argument(
        "--no-tracking",
        action="store_true",
        help="execute without the point tracker: the planning frame's keypoints, the held object's riding with the gripper",
    )
    ap.add_argument(
        "--ride-held",
        action="store_true",
        help="the held object's keypoints only ride with the gripper (default: corrected by the point tracker where it "
        "matches them with the arm at rest within 5 cm of the gripper's prediction; rekep/DEVIATIONS.md row 10)",
    )
    ap.add_argument(
        "--occlusion-hold",
        action="store_true",
        help="execute: a keypoint covered on a frame (on the robot's pixels, or 2 cm or more behind the frame's depth "
        "there) keeps its position instead of matching what lies near it",
    )
    ap.add_argument(
        "--own-mask",
        action="store_true",
        help="a keypoint's object (what a grasp of it carries) is the SAM mask it was proposed from, not the largest "
        "SAM mask holding its pixel (rekep/DEVIATIONS.md row 3); pass it to program, preview and execute alike",
    )
    ap.add_argument(
        "--sim-mesh-grasps",
        action="store_true",
        help="SIM ONLY: OmniManip's privileged antipodal grasps on the grasped object's ground-truth mesh instead of AnyGrasp",
    )
    ap.add_argument("--from", dest="start_stage", choices=STAGES, default=STAGES[0])
    ap.add_argument(
        "--skip", nargs="*", choices=STAGES, default=[], help="stages not to run"
    )
    off = ap.add_argument_group(
        "offline frame sources (default: the live arm server, SIDECARS['rekep_arm'])"
    )
    off.add_argument(
        "--bag",
        action="store_true",
        help="the extracted bag's frame (--extracted, --start)",
    )
    off.add_argument("--extracted", default="extracted", help="extract_bag output")
    off.add_argument(
        "--start", type=int, default=58, help="first bag frame of the packet"
    )
    off.add_argument("--sim", default=None, help="a sim/capture.py frame dir")
    off.add_argument(
        "--omni-run", default=None, help="an OmniManip run dir: its captured frame"
    )
    a = ap.parse_args()
    a.arm = f"tcp://{HOST}:{SIDECARS['rekep_arm']}"
    offline = a.bag or a.sim or a.omni_run
    d = (
        Path(a.run)
        if a.run
        else Path(a.out) / f"rekep_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    d.mkdir(parents=True, exist_ok=True)
    print("run:", d, flush=True)
    times = {}
    for st in STAGES[STAGES.index(a.start_stage) :]:
        if (
            st not in a.skip
            and (st != "execute" or not (a.plan or offline))
            and (st != "preview" or a.preview or a.start_stage == st)
        ):
            t0 = time.time()
            globals()[st](d, a)
            times[st] = round(time.time() - t0, 1)
            print(f"[time] {st}: {times[st]} s", flush=True)
    print(f"[time] total: {sum(times.values()):.1f} s {times}", flush=True)
    (d / "times.json").write_text(json.dumps(times))
    if a.plan and not offline:
        print(
            f"execute: .venv/bin/python -m rekep.run --run {d.resolve()} --from execute",
            flush=True,
        )


if __name__ == "__main__":
    main()
