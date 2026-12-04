"""ReKep's point tracker (paper A.7) on our one camera: DINOv2 features as in keypoint proposal (A.5); each keypoint's
reference feature is the mean feature of the points within 2 cm of it, fixed for the task; each frame, the 100 pixels
most cosine-similar to it (at least 0.6), outliers rejected by median deviation (m = 2), their mean point; a uniform
filter over the last 10 positions. A keypoint only matches points within GATE of its last position (the paper
searches the whole image; alike parts of other objects, e.g. a cup's handle for a teapot's, pulled keypoints onto
them), and never the robot's pixels (`robot`: the arm and gripper, as the scene SDF leaves them out), which carried
keypoints the arm covered away with it. The held object's keypoints ride with the gripper (rekep/loop.py; hidden in
its fingers, they are lost here), unless --ride-held corrected by this frame's matches (`latest`) that agree with it; on
release they restart where the gripper left them (`place`)."""

import threading
from collections import deque

import numpy as np
import torch

from . import core as C

REF_RADIUS, TOP, MIN_SIM, M_DEV, WINDOW = 0.02, 100, 0.6, 2.0, 10  # paper A.7
GATE = 0.10  # m


class Tracker:
    def __init__(self, proposer, K, T_base_cam):
        self.kp, self.K, self.T = (
            proposer,
            np.asarray(K, float),
            np.asarray(T_base_cam, float),
        )

    def _features(self, rgb, depth, robot):
        """Unit DINOv2 features and base_link points of the pixels with depth, not on the robot."""
        t, _, _, _, info = self.kp._preprocess(rgb, None, [])
        F = self.kp._get_features(t, info)
        keep = (depth > 0) & ~robot
        ok = torch.from_numpy(keep.reshape(-1)).to(F.device)
        return torch.nn.functional.normalize(F[ok].float(), dim=-1), C.points(
            depth, self.K, self.T
        )[keep]

    def start(self, rgb, depth, robot, keypoints):
        F, P = self._features(rgb, depth, robot)
        refs = []
        for k in np.asarray(keypoints, float):
            d = np.linalg.norm(P - k, axis=1)
            sel = np.flatnonzero(d <= REF_RADIUS)
            sel = (
                sel if len(sel) else [int(np.argmin(d))]
            )  # no depth within 2 cm: the nearest point's
            refs.append(F[torch.as_tensor(sel, device=F.device)].mean(0))
        self.ref = torch.nn.functional.normalize(torch.stack(refs), dim=-1)
        self.hist = deque([np.asarray(keypoints, float)], maxlen=WINDOW)
        self.lock = threading.Lock()
        self.t, self.hit = (
            0.0,
            np.zeros(len(self.hist[0]), bool),
        )  # the latest frame's time, its matched keypoints
        return self.positions()

    def place(self, idx, positions):
        """Keypoints idx are at positions now (a released object's, where the gripper left it)."""
        with self.lock:
            for h in self.hist:
                h[idx] = positions

    @torch.inference_mode()
    def update(self, rgb, depth, robot, t):
        """The frame at time t."""
        F, P = self._features(rgb, depth, robot)
        with self.lock:
            self.t = t
            return self._match(F, P)

    def latest(self):
        """The latest frame's time, which keypoints matched on it, and their (unfiltered) positions there."""
        with self.lock:
            return self.t, self.hit.copy(), self.hist[-1].copy()

    def _match(self, F, P):
        sim = F @ self.ref.T  # pixels x keypoints
        far = (
            torch.cdist(
                torch.from_numpy(P).to(sim), torch.from_numpy(self.hist[-1]).to(sim)
            )
            > GATE
        )
        sim = sim.masked_fill(far, -torch.inf)
        val, idx = sim.topk(min(TOP, len(F)), dim=0)
        val, idx = val.cpu().numpy(), idx.cpu().numpy()
        now, self.hit = self.hist[-1].copy(), np.zeros(sim.shape[1], bool)
        for k in range(sim.shape[1]):
            pts = P[idx[val[:, k] >= MIN_SIM, k]]
            self.hit[k] = len(pts) > 0
            if len(pts):
                dev = np.linalg.norm(pts - np.median(pts, 0), axis=1)
                mdev = np.median(dev)
                now[k] = pts[dev <= M_DEV * mdev].mean(0) if mdev > 0 else pts.mean(0)
        self.hist.append(now)  # a keypoint with no match keeps its last position
        return self.positions()

    def positions(self):
        return np.mean(self.hist, axis=0)
