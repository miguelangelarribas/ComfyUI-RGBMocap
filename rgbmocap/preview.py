"""Draw an exported skeleton (front + side orthographic views) as image frames."""
from __future__ import annotations

import numpy as np

from . import bvh

COLORS = {'Left': (60, 140, 255), 'Right': (255, 90, 70)}


def _color(name):
    for key, value in COLORS.items():
        if key in name:
            return value
    return (235, 235, 235)


def _line(img, a, b, color, thickness):
    try:
        import cv2
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thickness, cv2.LINE_AA)
        return
    except ImportError:
        pass
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1))
    xs = np.linspace(a[0], b[0], n).astype(int)
    ys = np.linspace(a[1], b[1], n).astype(int)
    h, w = img.shape[:2]
    for dx in range(-(thickness // 2), thickness // 2 + 1):
        for dy in range(-(thickness // 2), thickness // 2 + 1):
            x, y = xs + dx, ys + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            img[y[ok], x[ok]] = color


def render(bvh_path, size=512, max_frames=0, frame_step=1, background=(28, 28, 32), follow_root=False):
    """Return float32 array (F, size, 2*size, 3) in 0..1 (ComfyUI IMAGE)."""
    motion = bvh.read(bvh_path)
    _, pos = bvh.forward_kinematics(motion)
    pos = pos[::max(1, frame_step)]
    if max_frames and len(pos) > max_frames:
        pos = pos[:max_frames]
    names, parents = motion.names, motion.parents
    if follow_root:
        pos = pos - pos[:, :1] * np.array([1, 0, 1])
    lo = pos.reshape(-1, 3).min(0)
    hi = pos.reshape(-1, 3).max(0)
    span = float(max(hi[1] - lo[1], hi[0] - lo[0], hi[2] - lo[2], 1e-3)) * 1.15
    centre = (lo + hi) / 2
    scale = size / span
    frames = np.empty((len(pos), size, size * 2, 3), dtype=np.uint8)
    grid = np.array(background, dtype=np.uint8)
    floor_y = lo[1]
    for f in range(len(pos)):
        img = np.empty((size, size * 2, 3), dtype=np.uint8)
        img[:] = grid
        for view, (axis, off) in enumerate(((0, 0), (2, size))):
            def project(p):
                return (off + size / 2 + (p[axis] - centre[axis]) * scale * (1 if axis == 0 else -1),
                        size / 2 - (p[1] - centre[1]) * scale)
            fy = project(np.array([centre[0], floor_y, centre[2]]))[1]
            _line(img, (off + 4, fy), (off + size - 4, fy), (70, 70, 78), 1)
            for j, p in enumerate(parents):
                if p < 0:
                    continue
                _line(img, project(pos[f, p]), project(pos[f, j]), _color(names[j]),
                      2 if any(k in names[j] for k in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')) else 4)
        _line(img, (size, 0), (size, size - 1), (90, 90, 96), 1)
        frames[f] = img
    return frames.astype(np.float32) / 255.0, motion.fps / max(1, frame_step)
