"""Minimal, dependency-light BVH reader/writer helpers and forward kinematics."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Joint:
    name: str
    parent: int
    offset: np.ndarray
    channels: list = field(default_factory=list)
    end_site: np.ndarray | None = None


@dataclass
class Motion:
    joints: list
    frames: np.ndarray          # (F, total_channels)
    frame_time: float

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time if self.frame_time > 0 else 30.0

    @property
    def names(self):
        return [j.name for j in self.joints]

    @property
    def parents(self):
        return [j.parent for j in self.joints]


def read(path) -> Motion:
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    head, _, motion = text.partition('MOTION')
    tokens = head.split()
    joints: list[Joint] = []
    stack: list[int] = []
    i = 0
    pending_end = False
    while i < len(tokens):
        tok = tokens[i]
        if tok in ('ROOT', 'JOINT'):
            name = tokens[i + 1]
            joints.append(Joint(name, stack[-1] if stack else -1, np.zeros(3)))
            i += 2
            continue
        if tok == 'End':
            pending_end = True
            i += 2
            continue
        if tok == '{':
            stack.append(-2 if pending_end else len(joints) - 1)
            i += 1
            continue
        if tok == '}':
            top = stack.pop()
            if top == -2:
                pending_end = False
            i += 1
            continue
        if tok == 'OFFSET':
            off = np.array([float(t) for t in tokens[i + 1:i + 4]])
            if pending_end:
                parent = next(s for s in reversed(stack) if s >= 0)
                joints[parent].end_site = off
            else:
                joints[-1].offset = off
            i += 4
            continue
        if tok == 'CHANNELS':
            n = int(tokens[i + 1])
            joints[-1].channels = tokens[i + 2:i + 2 + n]
            i += 2 + n
            continue
        i += 1
    lines = [l for l in motion.strip().splitlines() if l.strip()]
    count = int(re.search(r'Frames:\s*(\d+)', lines[0]).group(1))
    frame_time = float(re.search(r'Frame Time:\s*([0-9.eE+-]+)', lines[1]).group(1))
    data = np.array([[float(v) for v in l.split()] for l in lines[2:2 + count]], dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(len(data), -1)
    return Motion(joints, data, frame_time)


def _axis_matrix(axis: str, degrees: np.ndarray) -> np.ndarray:
    r = np.radians(degrees)
    c, s = np.cos(r), np.sin(r)
    m = np.zeros(r.shape + (3, 3))
    if axis == 'X':
        m[..., 0, 0] = 1; m[..., 1, 1] = c; m[..., 1, 2] = -s; m[..., 2, 1] = s; m[..., 2, 2] = c
    elif axis == 'Y':
        m[..., 1, 1] = 1; m[..., 0, 0] = c; m[..., 0, 2] = s; m[..., 2, 0] = -s; m[..., 2, 2] = c
    else:
        m[..., 2, 2] = 1; m[..., 0, 0] = c; m[..., 0, 1] = -s; m[..., 1, 0] = s; m[..., 1, 1] = c
    return m


def forward_kinematics(motion: Motion):
    """Return world rotations (F,J,3,3) and world positions (F,J,3)."""
    F = len(motion.frames)
    J = len(motion.joints)
    rot = np.zeros((F, J, 3, 3))
    pos = np.zeros((F, J, 3))
    col = 0
    for j, joint in enumerate(motion.joints):
        local_t = np.tile(joint.offset, (F, 1)).astype(np.float64)
        local_r = np.tile(np.eye(3), (F, 1, 1))
        for ch in joint.channels:
            values = motion.frames[:, col]
            col += 1
            axis = ch[0].upper()
            if ch.lower().endswith('position'):
                local_t[:, 'XYZ'.index(axis)] = values
            else:
                local_r = local_r @ _axis_matrix(axis, values)
        if joint.parent < 0:
            rot[:, j] = local_r
            pos[:, j] = local_t
        else:
            p = joint.parent
            rot[:, j] = rot[:, p] @ local_r
            pos[:, j] = pos[:, p] + np.einsum('fij,fj->fi', rot[:, p], local_t)
    return rot, pos


def rename_joints(src, dst, prefix: str = 'mixamorig:', strip_existing=True):
    """Copy a BVH while prefixing joint names (e.g. Mixamo 'mixamorig:Hips')."""
    text = Path(src).read_text(encoding='utf-8', errors='replace')

    def sub(match):
        name = match.group(2)
        if strip_existing and ':' in name:
            name = name.split(':', 1)[1]
        return f'{match.group(1)}{prefix}{name}'

    head, sep, tail = text.partition('MOTION')
    head = re.sub(r'(\b(?:ROOT|JOINT)\s+)(\S+)', sub, head)
    Path(dst).write_text(head + sep + tail, encoding='utf-8')
    return Path(dst)


def scale_bvh(src, dst, factor: float):
    """Uniformly scale offsets and translation channels (e.g. metres -> cm)."""
    motion = read(src)
    text = Path(src).read_text(encoding='utf-8', errors='replace')
    head, _, _ = text.partition('MOTION')

    def off(match):
        vals = [float(v) * factor for v in match.group(1).split()]
        return 'OFFSET ' + ' '.join(f'{v:.6f}' for v in vals)

    head = re.sub(r'OFFSET\s+([-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+)', off, head)
    frames = motion.frames.copy()
    col = 0
    for joint in motion.joints:
        for ch in joint.channels:
            if ch.lower().endswith('position'):
                frames[:, col] *= factor
            col += 1
    body = '\n'.join(' '.join(f'{v:.6f}' for v in row) for row in frames)
    Path(dst).write_text(f'{head}MOTION\nFrames: {len(frames)}\nFrame Time: {motion.frame_time:.8f}\n{body}\n',
                         encoding='utf-8')
    return Path(dst)
