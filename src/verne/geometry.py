# Copyright (c) 2026 Verne Labs, Inc.
# Licensed under the Verne V0.5 Model License. See LICENSE.
"""Rotations and poses: 6D rotations, nearest rotations, blends, and 4 x 4 and 9-value
poses.

A 4 x 4 pose ``T`` maps a point in the tool frame to the parent frame:
``p_parent = T @ [x, y, z, 1]``. The columns of its rotation ``R = T[:3, :3]`` are the tool
axes in the parent frame.

The 6D rotation is the first two rows of ``R``, row by row:
``[R[0, 0], R[0, 1], R[0, 2], R[1, 0], R[1, 1], R[1, 2]]``. A 9-value pose holds the
position in meters, then the 6D rotation.
"""

import numpy as np


def rot6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """``[..., 6]`` -> ``[..., 3, 3]``. The 6D vector holds the first two rows of the
    rotation matrix, row by row. Gram-Schmidt in the input dtype: row 0 is normalized,
    row 1 is made orthogonal to it and normalized, and row 2 is their cross product."""
    row0 = _unit(d6[..., :3])
    row1 = d6[..., 3:]
    row1 = _unit(row1 - np.sum(row0 * row1, axis=-1, keepdims=True) * row0)
    return np.stack((row0, row1, np.cross(row0, row1, axis=-1)), axis=-2)


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.maximum(np.linalg.norm(v, axis=-1), 1e-12)
    return v / np.expand_dims(norm, -1)


def matrix_to_rot6d(mat: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` -> ``[..., 6]``, the first two rows: ``mat[..., :2, :]`` flattened
    row by row."""
    return mat[..., :2, :].copy().reshape(mat.shape[:-2] + (6,))


def nearest_rotation(mat: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` -> the nearest rotation matrix, float64.

    A matrix that is not orthogonal to 1e-12 is replaced by ``U @ Vt`` of its SVD. The
    result then goes through a unit quaternion (Markley's method) and back.
    """
    return _from_quaternion(_to_quaternion(_orthogonal(mat)))


def blend_rotations(a: np.ndarray, b: np.ndarray, weight) -> np.ndarray:
    """The rotation ``weight`` of the way from ``a`` to ``b`` along the shortest arc
    (slerp), float64 ``[..., 3, 3]``.

    ``a`` and ``b`` are ``[..., 3, 3]`` rotation matrices. ``weight`` is from 0 (``a``) to 1
    (``b``), and it broadcasts against their batch shape. The angle from ``a`` changes at a
    constant rate with ``weight``. The result is orthonormal. Like `nearest_rotation`, each
    input that is not orthogonal is first replaced by its nearest rotation.

    Near 180 degrees apart, the shortest arc can change sides: two targets 0.002 degrees
    apart, one on each side of 180 degrees from ``a``, give midpoints 180 degrees apart.
    """
    w = _blend_weight(weight)[..., None]
    qa = _to_quaternion(_orthogonal(a))
    qb = _to_quaternion(_orthogonal(b))
    dot = np.sum(qa * qb, axis=-1, keepdims=True)
    # q and -q are the same rotation. The sign with a positive dot takes the shortest arc.
    qb = np.where(dot < 0.0, -qb, qb)
    angle = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    sin = np.sin(angle)
    near = sin < 1e-9
    sin = np.where(near, 1.0, sin)
    quat = np.where(near, 1.0 - w, np.sin((1.0 - w) * angle) / sin) * qa
    quat = quat + np.where(near, w, np.sin(w * angle) / sin) * qb
    return _from_quaternion(quat / np.linalg.norm(quat, axis=-1, keepdims=True))


def blend_poses(a: np.ndarray, b: np.ndarray, weight) -> np.ndarray:
    """The pose ``weight`` of the way from ``a`` to ``b``, float64 ``[..., 4, 4]``.

    The position blends linearly and the rotation with `blend_rotations`. ``weight`` is
    from 0 (``a``) to 1 (``b``), and it broadcasts against the batch shape of the poses.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w = _blend_weight(weight)[..., None]
    rot = blend_rotations(a[..., :3, :3], b[..., :3, :3], weight)
    out = np.zeros(rot.shape[:-2] + (4, 4))
    out[..., :3, :3] = rot
    out[..., :3, 3] = (1.0 - w) * a[..., :3, 3] + w * b[..., :3, 3]
    out[..., 3, 3] = 1.0
    return out


def _blend_weight(weight) -> np.ndarray:
    """``weight`` as float64. Raises unless every value is from 0 to 1."""
    w = np.asarray(weight, dtype=np.float64)
    if not np.isfinite(w).all():
        raise ValueError("weight holds a NaN or an infinite value. Give weights from 0 to 1.")
    if w.size and (w.min() < 0.0 or w.max() > 1.0):
        raise ValueError(f"weight must be from 0 to 1, got {w.min():.3g} to {w.max():.3g}")
    return w


def _orthogonal(mat: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` -> float64 copies, each matrix that is not orthogonal to 1e-12
    replaced by ``U @ Vt`` of its SVD."""
    m = np.array(mat, dtype=np.float64)
    det = np.linalg.det(m)
    if np.any(det <= 0):
        raise ValueError(
            f"a rotation matrix must have a positive determinant, got {np.min(det):.3g}: one "
            "axis is flipped, or the matrix is not a rotation"
        )
    gram = m @ np.swapaxes(m, -1, -2)
    skewed = ~np.all(np.isclose(gram, np.eye(3), rtol=1e-5, atol=1e-12), axis=(-2, -1))
    if skewed.any():
        u, _, vt = np.linalg.svd(m[skewed], full_matrices=False)
        m[skewed] = u @ vt
    return m


def _to_quaternion(m: np.ndarray) -> np.ndarray:
    """Orthogonal ``[..., 3, 3]`` -> unit quaternions ``[..., 4]``, x, y, z, w (Markley)."""
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    choice = np.argmax(np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], trace], -1), -1)
    cases = (
        (1 - trace + 2 * m[..., 0, 0], m[..., 1, 0] + m[..., 0, 1],
         m[..., 2, 0] + m[..., 0, 2], m[..., 2, 1] - m[..., 1, 2]),
        (m[..., 1, 0] + m[..., 0, 1], 1 - trace + 2 * m[..., 1, 1],
         m[..., 2, 1] + m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0]),
        (m[..., 2, 0] + m[..., 0, 2], m[..., 2, 1] + m[..., 1, 2],
         1 - trace + 2 * m[..., 2, 2], m[..., 1, 0] - m[..., 0, 1]),
        (m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
         m[..., 1, 0] - m[..., 0, 1], 1 + trace),
    )  # fmt: skip
    quat = np.empty(m.shape[:-2] + (4,))
    for index, case in enumerate(cases):
        quat = np.where((choice == index)[..., None], np.stack(case, axis=-1), quat)
    return quat / np.linalg.norm(quat, axis=-1, keepdims=True)


def _from_quaternion(quat: np.ndarray) -> np.ndarray:
    """Unit quaternions ``[..., 4]``, x, y, z, w -> rotation matrices ``[..., 3, 3]``."""
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    x2, y2, z2, w2 = x * x, y * y, z * z, w * w
    xy, zw, xz, yw, yz, xw = x * y, z * w, x * z, y * w, y * z, x * w
    elements = (
        x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw),
        2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw),
        2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2,
    )  # fmt: skip
    return np.stack(elements, axis=-1).reshape(quat.shape[:-1] + (3, 3))


def pose_to_matrix(pose: np.ndarray) -> np.ndarray:
    """``[..., 9]`` pose vectors -> float64 ``[..., 4, 4]``. The rotation is computed in
    the input dtype."""
    shape = pose.shape[:-1]
    rot = rot6d_to_matrix(pose[..., 3:9].reshape(-1, 6)).reshape(*shape, 3, 3)
    mat = np.zeros(shape + (4, 4))
    mat[..., :3, :3] = rot
    mat[..., :3, 3] = pose[..., :3]
    mat[..., 3, 3] = 1.0
    return mat


def matrix_to_pose(mat: np.ndarray) -> np.ndarray:
    """``[..., 4, 4]`` -> ``[..., 9]`` pose vectors of the nearest rotation."""
    shape = mat.shape[:-2]
    rot = nearest_rotation(mat[..., :3, :3].reshape(-1, 3, 3))
    return np.concatenate([mat[..., :3, 3], matrix_to_rot6d(rot).reshape(*shape, 6)], axis=-1)


def floor_pose(mat: np.ndarray) -> np.ndarray:
    """``[..., 4, 4]`` base poses -> float64 poses on the floor: the same x, y and yaw,
    z = 0, no roll or pitch."""
    mat = np.asarray(mat, dtype=np.float64)
    yaw = np.arctan2(mat[..., 1, 0], mat[..., 0, 0])
    out = np.zeros(mat.shape)
    out[..., 0, 0] = out[..., 1, 1] = np.cos(yaw)
    out[..., 1, 0] = np.sin(yaw)
    out[..., 0, 1] = -out[..., 1, 0]
    out[..., 2, 2] = out[..., 3, 3] = 1.0
    out[..., :2, 3] = mat[..., :2, 3]
    return out
