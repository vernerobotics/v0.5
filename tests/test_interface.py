# Copyright (c) 2026 Verne Labs, Inc.
# Licensed under the Verne V0.5 Model License. See LICENSE.

import numpy as np
import pytest

from verne import ActionChunk, ArmState, ArmTargets, Observation


def pose(x: float = 0.3) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    out[:3, 3] = [x, 0.1, 0.2]
    return out


def turn(angle: float, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    """A 4 x 4 turn of ``angle`` radians about ``axis``."""
    k = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    out = np.eye(4)
    out[:3, :3] = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    return out


def test_a_pose_must_be_a_rigid_transform():
    ArmState(pose().astype(np.float32), 0.5)
    with pytest.raises(ValueError, match="transposed"):
        ArmState(pose().T, 0.5)
    flipped = pose()
    flipped[:3, 1] *= -1
    with pytest.raises(ValueError, match="flipped"):
        ArmState(flipped, 0.5)
    with pytest.raises(ValueError, match="orthonormal"):
        ArmState(pose() @ np.diag([1.1, 1.0, 1.0, 1.0]), 0.5)
    with pytest.raises(ValueError):
        ArmState(np.full((4, 4), np.nan), 0.5)


def test_observation_checks_its_images():
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    obs = Observation(0.0, "pick", {"camera_1": image}, ArmState(pose(), 1.0))
    assert obs.images["camera_0"] is None and not obs.images["camera_1"].flags.writeable
    with pytest.raises(KeyError):
        Observation(0.0, "pick", {"camera_3": image}, ArmState(pose(), 1.0))
    with pytest.raises(ValueError, match="uint8"):
        Observation(0.0, "pick", {"camera_1": image.astype(np.float32)}, ArmState(pose(), 1.0))
    with pytest.raises(ValueError, match="no left arm"):
        Observation(0.0, "pick", {"camera_0": image}, ArmState(pose(), 1.0))


def test_hold_repeats_the_current_state():
    obs = Observation(2.0, "pick", {}, ArmState(pose(0.4), 0.7), ArmState(pose(-0.4), 0.2))
    held = ActionChunk.hold(obs, 6)
    np.testing.assert_allclose(held.timestamps, 2.0 + np.arange(1, 7) / 30)
    np.testing.assert_array_equal(held.left.pose, np.broadcast_to(pose(-0.4), (6, 4, 4)))
    np.testing.assert_allclose(held.right.gripper, 0.7)
    np.testing.assert_array_equal(held.base_pose, np.broadcast_to(np.eye(4), (6, 4, 4)))
    base = np.eye(4)
    base[:3, 3] = [1.0, 2.0, 0.0]
    moved = ActionChunk.hold(Observation(2.0, "pick", {}, obs.right, base_pose=base), 1)
    np.testing.assert_allclose(moved.right.pose[0], base @ pose(0.4))


def test_chunk_rows_must_agree():
    poses = np.broadcast_to(pose(), (3, 4, 4))
    with pytest.raises(ValueError, match="rows"):
        ActionChunk(np.arange(3.0), ArmTargets(poses, np.ones(3)), None, poses[:2], np.zeros(3))
    with pytest.raises(ValueError, match="rise"):
        ActionChunk(np.zeros(3), ArmTargets(poses, np.ones(3)), None, poses, np.zeros(3))


def test_a_blend_of_two_chunks_stays_orthonormal():
    times = 1.0 + np.arange(1, 9) / 30
    angles = np.linspace(0.0, 0.4, 8)
    running = ActionChunk(
        times,
        ArmTargets(np.stack([pose(0.3) @ turn(a, (1, 2, 3)) for a in angles]), np.ones(8)),
        ArmTargets(np.stack([pose(-0.3) @ turn(-a, (0, 1, 0)) for a in angles]), np.ones(8)),
        np.stack([turn(a) for a in angles]),
        np.zeros(8),
    )
    # The new plan turns each tool 30 degrees further, moves it, and closes the jaws.
    offset = turn(np.radians(30), (3, -1, 2))
    offset[:3, 3] = [0.05, -0.02, 0.03]
    new = ActionChunk(
        times,
        ArmTargets(running.right.pose @ offset, np.zeros(8)),
        ArmTargets(running.left.pose @ offset, np.zeros(8)),
        running.base_pose @ turn(0.2),
        np.full(8, 0.5),
    )
    fade = np.linspace(0.0, 1.0, 8)
    blended = running.blend(new, fade)
    for poses in (blended.right.pose, blended.left.pose, blended.base_pose):
        rot = poses[:, :3, :3]
        np.testing.assert_allclose(
            np.swapaxes(rot, 1, 2) @ rot, np.broadcast_to(np.eye(3), rot.shape), atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
    np.testing.assert_allclose(blended.right.pose[0], running.right.pose[0], atol=1e-12)
    np.testing.assert_allclose(blended.left.pose[-1], new.left.pose[-1], atol=1e-12)
    for a, b, out in (
        (running.right, new.right, blended.right),
        (running.left, new.left, blended.left),
    ):
        expected = (1.0 - fade[:, None]) * a.pose[:, :3, 3] + fade[:, None] * b.pose[:, :3, 3]
        np.testing.assert_allclose(out.pose[:, :3, 3], expected, atol=1e-12)
    np.testing.assert_allclose(blended.right.gripper, 1.0 - fade, atol=1e-6)
    np.testing.assert_allclose(blended.progress, 0.5 * fade, atol=1e-6)
    np.testing.assert_array_equal(blended.timestamps, times)
    np.testing.assert_allclose(blended.base_pose[:, 2, :3], np.broadcast_to([0, 0, 1], (8, 3)))
    same = running.blend(new, 0.5)
    np.testing.assert_allclose(same.right.gripper, 0.5)

    # The element-wise average of the same poses is not a rotation.
    with pytest.raises(ValueError, match=r"ArmTargets.pose\[\d\] is not orthonormal"):
        ArmTargets((running.right.pose + new.right.pose) / 2, np.ones(8))


def test_a_fade_into_a_new_chunk_starts_at_the_running_target():
    # As in docs/interface.md: `new` was planned without a prefix from an observation at
    # t = 0.6 s and arrived at t = 0.8 s. The robot runs `running` until then.
    running = ActionChunk(
        np.arange(1, 33) / 30,
        ArmTargets(np.stack([pose(0.3 + 0.01 * j) for j in range(32)]), np.ones(32)),
        None,
        np.broadcast_to(np.eye(4), (32, 4, 4)),
        np.zeros(32),
    )
    new_poses = np.stack([pose(0.5) @ turn(0.02 * j, (0, 1, 0)) for j in range(32)])
    new = ActionChunk(
        0.6 + np.arange(1, 33) / 30,
        ArmTargets(new_poses, np.zeros(32)),
        None,
        np.broadcast_to(np.eye(4), (32, 4, 4)),
        np.full(32, 0.5),
    )
    now = 0.8
    rows = new.timestamps[new.timestamps > now]
    fade = np.clip((rows - rows[0]) / 0.2, 0.0, 1.0)
    chunk = running.at(rows).blend(new.at(rows), fade)
    assert chunk.timestamps[0] > now and chunk.timestamps[-1] == new.timestamps[-1]
    np.testing.assert_allclose(chunk.right.pose[0], running.at(rows[0]).right.pose[0], atol=1e-12)
    after = rows >= rows[0] + 0.2
    np.testing.assert_allclose(chunk.right.pose[after], new.right.pose[-after.sum() :], atol=1e-9)
    # The fade ends before `running` ends.
    assert rows[0] + 0.2 <= running.timestamps[-1]


def test_blend_checks_its_inputs():
    times = np.arange(1, 4) / 30
    poses = np.broadcast_to(pose(), (3, 4, 4))
    chunk = ActionChunk(times, ArmTargets(poses, np.ones(3)), None, poses, np.zeros(3))
    with pytest.raises(TypeError, match="ActionChunk"):
        chunk.blend(chunk.right, 0.5)
    with pytest.raises(ValueError, match="2 rows, this chunk 3"):
        chunk.blend(chunk.at(times[:2]), 0.5)
    with pytest.raises(ValueError, match="same timestamps"):
        chunk.blend(ActionChunk(times + 0.01, chunk.right, None, poses, np.zeros(3)), 0.5)
    with pytest.raises(ValueError, match="same arms"):
        chunk.blend(ActionChunk(times, chunk.right, chunk.right, poses, np.zeros(3)), 0.5)
    for weight in (1.5, -0.5, [0.0, 0.5, 1.2]):
        with pytest.raises(ValueError, match="from 0 to 1"):
            chunk.blend(chunk, weight)
    with pytest.raises(ValueError, match="NaN"):
        chunk.blend(chunk, np.nan)
    with pytest.raises(ValueError, match=r"one number or \[3\]"):
        chunk.blend(chunk, [0.5, 0.5])
