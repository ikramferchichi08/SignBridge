import json

import numpy as np

from src.extract_landmarks import FACE_START, build_sequence
from src.train_boost import (
    augment_dataset,
    augment_landmarks,
    make_features,
    softmax_np,
)
from src.train_gru import load_data

T = 32
N_POINTS = FACE_START + 4


def make_pts(n=6, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.normal(0, 0.5, size=(n, T, N_POINTS, 3)).astype(np.float32)
    mask = np.ones((n, T, 4), dtype=bool)
    pts[:, :, 25:46] = 0.0       # left hand never detected
    mask[:, :, 1] = False
    return pts, mask


def test_no_change_when_all_jitters_are_zero():
    pts, mask = make_pts()
    out, new_mask = augment_landmarks(pts, mask, np.random.default_rng(1),
                                      rot_deg=0, scale=0, speed=0)
    assert np.allclose(out, pts, atol=1e-5)
    assert np.array_equal(new_mask, mask)


def test_augmentation_changes_the_clip_but_keeps_missing_parts_at_zero():
    pts, mask = make_pts()
    out, new_mask = augment_landmarks(pts, mask, np.random.default_rng(1))
    assert out.shape == pts.shape and new_mask.shape == mask.shape
    assert not np.allclose(out, pts)
    assert np.all(out[:, :, 25:46] == 0)      # missing left hand stays zero
    assert not new_mask[:, :, 1].any()
    assert not np.isnan(out).any()


def test_rotation_and_scale_keep_distances_in_range():
    pts, mask = make_pts()
    out, _ = augment_landmarks(pts, mask, np.random.default_rng(2), rot_deg=12, scale=0.1, speed=0)
    ratio = np.linalg.norm(out[..., :2], axis=-1) / np.maximum(np.linalg.norm(pts[..., :2], axis=-1), 1e-6)
    ok = np.linalg.norm(pts[..., :2], axis=-1) > 0.05
    assert 0.85 < np.median(ratio[ok]) < 1.15


def test_augment_dataset_returns_copies_with_source_index():
    pts, mask = make_pts(n=5)
    p, m, src = augment_dataset(pts, mask, copies=3, seed=0)
    assert p.shape == (15, T, N_POINTS, 3) and m.shape == (15, T, 4)
    assert src.tolist() == list(range(5)) * 3
    p2, _, _ = augment_dataset(pts, mask, copies=3, seed=0)
    assert np.allclose(p, p2)  # reproducible


def test_make_features_matches_the_training_loader(tmp_path):
    rng = np.random.default_rng(0)
    clips = []
    for _ in range(3):
        p = rng.normal(0, 50, size=(20, N_POINTS, 3)).astype(np.float32)
        p[:, 11] = [300, 200, 0]
        p[:, 12] = [200, 200, 0]
        present = np.ones((20, 4), dtype=bool)
        clips.append((p, present))
    built = [build_sequence(p, pr, T) for p, pr in clips]
    x = np.stack([b[0] for b in built])
    mask = np.stack([b[1] for b in built])
    np.savez(tmp_path / "dataset_T32.npz", x=x, mask=mask, y=np.zeros(3, dtype=np.int64),
             signer_id=np.arange(3), video_id=np.array(["a", "b", "c"]),
             original_split=np.array(["train"] * 3))
    (tmp_path / "classes.json").write_text(json.dumps(["s0"]))
    ref = load_data(tmp_path / "dataset_T32.npz", 0.2, delta=True, hand_local=True)["X"]
    mine = make_features(x.reshape(3, T, N_POINTS, 3), mask, hand_local=True, delta=True)
    assert np.allclose(ref, mine, atol=1e-5)


def test_softmax_rows_sum_to_one():
    p = softmax_np(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
