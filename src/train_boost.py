"""Improved training: landmark-space augmentation + model ensembles.

This script is ADDITIVE: it reuses the functions of src/train_gru.py and changes none of your files.
It writes the same MLflow metrics, so `python -m src.compare_runs` lists its runs too.

Why these two changes (small dataset, about 11 clips per sign, new signers at test time)
  - Augmentation in LANDMARK space: every training clip is copied with a random rotation
    (camera tilt), a random scale in x and y (different body proportions and distances), and a
    random speed change (people sign faster or slower). The old augmentation only added noise,
    shifts and dropped frames to the standardized features. Copies of a clip always stay with its
    signer, and only training clips are augmented, so there is no leakage into the test fold.
  - Ensemble: several models with different seeds; their probabilities are averaged. This usually
    reduces confident mistakes. It is not guaranteed: verify it with the cross-validation below.

Usage (PowerShell, from the project root, venv active):

    # does augmentation help? (about 3x longer than a normal run with --aug-copies 2)
    python -m src.train_boost --model transformer --hand-local --aug-copies 2 --run-name transformer_aug2

    # does an ensemble help? (about 3x longer with --ensemble 3)
    python -m src.train_boost --model transformer --hand-local --ensemble 3 --run-name transformer_ens3

    # quick test: one fold, few epochs
    python -m src.train_boost --model transformer --hand-local --aug-copies 1 --limit-folds 1 --epochs 5 --run-name boost_test

    # final model for the live demo (same checkpoint format; the first model is in "state_dict")
    python -m src.train_boost --final --model transformer --hand-local --aug-copies 2 --ensemble 5 \\
        --run-name transformer_final_v2

Compare against the reference: transformer_handlocal, 31.5% +/- 8.6 top-1 (same folds). Because the
spread between folds is large, treat differences below about 3 points as noise.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import mlflow
from sklearn.metrics import f1_score
from src.train_gru import (
    assemble_features,
    fit_standardizer,
    fold_metrics,
    hand_local_features,
    make_folds,
    measure_latency_ms,
    predict,
    save_confusion,
    signer_weights,
    train_fold,
    build_model,
)
from src.utils.mlflow_utils import configure_mlflow, load_params


# ------------------------------------------------------------------ data
def load_raw(path: Path, min_hand_rate: float) -> dict:
    with np.load(path) as d:
        x, mask = d["x"], d["mask"]
        y, signer, video_id = d["y"], d["signer_id"], d["video_id"]
    keep = (mask[:, :, 1] | mask[:, :, 2]).mean(axis=1) >= min_hand_rate
    n_points = x.shape[2] // 3
    pts = x[keep].reshape(int(keep.sum()), x.shape[1], n_points, 3)
    classes = json.loads((path.parent / "classes.json").read_text(encoding="utf-8"))
    return {"pts": pts, "mask": mask[keep], "y": y[keep], "signer": signer[keep],
            "video_id": video_id[keep], "classes": classes, "n_dropped": int((~keep).sum())}


def make_features(pts: np.ndarray, mask: np.ndarray, hand_local: bool, delta: bool) -> np.ndarray:
    """Same feature pipeline as train_gru.load_data (without canonical-hand)."""
    shaped = hand_local_features(pts) if hand_local else pts
    x = shaped.reshape(shaped.shape[0], shaped.shape[1], -1)
    return assemble_features(x, mask, delta)


def augment_landmarks(pts: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                      rot_deg: float = 12.0, scale: float = 0.10, speed: float = 0.15):
    """Random rotation, x/y scaling and speed change of normalized landmark clips.

    pts:  [N, T, P, 3] (origin = shoulder midpoint, unit = shoulder width)
    mask: [N, T, 4]    detection flags
    Missing parts are stored as zeros and stay zero (rotation and scaling keep the origin).
    """
    n, t = pts.shape[0], pts.shape[1]
    theta = np.deg2rad(rng.uniform(-rot_deg, rot_deg, n))
    sx = rng.uniform(1 - scale, 1 + scale, n)
    sy = rng.uniform(1 - scale, 1 + scale, n)
    cos, sin = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    out = np.stack([
        (x * cos - y * sin) * sx[:, None, None],
        (x * sin + y * cos) * sy[:, None, None],
        z * ((sx + sy) / 2)[:, None, None],
    ], axis=-1)

    # speed change: sample the clip at positions stretched around its centre
    factor = rng.uniform(1 - speed, 1 + speed, n)
    centre = (t - 1) / 2
    pos = np.clip(centre + (np.arange(t) - centre)[None, :] * factor[:, None], 0, t - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[..., None, None]
    rows = np.arange(n)[:, None]
    warped = out[rows, lo] * (1 - w) + out[rows, hi] * w
    new_mask = mask[rows, np.rint(pos).astype(int)]
    return warped.astype(np.float32), new_mask


def augment_dataset(pts, mask, copies: int, seed: int, **kwargs):
    """`copies` augmented versions of every clip. Returns pts, mask, and the source clip index."""
    rng = np.random.default_rng(seed)
    all_pts, all_mask, src = [], [], []
    for _ in range(copies):
        p, m = augment_landmarks(pts, mask, rng, **kwargs)
        all_pts.append(p)
        all_mask.append(m)
        src.append(np.arange(len(pts)))
    return np.concatenate(all_pts), np.concatenate(all_mask), np.concatenate(src)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------- main
def parse_args(params: dict):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/landmarks/wlasl/dataset_T32.npz"))
    ap.add_argument("--min-hand-rate", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=params.get("dataset", {}).get("n_folds", 5))
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--model", choices=("gru", "transformer", "cnn_lstm"), default="transformer")
    ap.add_argument("--delta", action="store_true")
    ap.add_argument("--hand-local", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--max-shift", type=int, default=3)
    ap.add_argument("--frame-drop", type=float, default=0.1)
    ap.add_argument("--no-signer-weights", action="store_true")
    ap.add_argument("--seed", type=int, default=params.get("seed", 42))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--reports-dir", type=Path, default=Path("reports"))
    # new options
    ap.add_argument("--aug-copies", type=int, default=0,
                    help="augmented copies of every training clip (landmark-space augmentation)")
    ap.add_argument("--rot-deg", type=float, default=12.0)
    ap.add_argument("--scale-jitter", type=float, default=0.10)
    ap.add_argument("--speed-jitter", type=float, default=0.15)
    ap.add_argument("--ensemble", type=int, default=1, help="models with different seeds")
    ap.add_argument("--final", action="store_true",
                    help="train on ALL clips and save models/<run-name>/final.pt")
    return ap.parse_args()


def logged_params(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
            if k not in ("data", "models_dir", "reports_dir")}


def run_final(args, base: dict, X: np.ndarray, X_aug, aug_src, device, params: dict) -> int:
    y, signer, classes = base["y"], base["signer"], base["classes"]
    spec = json.loads((args.data.parent / "feature_spec.json").read_text(encoding="utf-8"))
    if X_aug is not None:
        X_all = np.concatenate([X, X_aug])
        y_all = np.concatenate([y, y[aug_src]])
        signer_all = np.concatenate([signer, signer[aug_src]])
    else:
        X_all, y_all, signer_all = X, y, signer
    mu, sd = fit_standardizer(X_all)
    Xt = torch.tensor((X_all - mu) / sd, device=device)
    yt = torch.tensor(y_all, dtype=torch.long, device=device)
    weights = (np.ones(len(y_all), dtype=np.float32) if args.no_signer_weights
               else signer_weights(signer_all))
    wt = torch.tensor(weights, device=device)

    configure_mlflow(params)
    models, states = [], []
    with mlflow.start_run(run_name=args.run_name):
        mlflow.set_tags({"model": args.model, "stage": "final_all_clips_boost"})
        mlflow.log_params(logged_params(args))
        t0 = time.perf_counter()
        for i in range(args.ensemble):
            model = train_fold(Xt, yt, wt, len(classes), args, device, args.seed + 1000 * i)
            models.append(model)
            states.append({k: v.cpu() for k, v in model.state_dict().items()})
            print(f"  model {i + 1}/{args.ensemble} trained", flush=True)
        seconds = time.perf_counter() - t0
        Xb = torch.tensor((X - mu) / sd, device=device)
        probs = np.mean([softmax_np(predict(m, Xb, device)) for m in models], axis=0)
        train_acc = float((probs.argmax(axis=1) == y).mean())
        mlflow.log_metrics({"train_accuracy": train_acc, "train_seconds": seconds})

    path = args.models_dir / args.run_name / "final.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": states[0],  # compatible with the current live demo (first model only)
        "state_dicts": states,    # all models of the ensemble
        "ensemble": len(states),
        "model": args.model,
        "hparams": {"hidden": args.hidden, "layers": args.layers, "heads": args.heads,
                    "dropout": args.dropout, "bidirectional": args.bidirectional},
        "in_dim": int(X.shape[-1]),
        "n_classes": len(classes),
        "classes": list(classes),
        "mu": torch.tensor(mu),
        "sd": torch.tensor(sd),
        "seq_len": int(spec["seq_len"]),
        "face_idx": [int(i) for i in spec["face_mesh_indices"]],
        "delta": bool(args.delta),
        "hand_local": bool(args.hand_local),
    }, path)
    print(f"final checkpoint: {path} ({len(states)} model(s), {len(y_all)} training clips incl. "
          f"augmented copies, {seconds:.0f}s)")
    print(f"training accuracy {train_acc:.1%} (not an evaluation). The current live demo uses the "
          "first model only; the ensemble needs the updated live demo.")
    return 0


def main() -> int:
    params = load_params()
    args = parse_args(params)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = load_raw(args.data, args.min_hand_rate)
    pts, mask, y, signer, classes = (base["pts"], base["mask"], base["y"], base["signer"],
                                     base["classes"])
    X = make_features(pts, mask, args.hand_local, args.delta)
    X_aug = aug_src = None
    if args.aug_copies > 0:
        p_aug, m_aug, aug_src = augment_dataset(
            pts, mask, args.aug_copies, args.seed, rot_deg=args.rot_deg,
            scale=args.scale_jitter, speed=args.speed_jitter)
        X_aug = make_features(p_aug, m_aug, args.hand_local, args.delta)
    n_classes = len(classes)
    print(f"device: {device} | clips: {len(y)} (dropped {base['n_dropped']} with few hand frames) | "
          f"signs: {n_classes} | signers: {len(set(signer))} | features: {X.shape[-1]} | "
          f"augmented copies per clip: {args.aug_copies} | ensemble: {args.ensemble}")

    if args.final:
        return run_final(args, base, X, X_aug, aug_src, device, params)

    folds = make_folds(y, signer, args.folds, args.seed)
    if args.limit_folds:
        folds = folds[: args.limit_folds]
    model_dir = args.models_dir / args.run_name
    report_dir = args.reports_dir / args.run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    configure_mlflow(params)
    results, all_true, all_pred, all_vid, all_fold = [], [], [], [], []
    with mlflow.start_run(run_name=args.run_name):
        mlflow.set_tags({"model": args.model, "split": "stratified_group_kfold",
                         "boost": "augmentation+ensemble"})
        mlflow.log_params({**logged_params(args), "n_clips": len(y),
                           "n_signers": len(set(signer)), "n_classes": n_classes,
                           "n_features": X.shape[-1], "device": str(device)})
        for k, (tr, te) in enumerate(folds):
            with mlflow.start_run(run_name=f"fold{k}", nested=True):
                if X_aug is not None:
                    extra = np.flatnonzero(np.isin(aug_src, tr))  # copies of training clips only
                    X_tr = np.concatenate([X[tr], X_aug[extra]])
                    y_tr = np.concatenate([y[tr], y[aug_src[extra]]])
                    s_tr = np.concatenate([signer[tr], signer[aug_src[extra]]])
                else:
                    X_tr, y_tr, s_tr = X[tr], y[tr], signer[tr]
                mu, sd = fit_standardizer(X_tr)
                Xtr_t = torch.tensor((X_tr - mu) / sd, device=device)
                Xte_t = torch.tensor((X[te] - mu) / sd, device=device)
                ytr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
                weights = (np.ones(len(y_tr), dtype=np.float32) if args.no_signer_weights
                           else signer_weights(s_tr))
                wtr_t = torch.tensor(weights, device=device)

                t0 = time.perf_counter()
                models, probs_list = [], []
                for i in range(args.ensemble):
                    model = train_fold(Xtr_t, ytr_t, wtr_t, n_classes, args, device,
                                       args.seed + k + 1000 * i)
                    models.append(model)
                    probs_list.append(softmax_np(predict(model, Xte_t, device)))
                    torch.save(model.state_dict(), model_dir / f"fold{k}_m{i}.pt")
                seconds = time.perf_counter() - t0
                probs = np.mean(probs_list, axis=0)

                m = fold_metrics(probs, y[te])
                m["params"] = int(sum(p.numel() for p in models[0].parameters()))
                m["model_mb"] = round((model_dir / f"fold{k}_m0.pt").stat().st_size / 1e6, 3)
                m["latency_ms"] = round(measure_latency_ms(models[0], Xte_t), 3)  # one model
                m["train_seconds"] = round(seconds, 1)
                mlflow.log_metrics({n: v for n, v in m.items() if isinstance(v, (int, float))})
                results.append(m)
                all_true.append(y[te])
                all_pred.append(probs.argmax(axis=1))
                all_vid.append(base["video_id"][te])
                all_fold.append(np.full(len(te), k))
                print(f"fold {k}: top1 {m['top1']:.3f} | top5 {m['top5']:.3f} | "
                      f"macro-F1 {m['macro_f1']:.3f} | {m['n_test']} test clips, "
                      f"{len(set(signer[te]))} unseen signers | {seconds:.0f}s", flush=True)

        summary = {}
        for key in ("top1", "top5", "macro_f1", "latency_ms", "model_mb"):
            vals = np.array([r[key] for r in results])
            summary[f"mean_{key}"] = float(vals.mean())
            summary[f"std_{key}"] = float(vals.std())
        summary["params"] = results[0]["params"]
        mlflow.log_metrics(summary)

        y_true, y_pred = np.concatenate(all_true), np.concatenate(all_pred)
        per_class = f1_score(y_true, y_pred, labels=np.arange(n_classes), average=None,
                             zero_division=0)
        with (report_dir / "per_class_f1.csv").open("w", encoding="utf-8") as f:
            f.write("sign,f1\n")
            for name, score in sorted(zip(classes, per_class), key=lambda t: t[1]):
                f.write(f"{name},{score:.4f}\n")
        with (report_dir / "oof_predictions.csv").open("w", encoding="utf-8") as f:
            f.write("video_id,fold,true,pred\n")
            for v, fo, t, p in zip(np.concatenate(all_vid), np.concatenate(all_fold), y_true,
                                   y_pred):
                f.write(f"{v},{fo},{classes[t]},{classes[p]}\n")
        save_confusion(y_true, y_pred, n_classes, report_dir / "confusion_matrix.png")
        (report_dir / "metrics.json").write_text(
            json.dumps({"folds": results, "summary": summary}, indent=1), encoding="utf-8")
        mlflow.log_artifacts(str(report_dir))

    print(f"\n=== {args.run_name} (unseen-signer cross-validation) ===")
    print(f"top-1    {summary['mean_top1']:.3f} +/- {summary['std_top1']:.3f}")
    print(f"top-5    {summary['mean_top5']:.3f} +/- {summary['std_top5']:.3f}")
    print(f"macro-F1 {summary['mean_macro_f1']:.3f} +/- {summary['std_macro_f1']:.3f}")
    print("reference (transformer_handlocal): top-1 0.315 +/- 0.086, top-5 0.572, macro-F1 0.302")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
