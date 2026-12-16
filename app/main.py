import sqlite3
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import auth
from src.extract_landmarks import result_to_frame
from src.live_demo import Recognizer, draw_overlay, load_checkpoint
from src.smoothing import WordSmoother


ROOT = Path(__file__).resolve().parents[1]

_demo_lock = threading.Lock()
_demo_running = False
_cached_model = None
_cached_ckpt = None
_cached_ckpt_path: Path | None = None

_live_state = {
    "running": False,
    "current_sign": "",
    "confidence": 0.0,
    "transcript": [],
    "updated_at": None,
}


def _resolve_checkpoint() -> Path | None:
    preferred = [
        ROOT / "models" / "transformer_final_v2" / "final.pt",
        ROOT / "models" / "transformer_final" / "final.pt",
    ]
    for candidate in preferred:
        if candidate.exists():
            return candidate
    found = sorted((ROOT / "models").glob("**/final.pt"))
    return found[0] if found else None


def _get_loaded_model():
    global _cached_model, _cached_ckpt, _cached_ckpt_path
    checkpoint = _resolve_checkpoint()
    if checkpoint is None:
        return None, None, None
    if _cached_model is None or _cached_ckpt_path != checkpoint:
        _cached_model, _cached_ckpt = load_checkpoint(checkpoint)
        _cached_ckpt_path = checkpoint
    return _cached_model, _cached_ckpt, checkpoint


@asynccontextmanager
async def lifespan(_app: FastAPI):
    auth.init_auth_store()
    _get_loaded_model()
    yield
    global _demo_running
    _demo_running = False
    _live_state["running"] = False


app = FastAPI(title="SignBridge API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AccountCredentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)


class SignHistoryEntry(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    confidence: float = Field(ge=0, le=1)


def public_user(user: dict) -> dict:
    return {"id": user["id"], "email": user["email"], "role": user["role"]}


@app.get("/api/health")
def health():
    return {"status": "ok", "project": "SignBridge"}


@app.post("/api/auth/register", status_code=201)
def register(credentials: AccountCredentials, response: Response):
    email = auth.normalize_email(credentials.email)
    if len(credentials.password) < 12:
        raise HTTPException(
            status_code=422, detail="Password must be at least 12 characters."
        )

    with auth.database() as connection:
        try:
            cursor = connection.execute(
                """
                INSERT INTO users (email, password_hash, role, created_at)
                VALUES (?, ?, 'user', ?)
                """,
                (email, auth.hash_password(credentials.password), auth.utc_now()),
            )
        except sqlite3.IntegrityError as error:
            if "UNIQUE constraint failed: users.email" in str(error):
                raise HTTPException(
                    status_code=409, detail="An account with this email already exists."
                ) from error
            raise
        user_id = cursor.lastrowid
        if user_id is None:
            raise RuntimeError("Account creation did not return a user ID.")
        user = {"id": user_id, "email": email, "role": "user"}
        auth.record_event(connection, user["id"], "register")
        token = auth.new_session(connection, user["id"])
    auth.set_session_cookie(response, token)
    return {"user": public_user(user)}


@app.post("/api/auth/login")
def login(credentials: AccountCredentials, response: Response):
    email = auth.normalize_email(credentials.email)
    with auth.database() as connection:
        user = connection.execute(
            "SELECT id, email, password_hash, role FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if user is None or not auth.verify_password(
            credentials.password, user["password_hash"]
        ):
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        auth.record_event(connection, user["id"], "login")
        token = auth.new_session(connection, user["id"])
        public = {"id": user["id"], "email": user["email"], "role": user["role"]}
    auth.set_session_cookie(response, token)
    return {"user": public}


@app.post("/api/auth/logout")
def logout(
    request: Request,
    response: Response,
    user: dict = Depends(auth.current_user),
):
    token = request.cookies[auth.SESSION_COOKIE]
    with auth.database() as connection:
        auth.record_event(connection, user["id"], "logout")
        connection.execute(
            "DELETE FROM sessions WHERE token_hash = ?", (auth.token_digest(token),)
        )
    auth.clear_session_cookie(response)
    return {"status": "ok"}


@app.get("/api/auth/me")
def get_me(user: dict = Depends(auth.current_user)):
    return {"user": public_user(user)}


@app.get("/api/live-demo/state")
def live_demo_state(_user: dict = Depends(auth.current_user)):
    return {
        "running": bool(_demo_running),
        "current_sign": _live_state["current_sign"],
        "confidence": float(_live_state["confidence"]),
        "transcript": list(_live_state["transcript"]),
        "updated_at": _live_state["updated_at"],
    }


@app.post("/api/live-demo/clear-transcript")
def clear_live_transcript(_user: dict = Depends(auth.current_user)):
    _live_state["transcript"] = []
    _live_state["current_sign"] = ""
    _live_state["confidence"] = 0.0
    _live_state["updated_at"] = auth.utc_now()
    return {"status": "cleared"}


@app.post("/api/live-demo/stop")
def stop_live_demo(_user: dict = Depends(auth.current_user)):
    global _demo_running
    _demo_running = False
    _live_state["running"] = False
    return {"status": "stopped"}


def _generate_mjpeg_stream(user_id: int):
    global _demo_running
    model, ckpt, _ = _get_loaded_model()
    if model is None or ckpt is None:
        return

    classes, face_idx = ckpt["classes"], list(ckpt["face_idx"])
    recognizer = Recognizer(model, ckpt, window_seconds=1.8, min_frames=6, min_hand_frac=0.15)
    smoother = WordSmoother(avg=4, hold=2, threshold=0.25, cooldown=1.2)

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        _demo_running = False
        _live_state["running"] = False
        return

    holistic = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils
    label, confidence = "", 0.0
    frame_idx = 0
    started = time.perf_counter()

    _live_state["running"] = True
    _live_state["current_sign"] = ""
    _live_state["confidence"] = 0.0

    try:
        with holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as tracker:
            while _demo_running:
                ok, frame = cap.read()
                if not ok:
                    break

                h, w = frame.shape[:2]
                factor = 800 / max(h, w)
                if factor < 1:
                    frame = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]

                result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pts, present = result_to_frame(result, w, h, face_idx)
                frame_idx += 1
                now = time.perf_counter()
                recognizer.push(now, pts, present)

                if frame_idx % 4 == 0:
                    probs = recognizer.predict()
                    top, confidence, accepted = smoother.update(probs, now)
                    label = classes[top] if top is not None else ""
                    _live_state["current_sign"] = label
                    _live_state["confidence"] = float(confidence or 0.0)
                    _live_state["updated_at"] = auth.utc_now()

                    if accepted is not None:
                        word = classes[accepted]
                        _live_state["transcript"].append(word)
                        with auth.database() as connection:
                            auth.record_event(
                                connection,
                                user_id,
                                "sign",
                                label=word,
                                confidence=float(confidence),
                            )

                for lms, conn in (
                    (result.pose_landmarks, holistic.POSE_CONNECTIONS),
                    (result.left_hand_landmarks, holistic.HAND_CONNECTIONS),
                    (result.right_hand_landmarks, holistic.HAND_CONNECTIONS),
                ):
                    drawing.draw_landmarks(frame, lms, conn)

                elapsed = max(time.perf_counter() - started, 1e-3)
                draw_overlay(frame, label, confidence, _live_state["transcript"], frame_idx / elapsed)

                encoded_ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not encoded_ok:
                    continue

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
    finally:
        _demo_running = False
        _live_state["running"] = False
        cap.release()


@app.get("/api/live-demo/video_feed")
def video_feed(user: dict = Depends(auth.current_user)):
    global _demo_running
    if _resolve_checkpoint() is None:
        raise HTTPException(status_code=404, detail="Aucun fichier final.pt trouvé.")

    with _demo_lock:
        _demo_running = True

    return StreamingResponse(
        _generate_mjpeg_stream(user["id"]),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/history")
def get_history(
    limit: int = Query(default=1000, ge=1, le=5000),
    user: dict = Depends(auth.current_user),
):
    with auth.database() as connection:
        if user["role"] == "admin":
            events = connection.execute(
                """
                SELECT history_events.id, history_events.event_type, history_events.label,
                       history_events.confidence, history_events.created_at, users.email
                FROM history_events JOIN users ON users.id = history_events.user_id
                ORDER BY history_events.id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            scope = "all"
        else:
            events = connection.execute(
                """
                SELECT history_events.id, history_events.event_type, history_events.label,
                       history_events.confidence, history_events.created_at, users.email
                FROM history_events JOIN users ON users.id = history_events.user_id
                WHERE history_events.user_id = ?
                ORDER BY history_events.id DESC LIMIT ?
                """,
                (user["id"], limit),
            ).fetchall()
            scope = "self"
    return {"scope": scope, "events": [dict(event) for event in events]}


@app.post("/api/history/signs", status_code=201)
def add_sign_to_history(
    entry: SignHistoryEntry,
    user: dict = Depends(auth.current_user),
):
    label = entry.label.strip()
    if not label:
        raise HTTPException(status_code=422, detail="Sign label cannot be empty.")
    with auth.database() as connection:
        auth.record_event(
            connection,
            user["id"],
            "sign",
            label=label,
            confidence=entry.confidence,
        )
    return {"status": "recorded"}


@app.get("/api/overview")
def overview():
    metadata = pd.read_csv(ROOT / "data" / "raw" / "wlasl" / "metadata.csv")
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    comparison = comparison.sort_values("top1_mean", ascending=False)
    best = comparison.iloc[0]
    checkpoints = [
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in (ROOT / "models").glob("**/final.pt")
    ]
    return {
        "videos": int(len(metadata)),
        "signs": int(metadata["label"].nunique()),
        "signers": int(metadata["signer_id"].nunique()),
        "best_model": best.to_dict(),
        "final_checkpoints": checkpoints,
        "workflow": [
            {"title": "Dataset WLASL", "detail": "1 102 vidéos / 100 signes", "status": "done"},
            {"title": "Landmarks MediaPipe", "detail": "Corps, mains et visage", "status": "done"},
            {"title": "Préparation des séquences", "detail": "32 frames par vidéo", "status": "done"},
            {"title": "Modèles temporels", "detail": "GRU, Transformer, CNN-LSTM", "status": "done"},
            {"title": "Évaluation", "detail": "Validation croisée séparée par signer", "status": "done"},
            {"title": "Application live", "detail": "Webcam, lissage et transcription", "status": "done"},
        ],
    }


@app.get("/api/dataset")
def dataset(limit: int = 500, search: str = ""):
    metadata = pd.read_csv(ROOT / "data" / "raw" / "wlasl" / "metadata.csv")
    if search:
        metadata = metadata[metadata["label"].str.contains(search, case=False, na=False)]

    benchmark_path = ROOT / "reports" / "extraction_benchmark.csv"
    benchmark = (
        pd.read_csv(benchmark_path)
        if benchmark_path.exists()
        else pd.DataFrame(columns=["workers", "videos_per_sec"])
    )
    sign_counts = (
        metadata["label"].value_counts()
        .rename_axis("sign")
        .reset_index(name="videos")
        .head(100)
        .to_dict(orient="records")
    )
    rows = metadata.head(min(limit, 1000)).fillna("").to_dict(orient="records")
    return {
        "videos": int(len(metadata)),
        "signs": int(metadata["label"].nunique()),
        "signers": int(metadata["signer_id"].nunique()),
        "duration_mean": round(float(metadata["duration_sec"].mean()), 2),
        "duration_min": round(float(metadata["duration_sec"].min()), 2),
        "duration_max": round(float(metadata["duration_sec"].max()), 2),
        "sign_counts": sign_counts,
        "benchmark": benchmark.to_dict(orient="records"),
        "rows": rows,
    }


@app.get("/api/experiments")
def experiments():
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    comparison = comparison.sort_values("top1_mean", ascending=False)
    comparison = comparison.fillna("")
    return {"runs": comparison.to_dict(orient="records")}


frontend_dist = ROOT / "app" / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
