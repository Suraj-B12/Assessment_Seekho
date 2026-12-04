"""StepWiz web server: FastAPI JSON API plus the static single-page frontend.

Run:  .venv/Scripts/python.exe -m uvicorn stepwiz.server:app --port 8000
Mock: set STEPWIZ_MOCK=1 to serve the scripted AP demo without any models.
"""
from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import mock

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="StepWiz", version="1.0")
_MOCK_SESSIONS: set[str] = set()


def _use_mock() -> bool:
    return os.getenv("STEPWIZ_MOCK", "0") == "1"


def _pipeline():
    """Import the real pipeline lazily. Returns None when it's unavailable (falls back to mock)."""
    if _use_mock():
        return None
    try:
        from . import pipeline  # noqa: WPS433

        return pipeline
    except Exception:  # pragma: no cover - pipeline missing or broken import
        traceback.print_exc()
        return None


class ReplyIn(BaseModel):
    session_id: str
    text: str


class ConfirmIn(BaseModel):
    session_id: str
    choice: str


def _err(e: Exception, where: str) -> JSONResponse:
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": f"{where} failed: {type(e).__name__}: {str(e)[:300]}"})


def _jsonable(o):
    """Responses carry debug data straight from the pipeline: drop raw bytes (image crops) and turn
    SymPy / other objects into strings, so encoding the response can never fail."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not isinstance(v, (bytes, bytearray))}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o if not isinstance(v, (bytes, bytearray))]
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


@app.post("/api/analyze")
async def analyze(image: Optional[UploadFile] = File(None), lang: str = Form("en"), demo: str = Form("0")):
    data = await image.read() if image is not None else b""
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image too large (max 15 MB)")
    pipe = _pipeline()
    if pipe is None or demo == "1" or not data:
        out = mock.analyze(data, lang)
        _MOCK_SESSIONS.add(out["session_id"])
        out["image_url"] = f"/api/image/{out['session_id']}"
        return out
    try:
        out = pipe.analyze(data, lang)
    except Exception as e:  # noqa: BLE001
        return _err(e, "analyze")
    out.setdefault("image_url", f"/api/image/{out.get('session_id')}")
    return _jsonable(out)


@app.post("/api/reply")
def reply(body: ReplyIn):
    text = body.text.strip()[:2000]
    if not text:
        raise HTTPException(400, "Empty reply")
    if body.session_id in _MOCK_SESSIONS or _pipeline() is None:
        return mock.reply(body.session_id, text)
    try:
        return _jsonable(_pipeline().reply(body.session_id, text))
    except KeyError:
        raise HTTPException(404, "Unknown session; please upload the photo again")
    except Exception as e:  # noqa: BLE001
        return _err(e, "reply")


@app.post("/api/confirm")
def confirm(body: ConfirmIn):
    if body.session_id in _MOCK_SESSIONS or _pipeline() is None:
        return mock.confirm(body.session_id, body.choice)
    try:
        return _jsonable(_pipeline().confirm(body.session_id, body.choice))
    except KeyError:
        raise HTTPException(404, "Unknown session")
    except Exception as e:  # noqa: BLE001
        return _err(e, "confirm")


@app.get("/api/image/{sid}")
def image(sid: str):
    if sid in _MOCK_SESSIONS or _pipeline() is None:
        png, *_ = mock.demo_page()
        return Response(png, media_type="image/png")
    try:
        data = _pipeline().image(sid)
    except KeyError:
        raise HTTPException(404, "Unknown session")
    media = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    return Response(data, media_type=media, headers={"Cache-Control": "no-store"})


@app.get("/api/overlay/{sid}")
def overlay_png(sid: str):
    """Server-side rendering of the red-pen marks (used for README screenshots)."""
    from .overlay import draw_marks

    if sid in _MOCK_SESSIONS or _pipeline() is None:
        png, *_ = mock.demo_page()
        lines = mock._lines()
    else:
        try:
            png = _pipeline().image(sid)
            state = getattr(_pipeline(), "SESSIONS", {}).get(sid, {})
            lines = state.get("public_lines") or []
        except KeyError:
            raise HTTPException(404, "Unknown session")
    return Response(draw_marks(png, lines), media_type="image/png")


# Sample notebook pages for the landing-page gallery. Each runs through the REAL pipeline when clicked.
SAMPLES = [
    ("S01", "Arithmetic Progressions", "Which term of the AP 3, 8, 13, … is 78?"),
    ("D01", "Algebra", "Solve 5(x − 2) = 3x + 4"),
    ("D02", "Algebra", "Factorise x² + 9x + 20"),
    ("S07", "Algebra", "Solve by elimination: 2x + 3y = 12, 2x − y = 4"),
    ("D03", "α, β", "If α, β are zeroes of x² − 5x + 6, find α² + β²"),
    ("D04", "α, β", "If α, β are zeroes of x² − 7x + 10, find α + β and αβ"),
    ("D05", "Trigonometry", "If sin θ = 3/5, find cos θ and tan θ"),
    ("D06", "Trigonometry", "Evaluate 2 sin 30° cos 60° + tan 45°"),
    ("R01", "Trigonometry", "Real photo · Prove (cosec θ − cot θ)² = (1 − cos θ)/(1 + cos θ)"),
    ("S08", "Trigonometry", "Prove (1 + tan²A)/(1 + cot²A) = tan²A"),
    ("D07", "Sets", "n(A) = 25, n(B) = 18, n(A ∩ B) = 7: find n(A ∪ B)"),
    ("D08", "Sets", "A = {1, 2, 3, 4}, B = {3, 4, 5}: find A ∩ B and A ∪ B"),
    ("D09", "Geometry", "13 m ladder, window 12 m high: how far is the foot?"),
    ("D10", "Geometry", "Area of a circle of radius 7 cm"),
    ("S09", "Geometry", "Distance between two points"),
    ("S04", "Quadratic Equations", "Solve by factorisation: 6x² − x − 2 = 0"),
]
SAMPLE_DIR = ROOT / "eval" / "samples" / "pages"


@app.get("/api/samples")
def samples():
    return [{"id": i, "topic": t, "question": q, "image_url": f"/api/samples/{i}.jpg"}
            for i, t, q in SAMPLES if (SAMPLE_DIR / f"{i}.jpg").exists()]


@app.get("/api/samples/{name}")
def sample_image(name: str):
    sid = name.removesuffix(".jpg")
    if sid not in {i for i, _, _ in SAMPLES} or not (SAMPLE_DIR / f"{sid}.jpg").exists():
        raise HTTPException(404, "Unknown sample")
    return FileResponse(SAMPLE_DIR / f"{sid}.jpg", media_type="image/jpeg")


@app.get("/api/health")
def health():
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    info: dict = {"mock": _use_mock(), "pipeline": _pipeline() is not None, "ollama": False, "models": []}
    try:
        r = httpx.get(f"{url}/api/tags", timeout=3)
        info["ollama"] = r.status_code == 200
        info["models"] = [m["name"] for m in r.json().get("models", [])]
    except Exception:  # noqa: BLE001
        pass
    return info


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")
