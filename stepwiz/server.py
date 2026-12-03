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
    return out


@app.post("/api/reply")
def reply(body: ReplyIn):
    text = body.text.strip()[:2000]
    if not text:
        raise HTTPException(400, "Empty reply")
    if body.session_id in _MOCK_SESSIONS or _pipeline() is None:
        return mock.reply(body.session_id, text)
    try:
        return _pipeline().reply(body.session_id, text)
    except KeyError:
        raise HTTPException(404, "Unknown session; please upload the photo again")
    except Exception as e:  # noqa: BLE001
        return _err(e, "reply")


@app.post("/api/confirm")
def confirm(body: ConfirmIn):
    if body.session_id in _MOCK_SESSIONS or _pipeline() is None:
        return mock.confirm(body.session_id, body.choice)
    try:
        return _pipeline().confirm(body.session_id, body.choice)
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
