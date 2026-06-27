"""
Phase 3 — FastAPI Server (JD + CV Driven)
AI Voice Interview System

Endpoints:
    POST /api/sessions          — Create session (JD text + CV file)
    GET  /api/sessions/{id}     — Get session status
    POST /api/sessions/{id}/answer — Submit text answer
    WS   /ws/{id}               — WebSocket audio stream

Usage:
    uvicorn server:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import sys

if sys.platform == "win32":
    import io as _io
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = _io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import SERVER_HOST, SERVER_PORT, CORS_ORIGINS
from api.session_manager import SessionManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase3.server")

app = FastAPI(title="AI Voice Interview System", version="3.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = os.path.join(os.path.dirname(__file__), "frontend", "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

manager = SessionManager()


# ── REST Endpoints ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>AI Voice Interview System</h1>")


@app.post("/api/sessions")
async def create_session(
    jd_text: str = Form(""),
    cv_file: UploadFile | None = File(None),
    role_id: str = Form(""),
):
    """
    Create interview session from JD + CV.
    - jd_text: raw job description text (required for JD mode)
    - cv_file: candidate CV file (PDF/DOCX/TXT, optional)
    - role_id: legacy mode fallback (e.g. "EXP-SOFT-SEN")
    """
    try:
        jd_profile = None
        cv_profile = None

        # Parse JD if provided
        if jd_text and len(jd_text.strip()) > 20:
            from parsers.jd_parser import JDParser
            parser = JDParser()
            jd_profile = parser.parse(jd_text)
            jd_profile = jd_profile.to_dict()
            log.info("JD parsed: %s (%s), %d skills",
                     jd_profile["title"], jd_profile["seniority"],
                     len(jd_profile["required_skills"]))

        # Parse CV if uploaded
        if cv_file:
            from parsers.cv_parser import CVParser
            file_bytes = await cv_file.read()
            parser = CVParser()
            cv_profile = parser.parse_file(file_bytes, cv_file.filename or "cv.pdf")
            cv_profile = cv_profile.to_dict()
            log.info("CV parsed: %s, %d skills", cv_profile["name"], len(cv_profile["skills"]))

        # Create session
        session = await manager.create_session(
            role_id=role_id,
            jd_profile=jd_profile,
            cv_profile=cv_profile,
        )

        audio_b64 = ""
        if session.current_question_audio:
            audio_b64 = base64.b64encode(session.current_question_audio).decode("ascii")

        question = session.state.get("current_question", {})
        return JSONResponse({
            "session_id": session.session_id,
            "role_title": session.state.get("role_title", ""),
            "seniority": session.state.get("seniority", ""),
            "phases": session.state.get("phases", []),
            "max_turns": session.state.get("max_turns", 10),
            "question_text": session.current_question_text,
            "question_audio_b64": audio_b64,
            "turn": session.turn,
            "phase": session.state.get("phase", ""),
            "source": question.get("source", "opening"),
            "jd_skills": jd_profile.get("required_skills", []) if jd_profile else [],
            "cv_name": cv_profile.get("name", "") if cv_profile else "",
            "pending_skills": session.state.get("pending_skills", []),
        })

    except Exception as exc:
        log.error("Failed to create session: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    info = manager.get_session_info(session_id)
    if "error" in info:
        raise HTTPException(status_code=404, detail=info["error"])
    return JSONResponse(info)




@app.post("/api/sessions/{session_id}/text-answer")
async def submit_text_answer(session_id: str, text: str = Form("")):
    """Submit a text answer via form data."""
    session = manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty answer")

    result = await manager.process_answer(session_id, text.strip())

    audio_b64 = ""
    if result.get("status") == "next_question":
        s = manager.get_session(session_id)
        if s and s.current_question_audio:
            audio_b64 = base64.b64encode(s.current_question_audio).decode("ascii")

    result["question_audio_b64"] = audio_b64
    return JSONResponse(result)


# ── WebSocket ────────────────────────────────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def interview_websocket(websocket: WebSocket, session_id: str):
    await websocket.accept()
    log.info("WebSocket connected: session %s", session_id[:8])

    session = manager.get_session(session_id)
    if not session:
        await websocket.send_json({"type": "error", "message": "Session not found"})
        await websocket.close()
        return

    if session.current_question_audio:
        audio_b64 = base64.b64encode(session.current_question_audio).decode("ascii")
        await websocket.send_json({
            "type": "question_audio",
            "audio_b64": audio_b64,
            "question_text": session.current_question_text,
            "turn": session.turn,
            "phase": session.state.get("phase", ""),
        })

    try:
        while True:
            message = await websocket.receive()

            if "bytes" in message and message["bytes"]:
                chunk_result = await manager.process_audio_chunk(session_id, message["bytes"])
                
                if chunk_result.get("barge_in"):
                    await websocket.send_json({"type": "stop_audio"})
                
                if chunk_result.get("status") == "end_of_speech":
                    await websocket.send_json({"type": "processing", "message": "Transcribing..."})
                    transcript = await manager.transcribe_buffer(session_id)
                    if not transcript:
                        await websocket.send_json({"type": "listening"})
                    else:
                        await websocket.send_json({"type": "processing", "transcript": transcript, "message": "Evaluating..."})
                        res = await manager.process_answer(session_id, transcript)
                        await _send_result(websocket, session_id, res)
                else:
                    await websocket.send_json({"type": "listening"})

            elif "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type", "")

                if msg_type == "end_of_speech":
                    await websocket.send_json({"type": "processing", "message": "Transcribing..."})
                    transcript = await manager.transcribe_buffer(session_id)
                    if not transcript:
                        await websocket.send_json({"type": "error", "message": "Could not transcribe. Try again."})
                        continue
                    await websocket.send_json({"type": "processing", "transcript": transcript, "message": "Evaluating..."})
                    result = await manager.process_answer(session_id, transcript)
                    await _send_result(websocket, session_id, result)

                elif msg_type == "text_answer":
                    text = data.get("text", "").strip()
                    if not text:
                        continue
                    await websocket.send_json({"type": "processing", "transcript": text, "message": "Evaluating..."})
                    result = await manager.process_answer(session_id, text)
                    await _send_result(websocket, session_id, result)

    except WebSocketDisconnect:
        log.info("WebSocket disconnected: session %s", session_id[:8])
    except Exception as exc:
        log.error("WebSocket error: %s", exc, exc_info=True)


async def _send_result(websocket: WebSocket, session_id: str, result: dict) -> None:
    if result.get("status") == "complete":
        await websocket.send_json({
            "type": "complete",
            "score": result.get("score"),
            "rationale": result.get("rationale", ""),
            "report": result.get("report", {}),
        })
    else:
        await websocket.send_json({
            "type": "result",
            "score": result.get("score"),
            "rationale": result.get("rationale", ""),
            "question_text": result.get("question_text", ""),
            "turn": result.get("turn", 0),
            "phase": result.get("phase", ""),
            "source": result.get("source", ""),
            "memory": result.get("memory", {}),
        })
        session = manager.get_session(session_id)
        if session and session.current_question_audio:
            audio_b64 = base64.b64encode(session.current_question_audio).decode("ascii")
            await websocket.send_json({"type": "question_audio", "audio_b64": audio_b64})


@app.on_event("shutdown")
async def shutdown():
    await manager.cleanup()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host=SERVER_HOST, port=SERVER_PORT, reload=True)
