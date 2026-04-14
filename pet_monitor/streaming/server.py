"""Flask MJPEG streaming server with e-stop controls and HUD overlay.

Endpoints:
    /          — HTML page with embedded video
    /video     — raw MJPEG stream
    /stop      — POST to e-stop the robot
    /go        — POST to resume
    /status    — JSON with current state
"""

from __future__ import annotations

import json
import queue
import threading
import time
from typing import Callable

import cv2
import numpy as np

from ..config import StreamConfig
from ..utils.logger import get_logger


class StreamServer:
    def __init__(self, config: StreamConfig):
        self.config = config
        self.log = get_logger("stream")
        self._thread: threading.Thread | None = None
        self._get_frame: Callable[[], np.ndarray | None] | None = None
        self._get_status: Callable[[], dict] | None = None
        self._stopped = threading.Event()
        # Queue of narration strings; each SSE subscriber drains its own copy
        self._narration_subscribers: list[queue.Queue] = []
        self._narration_lock = threading.Lock()

    def push_narration(self, text: str) -> None:
        """Called by PetNarratorThread to broadcast text to all SSE clients."""
        with self._narration_lock:
            for q in self._narration_subscribers:
                q.put(text)

    @property
    def is_estopped(self) -> bool:
        return self._stopped.is_set()

    def start(self, frame_getter, status_getter=None):
        self._get_frame = frame_getter
        self._get_status = status_getter
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        self.log.info(f"stream at http://0.0.0.0:{self.config.port}/")

    def _serve(self):
        from flask import Flask, Response, request

        app = Flask(__name__)

        @app.route("/")
        def index():
            return _INDEX_HTML

        @app.route("/video")
        def video():
            return Response(
                self._mjpeg_generator(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        @app.route("/stop", methods=["POST"])
        def stop():
            self._stopped.set()
            self.log.warning("e-stop activated from web UI")
            return {"status": "stopped"}, 200

        @app.route("/go", methods=["POST"])
        def go():
            self._stopped.clear()
            self.log.info("resumed from web UI")
            return {"status": "running"}, 200

        @app.route("/status")
        def status():
            data = self._get_status() if self._get_status else {}
            data["estopped"] = self._stopped.is_set()
            return json.dumps(data), 200, {"Content-Type": "application/json"}

        @app.route("/narrator-stream")
        def narrator_stream():
            q: queue.Queue = queue.Queue()
            with self._narration_lock:
                self._narration_subscribers.append(q)
            def generate():
                try:
                    while True:
                        text = q.get()          # blocks until push_narration fires
                        escaped = text.replace("\n", " ")
                        yield f"data: {escaped}\n\n"
                except GeneratorExit:
                    pass
                finally:
                    with self._narration_lock:
                        self._narration_subscribers.remove(q)
            return Response(generate(), mimetype="text/event-stream",
                            headers={"Cache-Control": "no-cache",
                                     "X-Accel-Buffering": "no"})

        app.run(
            host=self.config.host,
            port=self.config.port,
            threaded=True,
            use_reloader=False,
        )

    def _mjpeg_generator(self):
        while True:
            frame = self._get_frame() if self._get_frame else None
            if frame is None:
                time.sleep(0.03)
                continue
            ok, buf = cv2.imencode(
                ".jpg", frame,
                [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality],
            )
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )

    def stop(self):
        pass  # daemon thread dies with process


_INDEX_HTML = """\
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pet Monitor</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#111; color:#eee; font-family:system-ui,sans-serif;
         display:flex; flex-direction:column; align-items:center; min-height:100vh; }
  h1 { padding:0.5rem; font-size:1.2rem; }
  img { width:100%; max-width:800px; }
  .controls { padding:0.5rem; display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap; justify-content:center; }
  button { padding:0.6rem 1.5rem; border:none; border-radius:6px;
           font-size:1rem; cursor:pointer; }
  .stop-btn  { background:#d32f2f; color:#fff; }
  .go-btn    { background:#388e3c; color:#fff; }
  .speak-btn { background:#1565c0; color:#fff; font-size:0.9rem; padding:0.6rem 1rem; }
  .speak-btn.off { background:#444; }
  #status { padding:0.3rem; font-size:0.85rem; color:#aaa; }

  /* narrator chat panel */
  #chat { width:100%; max-width:800px; padding:0.5rem; display:flex;
          flex-direction:column; gap:0.4rem; }
  .bubble { background:#1e1e2e; border-left:3px solid #1565c0;
            border-radius:6px; padding:0.5rem 0.8rem; font-size:0.9rem;
            line-height:1.4; }
  .bubble .ts { font-size:0.72rem; color:#666; margin-bottom:0.2rem; }
</style>
</head>
<body>
  <h1>Pet Monitor</h1>
  <img src="/video" alt="live feed"/>
  <div class="controls">
    <button class="stop-btn" onclick="fetch('/stop',{method:'POST'}).then(r=>r.json()).then(d=>setStatus(d.status))">STOP</button>
    <button class="go-btn"   onclick="fetch('/go',{method:'POST'}).then(r=>r.json()).then(d=>setStatus(d.status))">GO</button>
    <button class="speak-btn" id="speakToggle" onclick="toggleSpeak()">&#128266; Speak: ON</button>
  </div>
  <div id="status">running</div>
  <div id="chat"></div>

<script>
  var speakOn = true;

  function setStatus(s) { document.getElementById('status').textContent = s; }

  function toggleSpeak() {
    speakOn = !speakOn;
    var btn = document.getElementById('speakToggle');
    if (speakOn) {
      btn.textContent = '\\u{1F50A} Speak: ON';
      btn.classList.remove('off');
    } else {
      btn.textContent = '\\u{1F507} Speak: OFF';
      btn.classList.add('off');
      window.speechSynthesis.cancel();
    }
  }

  function addBubble(text) {
    var chat = document.getElementById('chat');
    var now = new Date().toLocaleTimeString();
    var div = document.createElement('div');
    div.className = 'bubble';
    div.innerHTML = '<div class="ts">' + now + '</div>' + escapeHtml(text);
    chat.appendChild(div);
    // keep latest message visible
    div.scrollIntoView({behavior:'smooth'});
    // trim to last 20 messages
    while (chat.children.length > 20) chat.removeChild(chat.firstChild);
  }

  function escapeHtml(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  function speak(text) {
    if (!speakOn || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    var u = new SpeechSynthesisUtterance(text);
    u.rate = 1.05;
    window.speechSynthesis.speak(u);
  }

  // Connect to SSE narrator stream
  var es = new EventSource('/narrator-stream');
  es.onmessage = function(e) {
    addBubble(e.data);
    speak(e.data);
  };
  es.onerror = function() {
    // silently retry — browser handles reconnect automatically
  };
</script>
</body>
</html>
"""
