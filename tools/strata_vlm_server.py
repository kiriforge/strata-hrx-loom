#!/usr/bin/env python3
"""
Strata HRX-Loom Zero-Dependency OpenAI-Compatible Multimodal HTTP Server.
Wraps `strata_hrx_mtp --serve-stdio` (keeping LLM resident in VRAM and running
Zero-VRAM-Steal AMD streaming ViT + host-RAM VisionEmbedCache) and exposes:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/models/<id>
  - POST /v1/chat/completions  (text + OpenAI multimodal content[] with image_url, auto chat templates, auto stop sequences, optional Bearer auth & remote http(s) image fetch, stream=false|true)
  - POST /v1/completions       (legacy text completions, stream=false|true)
"""

import argparse
import base64
from collections import deque
import hmac
import ipaddress
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SUPPORTED_CHAT_FORMATS = ("auto", "chatml", "gemma", "mistral", "llama3", "generic")
MAX_REMOTE_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGES_PER_REQUEST = 8
MAX_TOTAL_IMAGE_PAYLOAD_BYTES = 14 * 1024 * 1024


def detect_chat_format(arch):
    """Infer native chat template format from GGUF architecture string."""
    a = (arch or "").strip().lower()
    if any(k in a for k in ("qwen", "internvl", "chatml", "yi")):
        return "chatml"
    if "gemma" in a:
        return "gemma"
    if any(k in a for k in ("mistral", "pixtral", "mixtral")):
        return "mistral"
    if "llama" in a:
        return "llama3"
    return "generic"


def default_stop_sequences(chat_format):
    """Return native stop sequences for a chat template when the client omits `stop`."""
    fmt = (chat_format or "generic").strip().lower()
    if fmt == "chatml":
        return ["<|im_end|>", "<|endoftext|>"]
    if fmt == "gemma":
        return ["<end_of_turn>"]
    if fmt == "mistral":
        return ["</s>"]
    if fmt == "llama3":
        return ["<|eot_id|>"]
    return []


MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_READ_TIMEOUT = float(os.environ.get("STRATA_HRX_ENGINE_TIMEOUT", "120") or "120")
DEFAULT_FIRST_TOKEN_TIMEOUT = float(os.environ.get("STRATA_HRX_FIRST_TOKEN_TIMEOUT", "600") or "600")
DEFAULT_STARTUP_TIMEOUT = float(os.environ.get("STRATA_HRX_STARTUP_TIMEOUT", "300") or "300")
DEFAULT_IMAGE_MAX_PIXELS_CAP = 4 * 1024 * 1024


def _validate_public_http_url(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported remote image scheme: {parsed.scheme}")
    host = parsed.hostname
    if not host:
        raise ValueError("Remote image URL missing hostname")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Failed to resolve remote image host: {exc}") from exc
    if not infos:
        raise ValueError("Remote image host resolved to no addresses")
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (not ip.is_global) or ip.is_multicast:
            raise ValueError(f"Blocked non-public remote image IP: {ip}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_http_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_remote_image_as_data_uri(url, timeout=15, max_bytes=MAX_REMOTE_IMAGE_BYTES):
    """Fetch an http(s):// image URL using stdlib urllib with SSRF IP validation and return a base64 data URI."""
    _validate_public_http_url(url)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": "Strata-HRX-Loom/0.3"})
    with opener.open(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"Remote image exceeds {max_bytes} bytes limit")
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if not ctype.startswith("image/"):
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            ctype = "image/png"
        elif data[:3] == b"\xff\xd8\xff":
            ctype = "image/jpeg"
        elif data[:2] == b"BM":
            ctype = "image/bmp"
        else:
            ctype = "application/octet-stream"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{ctype};base64,{b64}"


def _normalize_local_image_path(url):
    s = url.strip()
    if s.lower().startswith("file://"):
        parsed = urllib.parse.urlsplit(s)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            raise ValueError("UNC/remote file:// image paths are not allowed")
        p = urllib.parse.unquote(parsed.path)
        if len(p) >= 3 and p[0] == "/" and p[2] == ":":
            p = p[1:]
        s = p
    if s.startswith("\\\\") or s.startswith("//"):
        raise ValueError("UNC/network image paths are not allowed")
    return os.path.realpath(s)


def resolve_image_urls(images, allow_remote_images=False, allow_local_dirs=None):
    """Resolve image URLs safely: allow data: URIs, gate http(s):// on allow_remote_images, gate local paths on allow_local_dirs."""
    img_list = list(images or [])
    if len(img_list) > MAX_IMAGES_PER_REQUEST:
        raise ValueError(f"Too many images in request: {len(img_list)} exceeds limit {MAX_IMAGES_PER_REQUEST}")
    allowed_roots = [os.path.realpath(d) for d in (allow_local_dirs or []) if d]
    resolved = []
    total_payload_bytes = 0
    for url in images or []:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("Image URL must be a non-empty string")
        s = url.strip()
        low = s.lower()
        if low.startswith("data:"):
            resolved.append(s)
        elif low.startswith("http://") or low.startswith("https://"):
            if not allow_remote_images:
                raise ValueError("Remote http(s) image_url disabled (start server with --allow-remote-images)")
            resolved.append(fetch_remote_image_as_data_uri(s))
        else:
            real_p = _normalize_local_image_path(s)
            if not allowed_roots:
                raise ValueError("Local image file paths are disabled over HTTP (use data: URI or --allow-local-dir)")
            in_allowed = False
            for root in allowed_roots:
                try:
                    if os.path.commonpath([root, real_p]) == root:
                        in_allowed = True
                        break
                except ValueError:
                    continue
            if not in_allowed:
                raise ValueError("Local image path is outside allowed --allow-local-dir directories")
            resolved.append(real_p)
    for item in resolved:
        if isinstance(item, str) and item.startswith("data:"):
            total_payload_bytes += len(item)
            if total_payload_bytes > MAX_TOTAL_IMAGE_PAYLOAD_BYTES:
                raise ValueError(f"Total image payload exceeds {MAX_TOTAL_IMAGE_PAYLOAD_BYTES} bytes limit")
    return resolved


def _sanitize_user_image_markers(text):
    for tok, repl in (
        ("<|vision_start|><|image_pad|><|vision_end|>", "[image]"),
        ("<|image_pad|>", "[image_pad]"),
        ("<start_of_image>", "[start_of_image]"),
        ("<image>", "[image]"),
    ):
        if tok in text:
            text = text.replace(tok, repl)
    return text


def _extract_content_and_images(content, image_marker, images_out):
    """Extract text + ordered image URLs/paths from a message's string or content[] array."""
    if isinstance(content, str):
        return _sanitize_user_image_markers(content)
    if isinstance(content, list):
        seg = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "text":
                seg.append(_sanitize_user_image_markers(str(part.get("text", ""))))
            elif ptype in ("image_url", "image"):
                iu = part.get("image_url", "")
                url = iu.get("url", "") if isinstance(iu, dict) else str(iu or part.get("url", ""))
                if url:
                    images_out.append(url)
                    seg.append(image_marker)
        return "".join(seg)
    return str(content or "")


def flatten_openai_messages(messages, chat_format="generic"):
    """Convert OpenAI chat messages (string or multimodal content[] parts) into
    a formatted prompt string with native model image markers and an ordered list
    of image paths/data-URIs."""
    fmt = (chat_format or "generic").strip().lower()
    if fmt == "chatml":
        img_marker = "<|vision_start|><|image_pad|><|vision_end|>"
    elif fmt == "gemma":
        img_marker = "<start_of_image>"
    else:
        img_marker = "<image>"

    images = []
    turns = []
    for msg in messages or []:
        role = str(msg.get("role", "user")).strip().lower()
        text = _extract_content_and_images(msg.get("content", ""), img_marker, images)
        turns.append((role, text))

    if fmt == "chatml":
        parts = []
        for role, text in turns:
            r = role if role in ("system", "user", "assistant") else "user"
            parts.append(f"<|im_start|>{r}\n{text}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts), images

    if fmt == "gemma":
        parts = []
        sys_buf = []
        for role, text in turns:
            if role == "system":
                if text:
                    sys_buf.append(text)
                continue
            if role == "assistant":
                parts.append(f"<start_of_turn>model\n{text}<end_of_turn>\n")
            else:
                if sys_buf:
                    text = "\n\n".join(sys_buf) + ("\n\n" + text if text else "")
                    sys_buf.clear()
                parts.append(f"<start_of_turn>user\n{text}<end_of_turn>\n")
        if sys_buf:
            parts.append("<start_of_turn>user\n" + "\n\n".join(sys_buf) + "<end_of_turn>\n")
        parts.append("<start_of_turn>model\n")
        return "".join(parts), images

    if fmt == "mistral":
        parts = []
        sys_buf = []
        for role, text in turns:
            if role == "system":
                if text:
                    sys_buf.append(text)
                continue
            if role == "assistant":
                parts.append(f" {text}</s>")
            else:
                if sys_buf:
                    text = "\n\n".join(sys_buf) + ("\n\n" + text if text else "")
                    sys_buf.clear()
                parts.append(f"[INST]{text}[/INST]")
        if sys_buf:
            parts.append("[INST]" + "\n\n".join(sys_buf) + "[/INST]")
        return "".join(parts), images

    if fmt == "llama3":
        parts = []
        for role, text in turns:
            r = role if role in ("system", "user", "assistant") else "user"
            parts.append(f"<|start_header_id|>{r}<|end_header_id|>\n\n{text}<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts), images

    parts = []
    for role, text in turns:
        if role == "system":
            prefix = "System: "
        elif role == "assistant":
            prefix = "Assistant: "
        else:
            prefix = "User: "
        parts.append(prefix + text + "\n")
    parts.append("Assistant:")
    return "".join(parts), images


class StrataStdioBackend:
    """Thread-safe controller for a resident `strata_hrx_mtp --serve-stdio` subprocess."""

    def __init__(self, cmd, model_id="strata-hrx-loom", chat_format="auto", read_timeout=DEFAULT_READ_TIMEOUT, first_token_timeout=DEFAULT_FIRST_TOKEN_TIMEOUT):
        self.cmd = list(cmd)
        self.model_id = model_id
        self._chat_format_arg = chat_format
        self.read_timeout = float(read_timeout)
        self.first_token_timeout = max(float(first_token_timeout), self.read_timeout)
        self.lock = threading.Lock()
        self.proc = None
        self._stdout_q = queue.Queue()
        self._stderr_tail = deque(maxlen=64)
        self.ready_info = {}
        self.chat_format = "generic"
        with self.lock:
            self._spawn_locked()

    def _cleanup_proc_locked(self):
        proc = self.proc
        self.proc = None
        self._stdout_q = queue.Queue()
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            except Exception:
                pass

    def _spawn_locked(self):
        self._cleanup_proc_locked()
        self._stderr_tail.clear()
        proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.proc = proc
        q = queue.Queue()
        self._stdout_q = q
        tail = self._stderr_tail

        def _drain_stderr():
            try:
                for ln in proc.stderr:
                    tail.append(ln)
            except Exception:
                pass

        def _read_stdout():
            try:
                while True:
                    ln = proc.stdout.readline()
                    q.put(ln)
                    if not ln:
                        break
            except Exception as exc:
                q.put(exc)

        threading.Thread(target=_drain_stderr, daemon=True).start()
        threading.Thread(target=_read_stdout, daemon=True).start()
        self.ready_info = self._wait_ready_locked()
        arch = self.ready_info.get("arch", "")
        self.chat_format = detect_chat_format(arch) if self._chat_format_arg == "auto" else self._chat_format_arg

    def _ensure_alive_locked(self):
        if self.proc is None or self.proc.poll() is not None:
            self._spawn_locked()

    def _read_event_locked(self, timeout=None):
        t = self.read_timeout if timeout is None else float(timeout)
        while True:
            try:
                item = self._stdout_q.get(timeout=t)
            except queue.Empty as exc:
                self._cleanup_proc_locked()
                raise RuntimeError(f"strata_hrx_mtp timed out after {t:.1f}s") from exc
            if isinstance(item, Exception):
                self._cleanup_proc_locked()
                raise RuntimeError(f"strata_hrx_mtp stdout error: {item}") from item
            line = item
            if not line:
                rc = self.proc.poll() if self.proc else None
                err_tail = "".join(self._stderr_tail)[-800:]
                self._cleanup_proc_locked()
                raise RuntimeError(f"strata_hrx_mtp exited unexpectedly (rc={rc}): {err_tail}")
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                return json.loads(line)
            except Exception:
                continue

    def _wait_ready_locked(self):
        while True:
            ev = self._read_event_locked(timeout=DEFAULT_STARTUP_TIMEOUT)
            if ev.get("event") == "ready":
                return ev
            if ev.get("event") == "error":
                self._cleanup_proc_locked()
                raise RuntimeError(f"Backend startup error: {ev.get('message')}")

    def health(self):
        proc = self.proc
        alive = (proc is not None and proc.poll() is None)
        return {
            "status": "ok" if alive else "degraded",
            "alive": alive,
            "busy": self.lock.locked(),
            "arch": self.ready_info.get("arch", ""),
        }

    def generate_stream(self, req_payload):
        """Yields (event_dict) from backend until 'done' or 'error', draining on early close."""
        with self.lock:
            self._ensure_alive_locked()
            try:
                self.proc.stdin.write(json.dumps(req_payload, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
            except Exception as exc:
                self._cleanup_proc_locked()
                raise RuntimeError(f"strata_hrx_mtp stdin write failed: {exc}") from exc
            finished = False
            got_first_event = False
            try:
                while True:
                    cur_timeout = self.read_timeout if got_first_event else self.first_token_timeout
                    ev = self._read_event_locked(timeout=cur_timeout)
                    got_first_event = True
                    if ev.get("event") in ("done", "error"):
                        finished = True
                    yield ev
                    if finished:
                        break
            finally:
                # Keep stdio framing synchronized if consumer disconnected mid-stream.
                while not finished and self.proc is not None and self.proc.poll() is None:
                    try:
                        ev = self._read_event_locked(timeout=15.0)
                        if ev.get("event") in ("done", "error"):
                            finished = True
                    except Exception:
                        self._cleanup_proc_locked()
                        break

    def close(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self._cleanup_proc_locked()


def _model_descriptor(backend):
    return {
        "id": backend.model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "strata-hrx-loom",
        "arch": backend.ready_info.get("arch", ""),
        "chat_format": getattr(backend, "chat_format", "generic"),
    }


def make_handler(backend, api_key="", allow_remote_images=False, allow_local_dirs=None, cors_origin="", max_image_pixels=0):
    effective_max_pixels_cap = int(max_image_pixels) if int(max_image_pixels or 0) > 0 else DEFAULT_IMAGE_MAX_PIXELS_CAP
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60.0

        def log_message(self, fmt, *args):
            sys.stderr.write("[HTTP] " + (fmt % args) + "\n")

        def _send_cors(self):
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code, obj, close=False):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, code, message, err_type="invalid_request_error", err_code=None, close=False):
            self._send_json(code, {"error": {"message": message, "type": err_type, "code": err_code}}, close=close)

        def _check_auth(self, close_on_fail=False):
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            token = hdr[7:].strip() if hdr.startswith("Bearer ") else ""
            if not token or not hmac.compare_digest(token, api_key):
                self._send_error_json(401, "Invalid or missing Bearer API key", "authentication_error", "invalid_api_key", close=close_on_fail)
                return False
            return True

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                try:
                    ev = backend.health()
                    self._send_json(200, {
                        "status": ev.get("status", "ok"),
                        "arch": ev.get("arch", backend.ready_info.get("arch", "")),
                        "model": backend.model_id,
                        "chat_format": getattr(backend, "chat_format", "generic"),
                    })
                except Exception as exc:
                    self._send_error_json(500, str(exc), "server_error")
                return
            if not self._check_auth():
                return
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [_model_descriptor(backend)],
                })
                return
            for prefix in ("/v1/models/", "/models/"):
                if path.startswith(prefix):
                    req_model = urllib.parse.unquote(path[len(prefix):])
                    if req_model == backend.model_id:
                        self._send_json(200, _model_descriptor(backend))
                    else:
                        self._send_error_json(404, f"Model not found: {req_model}", "invalid_request_error", "model_not_found")
                    return
            self._send_error_json(404, f"Unknown path: {self.path}")

        def _build_gen_req(self, body, prompt, images, default_stops=None):
            req = {
                "cmd": "generate",
                "prompt": prompt,
                "max_tokens": int(body.get("max_tokens", 256)),
                "temperature": float(body.get("temperature", 0.0)),
            }
            if images:
                req["images"] = images
            if "top_p" in body:
                req["top_p"] = float(body["top_p"])
            if "top_k" in body:
                req["top_k"] = int(body["top_k"])
            if "seed" in body:
                req["seed"] = int(body["seed"])
            if "stop" in body and body["stop"] is not None:
                st = body["stop"]
                req["stop"] = [st] if isinstance(st, str) else list(st)
            elif default_stops:
                req["stop"] = list(default_stops)
            if "image_max_pixels" in body:
                req_mp = int(body["image_max_pixels"])
                if req_mp > 0:
                    req["image_max_pixels"] = min(req_mp, effective_max_pixels_cap)
            return req

        def _handle_completions(self, body):
            raw_prompt = body.get("prompt", "")
            if isinstance(raw_prompt, list):
                prompt = str(raw_prompt[0]) if raw_prompt else ""
            else:
                prompt = str(raw_prompt)
            try:
                images = resolve_image_urls(list(body.get("images", [])), allow_remote_images=allow_remote_images)
            except Exception as exc:
                self._send_error_json(400, f"Image fetch error: {exc}")
                return
            try:
                req = self._build_gen_req(body, prompt, images)
            except (TypeError, ValueError) as exc:
                self._send_error_json(400, f"Invalid generation parameters: {exc}")
                return
            req_id = "cmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())
            model_name = str(body.get("model", backend.model_id))
            stream = bool(body.get("stream", False))

            if stream:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for ev in backend.generate_stream(req):
                        etype = ev.get("event")
                        if etype == "token":
                            chunk = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": ev.get("text", ""), "finish_reason": None}],
                            }
                            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                            self.wfile.flush()
                        elif etype == "done":
                            chunk = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": "", "finish_reason": ev.get("finish_reason", "stop")}],
                                "usage": {
                                    "prompt_tokens": ev.get("prompt_tokens", 0),
                                    "completion_tokens": ev.get("generated_tokens", 0),
                                    "total_tokens": ev.get("prompt_tokens", 0) + ev.get("generated_tokens", 0),
                                },
                            }
                            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        elif etype == "error":
                            err_chunk = {"error": {"message": ev.get("message", "backend error"), "type": "server_error"}}
                            self.wfile.write(("data: " + json.dumps(err_chunk) + "\n\n").encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                except Exception as exc:
                    sys.stderr.write(f"[HTTP] stream error: {exc}\n")
                    try:
                        err_chunk = {"error": {"message": str(exc), "type": "server_error"}}
                        self.wfile.write(("data: " + json.dumps(err_chunk) + "\n\n").encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            tokens_text = []
            done_ev = None
            try:
                for ev in backend.generate_stream(req):
                    if ev.get("event") == "token":
                        tokens_text.append(ev.get("text", ""))
                    elif ev.get("event") == "done":
                        done_ev = ev
                    elif ev.get("event") == "error":
                        self._send_error_json(500, ev.get("message", "backend error"), "server_error")
                        return
            except Exception as exc:
                self._send_error_json(500, str(exc), "server_error")
                return

            done_ev = done_ev or {}
            pt = int(done_ev.get("prompt_tokens", 0))
            ct = int(done_ev.get("generated_tokens", len(tokens_text)))
            self._send_json(200, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": "".join(tokens_text),
                    "finish_reason": done_ev.get("finish_reason", "stop"),
                }],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                },
            })

        def do_POST(self):
            if not self._check_auth(close_on_fail=True):
                return
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
                self._send_error_json(404, f"Unknown path: {self.path}", close=True)
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send_error_json(415, f"Unsupported or missing Content-Type: {ctype or '(none)'} (expected application/json)", close=True)
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                if clen < 0 or clen > MAX_BODY_BYTES:
                    self._send_error_json(413, f"Request body exceeds {MAX_BODY_BYTES} bytes limit", close=True)
                    return
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_error_json(400, f"Invalid JSON: {exc}")
                return

            if path in ("/v1/completions", "/completions"):
                self._handle_completions(body)
                return

            messages = body.get("messages", [])
            req_chat_fmt = str(body.get("chat_format", getattr(backend, "chat_format", "generic")))
            prompt, raw_images = flatten_openai_messages(messages, chat_format=req_chat_fmt)
            if not messages and "prompt" in body:
                prompt = str(body["prompt"])
                raw_images = list(body.get("images", []))
            try:
                images = resolve_image_urls(raw_images, allow_remote_images=allow_remote_images, allow_local_dirs=allow_local_dirs)
            except Exception as exc:
                self._send_error_json(400, f"Image fetch error: {exc}")
                return

            try:
                req = self._build_gen_req(body, prompt, images, default_stops=default_stop_sequences(req_chat_fmt))
            except (TypeError, ValueError) as exc:
                self._send_error_json(400, f"Invalid generation parameters: {exc}")
                return
            req_id = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())
            model_name = str(body.get("model", backend.model_id))
            stream = bool(body.get("stream", False))

            if stream:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    # OpenAI SDK spec: initial delta announces assistant role
                    init_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    self.wfile.write(("data: " + json.dumps(init_chunk) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                    for ev in backend.generate_stream(req):
                        etype = ev.get("event")
                        if etype == "token":
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": ev.get("text", "")}, "finish_reason": None}],
                            }
                            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                            self.wfile.flush()
                        elif etype == "done":
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                                "usage": {
                                    "prompt_tokens": ev.get("prompt_tokens", 0),
                                    "completion_tokens": ev.get("generated_tokens", 0),
                                    "total_tokens": ev.get("prompt_tokens", 0) + ev.get("generated_tokens", 0),
                                },
                                "strata_vision": {
                                    "vision_images": ev.get("vision_images", 0),
                                    "vision_tokens": ev.get("vision_tokens", 0),
                                    "vision_cache_hits": ev.get("vision_cache_hits", 0),
                                    "vision_ms": ev.get("vision_ms", 0.0),
                                },
                            }
                            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        elif etype == "error":
                            err_chunk = {"error": {"message": ev.get("message", "backend error"), "type": "server_error"}}
                            self.wfile.write(("data: " + json.dumps(err_chunk) + "\n\n").encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                except Exception as exc:
                    sys.stderr.write(f"[HTTP] stream error: {exc}\n")
                    try:
                        err_chunk = {"error": {"message": str(exc), "type": "server_error"}}
                        self.wfile.write(("data: " + json.dumps(err_chunk) + "\n\n").encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            # Non-streaming response
            tokens_text = []
            done_ev = None
            try:
                for ev in backend.generate_stream(req):
                    if ev.get("event") == "token":
                        tokens_text.append(ev.get("text", ""))
                    elif ev.get("event") == "done":
                        done_ev = ev
                    elif ev.get("event") == "error":
                        self._send_error_json(500, ev.get("message", "backend error"), "server_error")
                        return
            except Exception as exc:
                self._send_error_json(500, str(exc), "server_error")
                return

            done_ev = done_ev or {}
            pt = int(done_ev.get("prompt_tokens", 0))
            ct = int(done_ev.get("generated_tokens", len(tokens_text)))
            self._send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(tokens_text)},
                    "finish_reason": done_ev.get("finish_reason", "stop"),
                }],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                },
                "strata_vision": {
                    "vision_images": done_ev.get("vision_images", 0),
                    "vision_tokens": done_ev.get("vision_tokens", 0),
                    "vision_cache_hits": done_ev.get("vision_cache_hits", 0),
                    "vision_ms": done_ev.get("vision_ms", 0.0),
                },
            })

    return OpenAIHandler


def build_server(backend, host="127.0.0.1", port=8080, api_key="", allow_remote_images=False, allow_local_dirs=None, cors_origin="", max_image_pixels=0):
    return ThreadingHTTPServer((host, port), make_handler(backend, api_key=api_key, allow_remote_images=allow_remote_images, allow_local_dirs=allow_local_dirs, cors_origin=cors_origin, max_image_pixels=max_image_pixels))


def main():
    ap = argparse.ArgumentParser(description="Strata HRX-Loom OpenAI-Compatible Multimodal HTTP Server")
    ap.add_argument("--exe", required=True, help="Path to strata_hrx_mtp executable")
    ap.add_argument("--model", required=True, help="Path to LLM GGUF model")
    ap.add_argument("--mmproj", default="", help="Optional multimodal mmproj GGUF path")
    ap.add_argument("--image-max-pixels", type=int, default=0, help="Dynamic aspect-ratio max pixels (0=fixed)")
    ap.add_argument("--kv-type", default="f16", help="KV cache type (f32|f16|q8_0|q4_0)")
    ap.add_argument("--prefill-chunk", type=int, default=256, help="Prefill chunk size")
    ap.add_argument("--device", default="", help="Optional HAL device URI")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--model-id", default="", help="Public model ID returned by /v1/models")
    ap.add_argument("--chat-format", default="auto", choices=SUPPORTED_CHAT_FORMATS,
                    help="Chat template format (auto detects from GGUF arch)")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key required for /v1/* endpoints")
    ap.add_argument("--allow-remote-images", action="store_true",
                    help="Allow fetching http(s):// image_url entries into data URIs (public IPs only)")
    ap.add_argument("--allow-local-dir", action="append", default=[],
                    help="Explicitly allow reading local image paths under this directory (repeatable)")
    ap.add_argument("--cors-origin", default="",
                    help="Optional Access-Control-Allow-Origin header value (disabled by default)")
    args = ap.parse_args()

    cmd = [
        args.exe,
        "--model", args.model,
        "--serve-stdio",
        "--kv-type", args.kv_type,
        "--prefill-chunk", str(args.prefill_chunk),
    ]
    if args.mmproj:
        cmd.extend(["--mmproj", args.mmproj])
    if args.image_max_pixels > 0:
        cmd.extend(["--image-max-pixels", str(args.image_max_pixels)])
    if args.device:
        cmd.extend(["--device", args.device])

    model_id = args.model_id or os.path.splitext(os.path.basename(args.model))[0]
    backend = StrataStdioBackend(cmd, model_id=model_id, chat_format=args.chat_format)
    srv = build_server(backend, host=args.host, port=args.port,
                       api_key=args.api_key, allow_remote_images=args.allow_remote_images,
                       allow_local_dirs=args.allow_local_dir, cors_origin=args.cors_origin,
                       max_image_pixels=args.image_max_pixels)
    actual_port = srv.server_address[1]
    print(f"[STRATA-HTTP] Ready on http://{args.host}:{actual_port}/v1 (model={model_id}, chat_format={backend.chat_format}, auth={'on' if args.api_key else 'off'}, remote_img={'on' if args.allow_remote_images else 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        backend.close()


if __name__ == "__main__":
    main()
