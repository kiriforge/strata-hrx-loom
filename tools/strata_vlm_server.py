#!/usr/bin/env python3
"""
Strata HRX-Loom Zero-Dependency OpenAI-Compatible Multimodal HTTP Server.
Wraps `strata_hrx_mtp --serve-stdio` (keeping LLM resident in VRAM and running
Zero-VRAM-Steal AMD streaming ViT + host-RAM VisionEmbedCache) and exposes:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/models/<id>
  - POST /v1/chat/completions  (text + OpenAI multimodal content[] with image_url, auto chat templates, stream=false|true)
  - POST /v1/completions       (legacy text completions, stream=false|true)
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SUPPORTED_CHAT_FORMATS = ("auto", "chatml", "gemma", "mistral", "llama3", "generic")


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


def _extract_content_and_images(content, image_marker, images_out):
    """Extract text + ordered image URLs/paths from a message's string or content[] array."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        seg = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "text":
                seg.append(str(part.get("text", "")))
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
        # Gemma folds leading system instructions into the first user turn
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
            parts.append(f"<start_of_turn>user\n" + "\n\n".join(sys_buf) + "<end_of_turn>\n")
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
            parts.append(f"[INST]" + "\n\n".join(sys_buf) + "[/INST]")
        return "".join(parts), images

    if fmt == "llama3":
        parts = []
        for role, text in turns:
            r = role if role in ("system", "user", "assistant") else "user"
            parts.append(f"<|start_header_id|>{r}<|end_header_id|>\n\n{text}<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts), images

    # Default "generic"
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

    def __init__(self, cmd, model_id="strata-hrx-loom", chat_format="auto"):
        self.cmd = list(cmd)
        self.model_id = model_id
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.ready_info = self._wait_ready()
        arch = self.ready_info.get("arch", "")
        self.chat_format = detect_chat_format(arch) if chat_format == "auto" else chat_format

    def _read_event(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                err_tail = ""
                try:
                    err_tail = self.proc.stderr.read()[-800:] if self.proc.stderr else ""
                except Exception:
                    pass
                raise RuntimeError(f"strata_hrx_mtp exited unexpectedly (rc={rc}): {err_tail}")
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                return json.loads(line)
            except Exception:
                continue

    def _wait_ready(self):
        while True:
            ev = self._read_event()
            if ev.get("event") == "ready":
                return ev
            if ev.get("event") == "error":
                raise RuntimeError(f"Backend startup error: {ev.get('message')}")

    def health(self):
        with self.lock:
            self.proc.stdin.write(json.dumps({"cmd": "health"}) + "\n")
            self.proc.stdin.flush()
            return self._read_event()

    def generate_stream(self, req_payload):
        """Yields (event_dict) from backend until 'done' or 'error'."""
        with self.lock:
            self.proc.stdin.write(json.dumps(req_payload) + "\n")
            self.proc.stdin.flush()
            while True:
                ev = self._read_event()
                yield ev
                if ev.get("event") in ("done", "error"):
                    break

    def close(self):
        with self.lock:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.terminate()


def _model_descriptor(backend):
    return {
        "id": backend.model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "strata-hrx-loom",
        "arch": backend.ready_info.get("arch", ""),
        "chat_format": getattr(backend, "chat_format", "generic"),
    }


def make_handler(backend):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[HTTP] " + (fmt % args) + "\n")

        def _send_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
                    self._send_json(500, {"error": str(exc)})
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
                        self._send_json(404, {"error": {"message": f"Model not found: {req_model}"}})
                    return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def _build_gen_req(self, body, prompt, images):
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
            if "image_max_pixels" in body:
                req["image_max_pixels"] = int(body["image_max_pixels"])
            return req

        def _handle_completions(self, body):
            raw_prompt = body.get("prompt", "")
            if isinstance(raw_prompt, list):
                prompt = str(raw_prompt[0]) if raw_prompt else ""
            else:
                prompt = str(raw_prompt)
            images = list(body.get("images", []))
            req = self._build_gen_req(body, prompt, images)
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
                            err_chunk = {"error": {"message": ev.get("message", "backend error")}}
                            self.wfile.write(("data: " + json.dumps(err_chunk) + "\n\n").encode("utf-8"))
                            self.wfile.flush()
                except Exception as exc:
                    sys.stderr.write(f"[HTTP] stream error: {exc}\n")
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
                        self._send_json(500, {"error": {"message": ev.get("message", "backend error")}})
                        return
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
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
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if path in ("/v1/completions", "/completions"):
                self._handle_completions(body)
                return

            messages = body.get("messages", [])
            req_chat_fmt = str(body.get("chat_format", getattr(backend, "chat_format", "generic")))
            prompt, images = flatten_openai_messages(messages, chat_format=req_chat_fmt)
            if not messages and "prompt" in body:
                prompt = str(body["prompt"])
                images = list(body.get("images", []))

            req = self._build_gen_req(body, prompt, images)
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
                            err_chunk = {"error": {"message": ev.get("message", "backend error")}}
                            self.wfile.write(("data: " + json.dumps(err_chunk) + "\n\n").encode("utf-8"))
                            self.wfile.flush()
                except Exception as exc:
                    sys.stderr.write(f"[HTTP] stream error: {exc}\n")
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
                        self._send_json(500, {"error": {"message": ev.get("message", "backend error")}})
                        return
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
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


def build_server(backend, host="127.0.0.1", port=8080):
    return ThreadingHTTPServer((host, port), make_handler(backend))


def main():
    ap = argparse.ArgumentParser(description="Strata HRX-Loom OpenAI-Compatible Multimodal HTTP Server")
    ap.add_argument("--exe", required=True, help="Path to strata_hrx_mtp executable")
    ap.add_argument("--model", required=True, help="Path to LLM GGUF model")
    ap.add_argument("--mmproj", default="", help="Optional multimodal mmproj GGUF path")
    ap.add_argument("--image-max-pixels", type=int, default=0, help="Dynamic aspect-ratio max pixels (0=fixed)")
    ap.add_argument("--kv-type", default="f16", help="KV cache type (f16 or fp8)")
    ap.add_argument("--prefill-chunk", type=int, default=256, help="Prefill chunk size")
    ap.add_argument("--device", default="", help="Optional HAL device URI")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--model-id", default="", help="Public model ID returned by /v1/models")
    ap.add_argument("--chat-format", default="auto", choices=SUPPORTED_CHAT_FORMATS,
                    help="Chat template format (auto detects from GGUF arch)")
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
    srv = build_server(backend, host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    print(f"[STRATA-HTTP] Ready on http://{args.host}:{actual_port}/v1 (model={model_id}, chat_format={backend.chat_format})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        backend.close()


if __name__ == "__main__":
    main()
