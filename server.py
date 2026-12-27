#!/usr/bin/env python3
"""
Zero-dependency OpenAI-compatible local API server for the standalone HRX-Loom engine.

Wraps `strata_hrx_mtp --serve-stdio` (keeps model resident in VRAM across requests)
and exposes:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/models/<id>
  - POST /v1/completions        (stream: true / false)
  - POST /v1/chat/completions   (stream: true / false, Qwen4 <|im_start|> template,
                                 <think>...</think> -> reasoning_content separation,
                                 multi-turn Prefix Cache restoration LRU)

Environment variables (used as defaults when corresponding CLI flags are omitted):
  - STRATA_HRX_EXE             Path to strata_hrx_mtp executable (default: ./build/strata_hrx_mtp[.exe])
  - STRATA_HRX_MODEL           Path to GGUF model file (required if --model is omitted)
  - STRATA_HRX_NGRAM           Optional path to ngram table or "auto" (auto-detected by engine)
  - STRATA_HRX_DEVICE          Optional GPU device selector
  - STRATA_HRX_LOOM_BIN_DIR    Optional directory prepended to PATH for engine runtime DLLs
  - STRATA_HRX_MAX_SEQ           Optional maximum sequence length passed via --max-seq
  - STRATA_HRX_PREFILL_CHUNK     Optional prefill batch chunk size passed via --prefill-chunk (>= 1)
  - STRATA_HRX_VRAM_BUDGET_MB    Optional VRAM budget in MiB passed via --vram-budget-mb (0=auto)
  - STRATA_HRX_OFFLOAD           Optional offload mode: auto|gtt|staging|none
  - STRATA_HRX_KV_TYPE           Optional KV cache type: f32|f16|q8_0
  - STRATA_HRX_KV_OFFLOAD        Optional KV cache placement: auto|vram|gtt
  - STRATA_HRX_DFLASH            Optional DFlash-2 drafter GGUF path passed via --dflash
  - STRATA_HRX_DFLASH_BLOCK      Optional DFlash-2 draft block size passed via --dflash-block (>= 1)
  - STRATA_HRX_SUFFIX            Optional SuffixDrafter mode: auto|0|1
  - STRATA_HRX_IQ_REPACK         Optional lossless RepackR4 mode: auto|0|1
  - STRATA_HRX_PREFIX_SLOTS      Optional KV prefix cache slot count (>= 1, default: engine default)
  - STRATA_HRX_PREFIX_CACHE_DIR  Optional KV prefix cache disk persistence directory
  - STRATA_HRX_CHAT_TEMPLATE     Optional chat template override: auto|qwen|gemma|llama3|muse
  - STRATA_HRX_ALIAS             Optional public model alias (default: derived from GGUF filename)
  - STRATA_HRX_AUTO_UNLOAD       Optional idle seconds before unloading engine (0=disabled)
  - STRATA_HRX_API_KEY           Optional Bearer / x-api-key API key required for /v1/* endpoints
  - STRATA_HRX_MAX_BODY_BYTES    Optional max HTTP request body size in bytes (default: 16 MiB)

Uses only Python standard library (no pip packages required).
Default bind: 127.0.0.1:8088 (avoids conflict with existing port 8080 servers).
"""
import argparse
import collections
import hashlib
import hmac
import io
import json
import math
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_VERSION = "0.3.1"
OPEN_THINK_TAG = "<think>"
CLOSE_THINK_TAG = "</think>"
MUSE_BOS_TAG = "<|begin_of_text|>"
MUSE_EOT_TAG = "<|eot|>"
MUSE_EOS_TAG = "<|end_of_text|>"
MUSE_EOM_TAG = "<|eom|>"
MUSE_DEFAULT_STOP_TOKENS = (MUSE_EOT_TAG, MUSE_EOS_TAG)
_MUSE_HEADERS = (
    ("<|start|>assistant to=self<|message|>", "reasoning"),
    ("<|start|>assistant to=user<|message|>", "content"),
    ("<|start|>assistant<|message|>", "content"),
    ("to=self<|message|>", "reasoning"),
    ("to=user<|message|>", "content"),
    ("<|message|>", "content"),
)
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_ENGINE_READ_TIMEOUT = float(os.environ.get("STRATA_HRX_ENGINE_TIMEOUT", "120") or "120")
DEFAULT_ENGINE_FIRST_TOKEN_TIMEOUT = float(os.environ.get("STRATA_HRX_FIRST_TOKEN_TIMEOUT", "600") or "600")
DEFAULT_ENGINE_STARTUP_TIMEOUT = float(os.environ.get("STRATA_HRX_STARTUP_TIMEOUT", "300") or "300")
DEFAULT_MAX_SEQ_ESTIMATE = 4096
DEFAULT_CHAT_CACHE_SIZE = 64
VALID_OFFLOAD_MODES = ("auto", "gtt", "staging", "none")
VALID_KV_TYPES = ("f32", "f16", "q8_0", "q4_0")
VALID_KV_OFFLOAD_MODES = ("auto", "vram", "gtt")
VALID_AUTO_TOGGLE_MODES = ("auto", "0", "1")
VALID_CHAT_TEMPLATES = ("auto", "qwen", "gemma", "llama3", "muse")
VALID_REASONING_EFFORTS = ("off", "none", "minimal", "low", "medium", "high", "xhigh")


class RequestValidationError(ValueError):
    """Raised when an HTTP client sends a malformed or invalid request (HTTP 400)."""


class PayloadTooLargeError(ValueError):
    """Raised when Content-Length exceeds configured maximum body size (HTTP 413)."""


class EngineCrashedError(RuntimeError):
    """Raised when the resident engine subprocess exits unexpectedly or fails stdio I/O."""


def resolve_default_exe() -> str:
    env_exe = os.environ.get("STRATA_HRX_EXE", "").strip()
    if env_exe:
        return env_exe
    candidates = (
        ("strata_hrx_mtp.exe", "strata_hrx_mtp")
        if os.name == "nt"
        else ("strata_hrx_mtp", "strata_hrx_mtp.exe")
    )
    for base in (os.path.join(SCRIPT_DIR, "build"), SCRIPT_DIR):
        for name in candidates:
            path = os.path.join(base, name)
            if os.path.isfile(path):
                return path
    return os.path.join(SCRIPT_DIR, "build", candidates[0])


def parse_env_positive_int(name: str, default: int | None = None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {name}={raw!r}: must be a positive integer") from e
    if value <= 0:
        raise ValueError(f"Invalid {name}={value}: must be a positive integer")
    return value


def parse_env_nonneg_int(name: str, default: int | None = None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {name}={raw!r}: must be a non-negative integer") from e
    if value < 0:
        raise ValueError(f"Invalid {name}={value}: must be a non-negative integer")
    return value


def parse_env_nonneg_float(name: str, default: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {name}={raw!r}: must be a non-negative number") from e
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Invalid {name}={value}: must be a finite non-negative number")
    return value


def parse_env_max_seq() -> int | None:
    return parse_env_positive_int("STRATA_HRX_MAX_SEQ", None)


def resolve_chat_template(arch: str, override: str = "auto") -> str:
    ov = (override or "auto").strip().lower()
    if ov in ("qwen", "gemma", "llama3", "muse"):
        return ov
    a = (arch or "").strip().lower()
    if a.startswith("muse") or "glimmer" in a:
        return "muse"
    if a.startswith("gemma"):
        return "gemma"
    if a.startswith("llama") or a.startswith("mistral"):
        return "llama3"
    return "qwen"


def _is_ngram_auto(ngram: str) -> bool:
    return not ngram or ngram.strip().lower() == "auto"


def _normalize_message_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for x in content:
            if isinstance(x, dict):
                xtype = x.get("type")
                if xtype in ("image_url", "image"):
                    raise RequestValidationError("Image inputs are not supported by text-only server.py; use tools/strata_vlm_server.py")
                if xtype == "text":
                    parts.append(x.get("text", ""))
        return "".join(parts)
    raise RequestValidationError("message.content must be a string, array, or null")


def _estimate_tokens(text: str) -> int:
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return (ascii_chars + 2) // 3 + non_ascii + 1


def _compute_history_key(history_pairs: list[tuple[str, str]]) -> str:
    payload = json.dumps(history_pairs, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8", errors="surrogatepass")).hexdigest()


class ChatHistoryCache:
    """Thread-safe bounded LRU mapping conversation history prefix hashes to raw assistant outputs."""

    def __init__(self, maxsize: int = DEFAULT_CHAT_CACHE_SIZE):
        self.maxsize = max(0, int(maxsize))
        self._lock = threading.Lock()
        self._data: collections.OrderedDict[str, str] = collections.OrderedDict()

    def get(self, key: str) -> str | None:
        if self.maxsize <= 0:
            return None
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key: str, raw_text: str) -> None:
        if self.maxsize <= 0:
            return
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = raw_text
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _should_cache_assistant_reply(done_ev: dict, raw_full_text: str, stop: list[str]) -> bool:
    if done_ev.get("finish_reason") != "stop":
        return False
    if done_ev.get("hit_stop") is True:
        return False
    stop_reason = done_ev.get("stop_reason")
    if isinstance(stop_reason, str) and stop_reason not in ("eos", "eot"):
        return False
    if stop and any(s and raw_full_text.endswith(s) for s in stop):
        return False
    return True


def _render_turn(tmpl: str, role: str, content: str) -> str:
    if tmpl == "muse":
        if role in ("assistant", "model"):
            if content.startswith("<|start|>assistant"):
                rendered = content
            elif content.startswith((" to=", "to=", "<|message|>")):
                rendered = f"<|start|>assistant{content}"
            else:
                rendered = f"<|start|>assistant<|message|>{content}"
            if not rendered.endswith((MUSE_EOT_TAG, MUSE_EOS_TAG)):
                rendered += MUSE_EOT_TAG
            return rendered
        return f"<|start|>{role}<|message|>{content}{MUSE_EOT_TAG}"
    if tmpl == "gemma":
        return f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
    if tmpl == "llama3":
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def _generation_prefix(tmpl: str) -> str:
    if tmpl == "muse":
        return "<|start|>assistant"
    if tmpl == "gemma":
        return "<start_of_turn>model\n"
    if tmpl == "llama3":
        return "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return "<|im_start|>assistant\n"


def _effective_stop_tokens(user_stop: list[str], tmpl: str) -> list[str]:
    if tmpl != "muse":
        return user_stop
    out = list(user_stop)
    for tok in MUSE_DEFAULT_STOP_TOKENS:
        if tok not in out:
            out.append(tok)
    return out


def _format_tools_instruction(tools: list[dict], tool_choice, tmpl: str) -> str:
    if not tools or tool_choice == "none":
        return ""
    tool_lines = [json.dumps(t, ensure_ascii=False) for t in tools]
    joined = "\n".join(tool_lines)
    if tmpl == "muse":
        inst = (
            "# Tools\n\n"
            "You have access to the following tools:\n"
            "<tools>\n"
            f"{joined}\n"
            "</tools>\n\n"
            "To invoke a tool, output: to=<tool_name><|message|><json_arguments><|eom|>"
        )
    else:
        inst = (
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n"
            f"{joined}\n"
            "</tools>\n\n"
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            "</tool_call>"
        )
    if tool_choice == "required":
        inst += "\n\nYou must call at least one tool."
    elif isinstance(tool_choice, dict):
        fn = (tool_choice.get("function") or {}).get("name")
        if isinstance(fn, str) and fn:
            inst += f'\n\nYou must call the function "{fn}".'
    return inst


def _format_assistant_tool_calls(tool_calls: list[dict], tmpl: str) -> str:
    parts: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn_obj.get("name", "")
        raw_args = fn_obj.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except json.JSONDecodeError:
                args_obj = raw_args
        else:
            args_obj = raw_args
        if tmpl == "muse":
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(args_obj, ensure_ascii=False)
            parts.append(f"<|start|>assistant to={name}<|message|>{args_str}{MUSE_EOM_TAG}")
        else:
            payload = {"name": name, "arguments": args_obj}
            parts.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(parts) if tmpl != "muse" else "".join(parts)


def format_chat_prompt(
    messages: list[dict],
    *,
    arch: str = "qwen4exp",
    template: str = "auto",
    raw_think: bool = False,
    chat_cache: ChatHistoryCache | None = None,
    max_seq: int | None = None,
    tools: list[dict] | None = None,
    tool_choice=None,
    reasoning_effort: str | None = None,
) -> str:
    tmpl = resolve_chat_template(arch, template)
    rendered_entries: list[tuple[str, str, str | None]] = []
    history_pairs: list[tuple[str, str]] = []
    pending_system: list[str] = []
    bos_prefix = MUSE_BOS_TAG if tmpl == "muse" else ""
    gen_prefix = _generation_prefix(tmpl)
    if tmpl == "qwen" and reasoning_effort in ("off", "none"):
        gen_prefix += f"{OPEN_THINK_TAG}\n\n{CLOSE_THINK_TAG}\n"
    base_tokens = _estimate_tokens(bos_prefix + gen_prefix)

    tools_inst = _format_tools_instruction(tools or [], tool_choice, tmpl)
    effective_messages = list(messages)
    if tools_inst:
        if effective_messages and effective_messages[0].get("role") == "system":
            first = dict(effective_messages[0])
            first_content = _normalize_message_content(first.get("content", ""))
            first["content"] = (first_content + "\n\n" + tools_inst) if first_content else tools_inst
            effective_messages[0] = first
        else:
            effective_messages.insert(0, {"role": "system", "content": tools_inst})

    for m in effective_messages:
        role = m.get("role", "user")
        norm_content = _normalize_message_content(m.get("content", ""))
        history_pairs.append((role, norm_content))

        tcs = m.get("tool_calls")
        if role in ("assistant", "model") and isinstance(tcs, list) and tcs:
            tc_text = _format_assistant_tool_calls(tcs, tmpl)
            if tc_text:
                if tmpl == "muse":
                    if norm_content:
                        norm_content = f" to=user<|message|>{norm_content}{MUSE_EOM_TAG}{tc_text}"
                    else:
                        norm_content = tc_text
                else:
                    norm_content = (norm_content + "\n" + tc_text) if norm_content else tc_text

        restored: str | None = None
        can_restore = (
            role in ("assistant", "model")
            and not raw_think
            and not (isinstance(tcs, list) and tcs)
            and OPEN_THINK_TAG not in norm_content
            and (tmpl != "muse" or "<|message|>" not in norm_content)
        )
        if can_restore:
            if chat_cache is not None:
                key = _compute_history_key(history_pairs)
                cached_raw = chat_cache.get(key)
                if cached_raw is None and role == "model":
                    alt_key = _compute_history_key(history_pairs[:-1] + [("assistant", norm_content)])
                    cached_raw = chat_cache.get(alt_key)
                if cached_raw is not None:
                    restored = cached_raw
            if restored is None:
                rc = m.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    if tmpl == "muse":
                        restored = f" to=self<|message|>{rc}{MUSE_EOM_TAG}<|start|>assistant to=user<|message|>{norm_content}"
                    else:
                        restored = f"{OPEN_THINK_TAG}\n{rc}\n{CLOSE_THINK_TAG}\n\n{norm_content}"

        if role == "tool":
            if tmpl == "muse":
                render_role = m.get("name") or "tool"
                turn_norm = norm_content
            else:
                render_role = "user"
                turn_norm = f"<tool_response>\n{norm_content}\n</tool_response>"
            turn_restored = None
        elif tmpl == "gemma":
            if role == "system":
                if norm_content:
                    pending_system.append(norm_content)
                continue
            render_role = "model" if role in ("assistant", "model") else role
            if role == "user" and pending_system:
                sys_prefix = "\n\n".join(pending_system) + "\n\n"
                pending_system.clear()
                turn_norm = sys_prefix + norm_content
                turn_restored = (sys_prefix + restored) if restored is not None else None
            else:
                turn_norm = norm_content
                turn_restored = restored
        else:
            render_role = role
            turn_norm = norm_content
            turn_restored = restored

        rendered_entries.append((render_role, turn_norm, turn_restored))
        base_tokens += _estimate_tokens(_render_turn(tmpl, render_role, turn_norm))

    if tmpl == "gemma" and pending_system:
        sys_only = "\n\n".join(pending_system)
        rendered_entries.append(("user", sys_only, None))
        base_tokens += _estimate_tokens(_render_turn(tmpl, "user", sys_only))

    # Decide which assistant turns keep restored <think> content without exceeding max_seq budget.
    # Walk newest-to-oldest so recent turns are preserved when context is tight.
    effective_max_seq = max_seq if (max_seq is not None and max_seq > 0) else DEFAULT_MAX_SEQ_ESTIMATE
    budget = max(1, effective_max_seq - 64)
    used_tokens = base_tokens
    chosen_contents = [norm for _, norm, _ in rendered_entries]
    for i in range(len(rendered_entries) - 1, -1, -1):
        _, norm_content, restored = rendered_entries[i]
        if restored is None:
            continue
        delta = _estimate_tokens(restored) - _estimate_tokens(norm_content)
        if delta <= 0 or used_tokens + delta <= budget:
            chosen_contents[i] = restored
            used_tokens += max(0, delta)

    parts = [bos_prefix] if bos_prefix else []
    parts.extend(
        _render_turn(tmpl, render_role, content)
        for (render_role, _, _), content in zip(rendered_entries, chosen_contents)
    )
    parts.append(gen_prefix)
    return "".join(parts)


def format_qwen4_chat(
    messages: list[dict],
    *,
    raw_think: bool = False,
    chat_cache: ChatHistoryCache | None = None,
    max_seq: int | None = None,
) -> str:
    return format_chat_prompt(
        messages,
        arch="qwen4exp",
        template="qwen",
        raw_think=raw_think,
        chat_cache=chat_cache,
        max_seq=max_seq,
    )


def _extract_normalized_history(messages: list[dict]) -> list[tuple[str, str]]:
    return [(m["role"], _normalize_message_content(m.get("content", ""))) for m in messages]


def _partial_tag_suffix_len(text: str, tag: str) -> int:
    max_len = min(len(text), len(tag) - 1)
    for k in range(max_len, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class ThinkStreamSplitter:
    """Incrementally separates `<think>...</think>` blocks into (channel, text) pairs.

    Channels are `"reasoning_content"` and `"content"`.
    Handles arbitrary chunk boundaries including tags split across multiple tokens.
    """

    def __init__(self):
        self._in_think = False
        self._buf = ""
        self._trim_leading_newlines = False

    def feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        self._buf += text
        out: list[tuple[str, str]] = []

        while self._buf:
            if not self._in_think:
                idx = self._buf.find(OPEN_THINK_TAG)
                if idx != -1:
                    if idx > 0:
                        self._emit(out, "content", self._buf[:idx])
                    self._buf = self._buf[idx + len(OPEN_THINK_TAG):]
                    self._in_think = True
                    self._trim_leading_newlines = False
                    continue
                keep = _partial_tag_suffix_len(self._buf, OPEN_THINK_TAG)
                if keep > 0:
                    emit = self._buf[:-keep]
                    if emit:
                        self._emit(out, "content", emit)
                    self._buf = self._buf[-keep:]
                    break
                self._emit(out, "content", self._buf)
                self._buf = ""
            else:
                idx = self._buf.find(CLOSE_THINK_TAG)
                if idx != -1:
                    if idx > 0:
                        self._emit(out, "reasoning_content", self._buf[:idx])
                    self._buf = self._buf[idx + len(CLOSE_THINK_TAG):]
                    self._in_think = False
                    self._trim_leading_newlines = True
                    continue
                keep = _partial_tag_suffix_len(self._buf, CLOSE_THINK_TAG)
                if keep > 0:
                    emit = self._buf[:-keep]
                    if emit:
                        self._emit(out, "reasoning_content", emit)
                    self._buf = self._buf[-keep:]
                    break
                self._emit(out, "reasoning_content", self._buf)
                self._buf = ""
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._buf:
            channel = "reasoning_content" if self._in_think else "content"
            self._emit(out, channel, self._buf)
            self._buf = ""
        return out

    def _emit(self, out: list[tuple[str, str]], channel: str, piece: str) -> None:
        if channel == "content" and self._trim_leading_newlines:
            piece = piece.lstrip("\r\n")
            if not piece:
                return
            self._trim_leading_newlines = False
        if not piece:
            return
        if out and out[-1][0] == channel:
            out[-1] = (channel, out[-1][1] + piece)
        else:
            out.append((channel, piece))


def _partial_any_tag_suffix_len(text: str, tags: tuple[str, ...]) -> int:
    best = 0
    for tag in tags:
        k = _partial_tag_suffix_len(text, tag)
        if k > best:
            best = k
    return best


class MuseStreamSplitter:
    """Incrementally separates Muse Glimmer channel outputs into (channel, text) pairs.

    Supports:
      - `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`
      - prompt-continued ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`
      - direct ` to=user<|message|>...<|eot|>`, `<|message|>...<|eot|>`, or plain text.
    Strips `<|eot|>` / `<|end_of_text|>` stop tokens cleanly.
    """

    def __init__(self):
        self._state = "header"
        self._buf = ""
        self._ws_buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        if not text or self._state == "done":
            return []
        self._buf += text
        out: list[tuple[str, str]] = []

        while self._buf and self._state != "done":
            if self._state == "header":
                stripped = self._buf.lstrip(" \t\r\n")
                ws_len = len(self._buf) - len(stripped)
                if ws_len > 0:
                    self._ws_buf += self._buf[:ws_len]
                    self._buf = stripped
                if not self._buf:
                    break

                matched = False
                is_prefix = False
                for tag, next_state in _MUSE_HEADERS:
                    if self._buf.startswith(tag):
                        self._buf = self._buf[len(tag):]
                        self._ws_buf = ""
                        self._state = next_state
                        matched = True
                        break
                    if tag.startswith(self._buf):
                        is_prefix = True
                if matched:
                    continue
                if is_prefix:
                    break
                # Not a Muse channel header: treat buffered leading whitespace + text as plain content.
                if self._ws_buf:
                    self._buf = self._ws_buf + self._buf
                    self._ws_buf = ""
                self._state = "content"
            elif self._state == "reasoning":
                stops = (MUSE_EOM_TAG, MUSE_EOT_TAG, MUSE_EOS_TAG)
                hit_idx = -1
                hit_tag = ""
                for tag in stops:
                    idx = self._buf.find(tag)
                    if idx != -1 and (hit_idx == -1 or idx < hit_idx):
                        hit_idx = idx
                        hit_tag = tag
                if hit_idx != -1:
                    if hit_idx > 0:
                        self._emit(out, "reasoning_content", self._buf[:hit_idx])
                    self._buf = self._buf[hit_idx + len(hit_tag):]
                    if hit_tag == MUSE_EOM_TAG:
                        self._state = "header"
                        self._ws_buf = ""
                    else:
                        self._buf = ""
                        self._state = "done"
                    continue
                keep = _partial_any_tag_suffix_len(self._buf, stops)
                if keep > 0:
                    emit = self._buf[:-keep]
                    if emit:
                        self._emit(out, "reasoning_content", emit)
                    self._buf = self._buf[-keep:]
                    break
                self._emit(out, "reasoning_content", self._buf)
                self._buf = ""
            else:  # content
                stops = (MUSE_EOT_TAG, MUSE_EOS_TAG, MUSE_EOM_TAG)
                hit_idx = -1
                hit_tag = ""
                for tag in stops:
                    idx = self._buf.find(tag)
                    if idx != -1 and (hit_idx == -1 or idx < hit_idx):
                        hit_idx = idx
                        hit_tag = tag
                if hit_idx != -1:
                    if hit_idx > 0:
                        self._emit(out, "content", self._buf[:hit_idx])
                    self._buf = self._buf[hit_idx + len(hit_tag):]
                    if hit_tag == MUSE_EOM_TAG:
                        self._state = "header"
                        self._ws_buf = ""
                    else:
                        self._buf = ""
                        self._state = "done"
                    continue
                keep = _partial_any_tag_suffix_len(self._buf, stops)
                if keep > 0:
                    emit = self._buf[:-keep]
                    if emit:
                        self._emit(out, "content", emit)
                    self._buf = self._buf[-keep:]
                    break
                self._emit(out, "content", self._buf)
                self._buf = ""
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._state == "done":
            self._buf = ""
            self._ws_buf = ""
            return out
        if self._state == "header":
            rem = self._ws_buf + self._buf
            self._ws_buf = ""
            self._buf = ""
            if rem:
                self._emit(out, "content", rem)
        elif self._buf:
            channel = "reasoning_content" if self._state == "reasoning" else "content"
            self._emit(out, channel, self._buf)
            self._buf = ""
        return out

    def _emit(self, out: list[tuple[str, str]], channel: str, piece: str) -> None:
        if not piece:
            return
        if out and out[-1][0] == channel:
            out[-1] = (channel, out[-1][1] + piece)
        else:
            out.append((channel, piece))


def make_stream_splitter(tmpl: str):
    if tmpl == "muse":
        return MuseStreamSplitter()
    return ThinkStreamSplitter()


def split_response_text(text: str, tmpl: str = "qwen") -> tuple[str, str]:
    """Return (reasoning_content, content) for a complete response string."""
    splitter = make_stream_splitter(tmpl)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    for channel, piece in splitter.feed(text) + splitter.flush():
        if channel == "reasoning_content":
            reasoning_parts.append(piece)
        else:
            content_parts.append(piece)
    return "".join(reasoning_parts), "".join(content_parts)


def split_think_text(text: str) -> tuple[str, str]:
    """Return (reasoning_content, content) for a complete Qwen `<think>` response string."""
    return split_response_text(text, "qwen")


def _parse_sampling_params(req: dict) -> dict:
    params: dict = {}
    float_fields = ("temperature", "top_p")
    int_fields = ("top_k", "seed")
    for key in float_fields:
        val = req.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise RequestValidationError(f"Invalid {key}: expected number")
            fval = float(val)
            if not math.isfinite(fval):
                raise RequestValidationError(f"Invalid {key}: must be finite")
            params[key] = fval
    for key in int_fields:
        val = req.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int):
                raise RequestValidationError(f"Invalid {key}: expected integer")
            params[key] = int(val)
    return params


def _parse_max_tokens(req: dict, default: int = 256) -> int:
    has_mt = "max_tokens" in req and req["max_tokens"] is not None
    has_mct = "max_completion_tokens" in req and req["max_completion_tokens"] is not None
    for key in ("max_tokens", "max_completion_tokens"):
        val = req.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise RequestValidationError(f"Invalid {key}: must be a positive integer")
    if has_mt:
        return int(req["max_tokens"])
    if has_mct:
        return int(req["max_completion_tokens"])
    return default


def _parse_stop(req: dict) -> list[str]:
    stop = req.get("stop")
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, list) and all(isinstance(s, str) for s in stop):
        return list(stop)
    raise RequestValidationError("Invalid stop: must be a string, list of strings, or null")


_RE_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>")
_RE_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>")
_RE_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>")
_RE_MUSE_TOOL = re.compile(
    r"(?:<\|start\|>assistant\s*)?to=([^\s<|]+)<\|message\|>([\s\S]*?)(?:<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|(?=<\|start\|>assistant)|$)"
)


def _coerce_param_value(raw: str):
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    stripped = raw.strip()
    if stripped:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return raw


def _make_tool_call_obj(name: str, args_val) -> dict:
    if isinstance(args_val, str):
        try:
            parsed = json.loads(args_val)
            args_str = json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            args_str = args_val if args_val else "{}"
    else:
        args_str = json.dumps(args_val if args_val is not None else {}, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_str,
        },
    }


def _parse_xml_function_calls(block: str) -> list[dict]:
    calls: list[dict] = []
    for fm in _RE_XML_FUNCTION.finditer(block):
        name = fm.group(1)
        body = fm.group(2)
        args: dict = {}
        for pm in _RE_XML_PARAM.finditer(body):
            args[pm.group(1)] = _coerce_param_value(pm.group(2))
        calls.append(_make_tool_call_obj(name, args))
    return calls


def extract_tool_calls(text: str, tmpl: str = "qwen") -> tuple[str, list[dict]]:
    """Extract OpenAI-compatible tool_calls from model output text.

    Supports:
      1. `<tool_call>{"name": ..., "arguments": ...}</tool_call>`
      2. `<function=name><parameter=k>v</parameter></function>` (optionally wrapped in `<tool_call>`)
      3. Muse Glimmer `to=<tool_name><|message|>{...}<|eom|>` (ignoring `self` / `user`)
    """
    if not text:
        return text, []
    tool_calls: list[dict] = []
    cleaned = text

    def _replace_tool_call(m: re.Match) -> str:
        inner = m.group(1).strip()
        xml_calls = _parse_xml_function_calls(inner)
        if xml_calls:
            tool_calls.extend(xml_calls)
            return ""
        try:
            obj = json.loads(inner)
        except json.JSONDecodeError:
            return m.group(0)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj.get("name"):
            tool_calls.append(_make_tool_call_obj(obj["name"], obj.get("arguments", {})))
            return ""
        return m.group(0)

    if "<tool_call>" in cleaned:
        cleaned = _RE_TOOL_CALL_TAG.sub(_replace_tool_call, cleaned)

    if "<function=" in cleaned:
        def _replace_xml_fn(m: re.Match) -> str:
            parsed = _parse_xml_function_calls(m.group(0))
            if parsed:
                tool_calls.extend(parsed)
                return ""
            return m.group(0)
        cleaned = _RE_XML_FUNCTION.sub(_replace_xml_fn, cleaned)

    if tmpl == "muse" and "<|message|>" in cleaned and "to=" in cleaned:
        def _replace_muse_tool(m: re.Match) -> str:
            target = m.group(1)
            if target in ("self", "user"):
                return m.group(0)
            body = m.group(2).strip()
            tool_calls.append(_make_tool_call_obj(target, body if body else "{}"))
            return ""
        cleaned = _RE_MUSE_TOOL.sub(_replace_muse_tool, cleaned)

    if tool_calls:
        return cleaned.strip(), tool_calls
    return text, []


def _validate_tools(tools) -> list[dict] | None:
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise RequestValidationError("Invalid tools: must be a list of objects or null")
    for idx, t in enumerate(tools):
        if not isinstance(t, dict):
            raise RequestValidationError(f"Invalid tools[{idx}]: must be an object")
    return tools


def _validate_tool_choice(tool_choice):
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice
        raise RequestValidationError(f"Invalid tool_choice: {tool_choice!r}")
    if isinstance(tool_choice, dict):
        return tool_choice
    raise RequestValidationError("Invalid tool_choice: must be a string, object, or null")


def _parse_reasoning_effort(req: dict) -> str | None:
    val = req.get("reasoning_effort")
    if val is None:
        return None
    if not isinstance(val, str):
        raise RequestValidationError("Invalid reasoning_effort: expected string")
    norm = val.strip().lower()
    if norm not in VALID_REASONING_EFFORTS:
        raise RequestValidationError(
            f"Invalid reasoning_effort={val!r}: must be one of {', '.join(VALID_REASONING_EFFORTS)}"
        )
    return norm


def _validate_messages(messages) -> list[dict]:
    if not isinstance(messages, list) or len(messages) == 0:
        raise RequestValidationError("Invalid messages: must be a non-empty list of objects")
    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            raise RequestValidationError(f"Invalid messages[{idx}]: must be an object")
        role = m.get("role")
        if not isinstance(role, str) or not role.strip():
            raise RequestValidationError(f"Invalid messages[{idx}].role: must be a non-empty string")
        content = m.get("content")
        if content is None or isinstance(content, str):
            pass
        elif isinstance(content, list):
            for j, item in enumerate(content):
                if not isinstance(item, dict):
                    raise RequestValidationError(f"Invalid messages[{idx}].content[{j}]: must be an object")
                if item.get("type") == "text" and not isinstance(item.get("text"), str):
                    raise RequestValidationError(f"Invalid messages[{idx}].content[{j}].text: must be a string")
        else:
            raise RequestValidationError(f"Invalid messages[{idx}].content: must be a string, array, or null")
        rc = m.get("reasoning_content")
        if rc is not None and not isinstance(rc, str):
            raise RequestValidationError(f"Invalid messages[{idx}].reasoning_content: must be a string or null")
        tcs = m.get("tool_calls")
        if tcs is not None:
            if not isinstance(tcs, list) or not all(isinstance(tc, dict) for tc in tcs):
                raise RequestValidationError(f"Invalid messages[{idx}].tool_calls: must be a list of objects or null")
    return messages


def _validate_prompt(req: dict) -> str:
    if "prompt" not in req:
        raise RequestValidationError("Invalid prompt: field is required")
    prompt = req.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and all(isinstance(x, str) for x in prompt):
        return "".join(prompt)
    raise RequestValidationError("Invalid prompt: must be a string or list of strings")


def _build_timings(ev: dict) -> dict:
    pt = ev.get("prompt_tokens", 0)
    gt = ev.get("generated_tokens", 0)
    ttft_ms = float(ev.get("ttft_ms", 0.0) or 0.0)
    decode_ms = float(ev.get("decode_ms", 0.0) or 0.0)
    tps = float(ev.get("tps", 0.0) or 0.0)
    prompt_ms = float(ev.get("prompt_ms", ttft_ms) or 0.0)
    prompt_tps = float(ev.get("prompt_tps", 0.0) or 0.0)
    if prompt_tps <= 0.0 and prompt_ms > 0.0 and pt > 0:
        prompt_tps = pt * 1000.0 / prompt_ms
    if tps <= 0.0 and decode_ms > 0.0 and gt > 0:
        tps = gt * 1000.0 / decode_ms
    timings = {
        "prompt_tokens": pt,
        "generated_tokens": gt,
        "prefix_cached": ev.get("prefix_cached", 0),
        "ttft_ms": ttft_ms,
        "prompt_ms": round(prompt_ms, 3),
        "prompt_per_second": round(prompt_tps, 3),
        "decode_ms": decode_ms,
        "predicted_ms": round(decode_ms, 3),
        "predicted_per_second": round(tps, 3),
        "accept_rate": ev.get("accept_rate", 0.0),
    }
    for key in (
        "dflash_rounds",
        "dflash_mean_accept",
        "dflash_accept_rate",
        "dflash_draft_ms",
        "dflash_verify_ms",
        "dflash_inject_ms",
        "mean_accept",
        "suffix_hits",
        "prefix_slot",
        "prefix_disk_hit",
    ):
        if key in ev and ev[key] is not None:
            timings[key] = ev[key]
    if isinstance(ev.get("dflash"), dict):
        timings["dflash"] = dict(ev["dflash"])
    return timings


def _validate_worker_paths(exe: str, model: str, ngram: str, dflash: str = "") -> None:
    if not exe or not os.path.isfile(exe):
        raise FileNotFoundError(
            f"Engine executable not found: {exe!r}. "
            "Build strata_hrx_mtp or specify --exe / STRATA_HRX_EXE."
        )
    if not model:
        raise FileNotFoundError(
            "Model path is required. Specify --model or set STRATA_HRX_MODEL."
        )
    if not os.path.isfile(model):
        raise FileNotFoundError(
            f"Model file not found: {model!r}. "
            "Specify a valid GGUF path via --model / STRATA_HRX_MODEL."
        )
    if not _is_ngram_auto(ngram) and not os.path.isfile(ngram):
        raise FileNotFoundError(
            f"N-gram file not found: {ngram!r}. "
            "Specify a valid path via --ngram / STRATA_HRX_NGRAM, use 'auto', or omit it."
        )
    if dflash and not os.path.isfile(dflash):
        raise FileNotFoundError(
            f"DFlash drafter file not found: {dflash!r}. "
            "Specify a valid GGUF path via --dflash / STRATA_HRX_DFLASH or omit it."
        )


class EngineWorker:
    def __init__(
        self,
        exe: str,
        model: str,
        ngram: str,
        mtp: int,
        draft_vocab: int,
        device: str,
        max_seq: int | None = None,
        prefill_chunk: int | None = None,
        vram_budget_mb: int | None = None,
        offload: str = "",
        dflash: str = "",
        dflash_block: int | None = None,
        kv_type: str = "",
        kv_offload: str = "",
        suffix: str = "",
        iq_repack: str = "",
        prefix_slots: int | None = None,
        prefix_cache_dir: str = "",
        alias: str = "",
        loom_bin_dir: str = "",
        _popen_factory=None,
        _skip_path_check: bool = False,
    ):
        if prefill_chunk is not None and (isinstance(prefill_chunk, bool) or prefill_chunk < 1):
            raise ValueError(f"Invalid prefill_chunk={prefill_chunk!r}: must be an integer >= 1")
        if dflash_block is not None and (isinstance(dflash_block, bool) or dflash_block < 1):
            raise ValueError(f"Invalid dflash_block={dflash_block!r}: must be an integer >= 1")
        kv_type_norm = kv_type.strip().lower() if isinstance(kv_type, str) else ""
        if kv_type_norm and kv_type_norm not in VALID_KV_TYPES:
            raise ValueError(f"Invalid kv_type={kv_type!r}: must be one of {', '.join(VALID_KV_TYPES)}")
        kv_offload_norm = kv_offload.strip().lower() if isinstance(kv_offload, str) else ""
        if kv_offload_norm and kv_offload_norm not in VALID_KV_OFFLOAD_MODES:
            raise ValueError(f"Invalid kv_offload={kv_offload!r}: must be one of {', '.join(VALID_KV_OFFLOAD_MODES)}")
        suffix_norm = suffix.strip().lower() if isinstance(suffix, str) else ""
        if suffix_norm and suffix_norm not in VALID_AUTO_TOGGLE_MODES:
            raise ValueError(f"Invalid suffix={suffix!r}: must be one of {', '.join(VALID_AUTO_TOGGLE_MODES)}")
        iq_repack_norm = iq_repack.strip().lower() if isinstance(iq_repack, str) else ""
        if iq_repack_norm and iq_repack_norm not in VALID_AUTO_TOGGLE_MODES:
            raise ValueError(f"Invalid iq_repack={iq_repack!r}: must be one of {', '.join(VALID_AUTO_TOGGLE_MODES)}")
        if prefix_slots is not None and (isinstance(prefix_slots, bool) or prefix_slots < 1):
            raise ValueError(f"Invalid prefix_slots={prefix_slots!r}: must be an integer >= 1")
        prefix_cache_dir_clean = prefix_cache_dir.strip() if isinstance(prefix_cache_dir, str) else ""
        dflash_clean = dflash.strip() if isinstance(dflash, str) else ""
        if not _skip_path_check:
            _validate_worker_paths(exe, model, ngram, dflash=dflash_clean)

        self.exe = exe
        self.model = model
        self.ngram = ngram
        self.mtp = mtp
        self.draft_vocab = draft_vocab
        self.device = device
        self.max_seq = max_seq
        self.prefill_chunk = prefill_chunk
        self.vram_budget_mb = vram_budget_mb
        self.offload = offload
        self.dflash = dflash_clean
        self.dflash_block = dflash_block
        self.kv_type = kv_type_norm
        self.kv_offload = kv_offload_norm
        self.suffix = suffix_norm
        self.iq_repack = iq_repack_norm
        self.prefix_slots = prefix_slots
        self.prefix_cache_dir = prefix_cache_dir_clean
        self.alias = alias.strip() if isinstance(alias, str) else ""
        self.loom_bin_dir = loom_bin_dir
        self._popen_factory = _popen_factory or subprocess.Popen
        self.model_id = self.alias or (
            os.path.basename(model)
            .replace("-00001-of-00002.gguf", "")
            .replace(".gguf", "")
        )
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.ready_info: dict = {}
        self.proc = None
        self.unloaded: bool = False
        self.crashed: bool = False
        self.generation: int = 0
        self.last_activity: float = time.monotonic()
        self.waiting: int = 0
        self.in_flight: int = 0

        env = os.environ.copy()
        if loom_bin_dir:
            if not os.path.isdir(loom_bin_dir):
                print(
                    f"[SERVER] Warning: STRATA_HRX_LOOM_BIN_DIR does not exist: {loom_bin_dir}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                env["PATH"] = loom_bin_dir + os.pathsep + env.get("PATH", "")
        env.setdefault("STRATA_HRX_BARRIER_SCOPE", "1")
        self._env = env

        cmd = [exe, "--model", model, "--dp4a-ultra", "--serve-stdio"]
        if ngram:
            cmd += ["--ngram", "auto" if _is_ngram_auto(ngram) else ngram]
        if device:
            cmd += ["--device", device]
        if mtp > 0:
            cmd += ["--mtp", str(mtp)]
        if draft_vocab > 0:
            cmd += ["--draft-vocab", str(draft_vocab)]
        if max_seq is not None and max_seq > 0:
            cmd += ["--max-seq", str(max_seq)]
        if prefill_chunk is not None:
            cmd += ["--prefill-chunk", str(prefill_chunk)]
        if vram_budget_mb is not None:
            cmd += ["--vram-budget-mb", str(vram_budget_mb)]
        if offload:
            cmd += ["--offload", offload]
        if dflash_clean:
            cmd += ["--dflash", dflash_clean]
        if dflash_block is not None:
            cmd += ["--dflash-block", str(dflash_block)]
        if kv_type_norm:
            cmd += ["--kv-type", kv_type_norm]
        if kv_offload_norm:
            cmd += ["--kv-offload", kv_offload_norm]
        if suffix_norm:
            cmd += ["--suffix", suffix_norm]
        if iq_repack_norm:
            cmd += ["--iq-repack", iq_repack_norm]
        if prefix_slots is not None:
            cmd += ["--prefix-slots", str(prefix_slots)]
        if prefix_cache_dir_clean:
            cmd += ["--prefix-cache-dir", prefix_cache_dir_clean]
        self._cmd = cmd
        self._stdout_q: queue.Queue = queue.Queue()
        self._stdout_thread: threading.Thread | None = None
        self.read_timeout: float = DEFAULT_ENGINE_READ_TIMEOUT
        self.first_token_timeout: float = max(DEFAULT_ENGINE_FIRST_TOKEN_TIMEOUT, DEFAULT_ENGINE_READ_TIMEOUT)
        self.startup_timeout: float = DEFAULT_ENGINE_STARTUP_TIMEOUT
        self._closing: bool = False

        with self.lock:
            self._spawn_locked()

    def _start_stdout_reader_locked(self, proc) -> None:
        if not isinstance(proc, subprocess.Popen):
            self._stdout_thread = None
            return
        q: queue.Queue = queue.Queue()
        self._stdout_q = q
        def _reader():
            try:
                while True:
                    ln = proc.stdout.readline()
                    q.put(ln)
                    if not ln:
                        break
            except Exception as exc:
                q.put(exc)
        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        self._stdout_thread = t

    def _read_stdout_line_locked(self, timeout: float) -> str:
        if self._stdout_thread is None:
            return self.proc.stdout.readline()
        try:
            item = self._stdout_q.get(timeout=timeout)
        except queue.Empty as e:
            raise TimeoutError(f"Engine stdout read timed out after {timeout:.1f}s") from e
        if isinstance(item, Exception):
            raise item
        return item

    def _cleanup_proc_locked(self) -> None:
        proc = self.proc
        self.proc = None
        self._stdout_q = queue.Queue()
        self._stdout_thread = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass

    def _spawn_locked(self) -> None:
        print(f"[SERVER] Starting resident engine: {' '.join(self._cmd)}", flush=True)
        try:
            self.proc = self._popen_factory(
                self._cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                env=self._env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as e:
            self.proc = None
            raise EngineCrashedError(f"Failed to start engine executable: {e}") from e
        self._start_stdout_reader_locked(self.proc)

        # Wait for JSON-lines ready event (all C++ startup logs go to stderr)
        while True:
            try:
                line = self._read_stdout_line_locked(self.startup_timeout)
            except (OSError, ValueError, TimeoutError) as e:
                self._cleanup_proc_locked()
                raise EngineCrashedError(f"Engine stdout read failed during startup: {e}") from e
            if not line:
                code = self.proc.poll()
                self._cleanup_proc_locked()
                raise EngineCrashedError(f"Engine exited prematurely with code {code}")
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "ready":
                self.ready_info = msg
                with self._state_lock:
                    self.unloaded = False
                    self.crashed = False
                    self.generation += 1
                    self.last_activity = time.monotonic()
                print(f"[SERVER] Engine ready: {msg}", flush=True)
                break

    def _respawn_locked(self) -> None:
        if self._closing:
            raise EngineCrashedError("Engine worker is shutting down")
        self._cleanup_proc_locked()
        print("[SERVER] Engine is not running; loading/respawning...", file=sys.stderr, flush=True)
        self._spawn_locked()

    def ensure_loaded(self) -> None:
        with self.lock:
            if not self.is_alive():
                self._respawn_locked()

    def is_alive(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None

    def is_unloaded(self) -> bool:
        with self._state_lock:
            return self.unloaded

    def pending_count(self) -> int:
        with self._state_lock:
            return self.waiting

    def unload(self) -> bool:
        with self.lock:
            self._quit_proc_locked()
            with self._state_lock:
                self.unloaded = True
                self.crashed = False
                self.last_activity = time.monotonic()
            print("[SERVER] Engine unloaded cleanly.", flush=True)
            return True

    def try_unload_if_idle(self, idle_seconds: float) -> bool:
        if idle_seconds <= 0.0:
            return False
        if not self.lock.acquire(blocking=False):
            return False
        try:
            with self._state_lock:
                if self.unloaded or self.waiting > 0 or self.in_flight > 0:
                    return False
                idle = time.monotonic() - self.last_activity
                if idle < idle_seconds:
                    return False
            if self.is_alive():
                self._quit_proc_locked()
            with self._state_lock:
                self.unloaded = True
                self.crashed = False
                self.last_activity = time.monotonic()
            print(f"[SERVER] Engine auto-unloaded after {idle:.1f}s idle.", flush=True)
            return True
        finally:
            self.lock.release()

    def _quit_proc_locked(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        self.proc = None
        self._stdout_q = queue.Queue()
        self._stdout_thread = None

    @property
    def arch(self) -> str:
        raw_arch = self.ready_info.get("arch") if isinstance(self.ready_info, dict) else None
        if isinstance(raw_arch, str) and raw_arch.strip():
            return raw_arch.strip()
        return "qwen4exp"

    def effective_max_seq(self) -> int:
        ready_max = self.ready_info.get("max_seq")
        if isinstance(ready_max, int) and ready_max > 0:
            return ready_max
        if self.max_seq is not None and self.max_seq > 0:
            return self.max_seq
        return DEFAULT_MAX_SEQ_ESTIMATE

    def generate_stream(
        self,
        prompt: str,
        max_tokens: int,
        stop: list[str] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
    ):
        with self._state_lock:
            self.waiting += 1
        entered_lock = False
        try:
            with self.lock:
                entered_lock = True
                with self._state_lock:
                    self.in_flight += 1
                    self.last_activity = time.monotonic()
                try:
                    if not self.is_alive():
                        self._respawn_locked()

                    req = {
                        "cmd": "generate",
                        "prompt": prompt,
                        "max_tokens": int(max_tokens),
                        "stop": stop or [],
                    }
                    if temperature is not None:
                        req["temperature"] = float(temperature)
                    if top_p is not None:
                        req["top_p"] = float(top_p)
                    if top_k is not None:
                        req["top_k"] = int(top_k)
                    if seed is not None:
                        req["seed"] = int(seed)

                    try:
                        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                        self.proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError) as e:
                        self._cleanup_proc_locked()
                        with self._state_lock:
                            self.crashed = True
                            self.unloaded = False
                        raise EngineCrashedError(f"Engine stdin write failed: {e}") from e

                    finished = False
                    crashed = False
                    got_first_event = False
                    try:
                        while True:
                            cur_timeout = self.read_timeout if got_first_event else max(self.first_token_timeout, self.read_timeout)
                            try:
                                line = self._read_stdout_line_locked(cur_timeout)
                            except (OSError, ValueError, TimeoutError) as e:
                                crashed = True
                                finished = True
                                self._cleanup_proc_locked()
                                with self._state_lock:
                                    self.crashed = True
                                    self.unloaded = False
                                raise EngineCrashedError(f"Engine stdout read failed during generation: {e}") from e
                            if not line:
                                crashed = True
                                finished = True
                                code = self.proc.poll() if self.proc is not None else None
                                self._cleanup_proc_locked()
                                with self._state_lock:
                                    self.crashed = True
                                    self.unloaded = False
                                raise EngineCrashedError(f"Engine worker terminated during generation (code={code})")
                            line = line.strip()
                            if not line.startswith("{"):
                                continue
                            try:
                                ev = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            got_first_event = True
                            if ev.get("event") in ("done", "error"):
                                finished = True
                            yield ev
                            if finished:
                                break
                    finally:
                        # Keep stdio framing synchronized if consumer disconnected mid-stream.
                        while not finished and not crashed and self.is_alive():
                            try:
                                line = self._read_stdout_line_locked(min(self.read_timeout, 15.0))
                            except (OSError, ValueError, TimeoutError):
                                self._cleanup_proc_locked()
                                with self._state_lock:
                                    self.crashed = True
                                break
                            if not line:
                                self._cleanup_proc_locked()
                                break
                            line = line.strip()
                            if not line.startswith("{"):
                                continue
                            try:
                                ev = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if ev.get("event") in ("done", "error"):
                                finished = True
                finally:
                    with self._state_lock:
                        self.in_flight -= 1
                        self.last_activity = time.monotonic()
        finally:
            with self._state_lock:
                self.waiting -= 1
                self.last_activity = time.monotonic()

    def close(self):
        with self._state_lock:
            self._closing = True
        with self.lock:
            self._quit_proc_locked()


def _convert_anthropic_to_openai(req: dict) -> tuple[list[dict], list[dict] | None, object, list[str], int, dict, bool, str | None]:
    oai_msgs: list[dict] = []
    sys_val = req.get("system")
    if isinstance(sys_val, str) and sys_val:
        oai_msgs.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
        if sys_txt:
            oai_msgs.append({"role": "system", "content": sys_txt})
    elif sys_val is not None:
        raise RequestValidationError("Invalid Anthropic system: must be string, list, or null")

    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise RequestValidationError("Invalid messages: must be a non-empty list")
    for idx, m in enumerate(raw_msgs):
        if not isinstance(m, dict):
            raise RequestValidationError(f"Invalid messages[{idx}]: must be an object")
        role = m.get("role")
        if role not in ("user", "assistant"):
            raise RequestValidationError(f"Invalid messages[{idx}].role: expected 'user' or 'assistant'")
        content = m.get("content")
        if isinstance(content, str):
            oai_msgs.append({"role": role, "content": content})
        elif isinstance(content, list):
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict] = []
            tool_results: list[dict] = []
            for blk in content:
                if not isinstance(blk, dict):
                    raise RequestValidationError(f"Invalid messages[{idx}].content block: must be object")
                btype = blk.get("type")
                if btype in ("image", "image_url"):
                    raise RequestValidationError("Image inputs are not supported by text-only server.py; use tools/strata_vlm_server.py")
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    thinking_parts.append(str(blk.get("thinking", "")))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name", "")),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
                    })
                elif btype == "tool_result":
                    tr_content = blk.get("content", "")
                    if isinstance(tr_content, list):
                        tr_content = "".join(
                            x.get("text", "") for x in tr_content if isinstance(x, dict) and x.get("type") == "text"
                        )
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id", "")),
                        "content": str(tr_content),
                    })
            if tool_results:
                oai_msgs.extend(tool_results)
            if role == "assistant":
                msg_obj: dict = {"role": "assistant", "content": "".join(text_parts) if text_parts else None}
                if thinking_parts:
                    msg_obj["reasoning_content"] = "".join(thinking_parts)
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls
                oai_msgs.append(msg_obj)
            elif text_parts or not tool_results:
                oai_msgs.append({"role": "user", "content": "".join(text_parts)})
        else:
            raise RequestValidationError(f"Invalid messages[{idx}].content: must be string or list")

    oai_tools: list[dict] | None = None
    raw_tools = req.get("tools")
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise RequestValidationError("Invalid tools: must be a list")
        oai_tools = []
        for t in raw_tools:
            if not isinstance(t, dict):
                raise RequestValidationError("Invalid tool item: must be object")
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                oai_tools.append(t)
            else:
                oai_tools.append({
                    "type": "function",
                    "function": {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", "")),
                        "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                    },
                })

    oai_tc = None
    raw_tc = req.get("tool_choice")
    if isinstance(raw_tc, dict):
        tct = raw_tc.get("type")
        if tct == "auto":
            oai_tc = "auto"
        elif tct == "any":
            oai_tc = "required"
        elif tct == "none":
            oai_tc = "none"
        elif tct == "tool" and isinstance(raw_tc.get("name"), str):
            oai_tc = {"type": "function", "function": {"name": raw_tc["name"]}}

    raw_stops = req.get("stop_sequences")
    if raw_stops is None:
        user_stop: list[str] = []
    elif isinstance(raw_stops, list) and all(isinstance(s, str) for s in raw_stops):
        user_stop = list(raw_stops)
    else:
        raise RequestValidationError("Invalid stop_sequences: must be a list of strings")

    max_tokens = _parse_max_tokens(req, default=1024)
    sampling = _parse_sampling_params(req)
    stream_raw = req.get("stream", False)
    if not isinstance(stream_raw, bool):
        raise RequestValidationError("Invalid stream: expected boolean")
    reasoning_effort = None
    thinking_cfg = req.get("thinking")
    if isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled":
        reasoning_effort = "off"
    return oai_msgs, oai_tools, oai_tc, user_stop, max_tokens, sampling, stream_raw, reasoning_effort


def _anthropic_stop_reason(done_ev: dict, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_use"
    if done_ev.get("finish_reason") == "length":
        return "max_tokens"
    if done_ev.get("stop_reason") == "stop":
        return "stop_sequence"
    return "end_turn"


def _tool_calls_to_anthropic_blocks(tool_calls: list[dict]) -> list[dict]:
    blocks: list[dict] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            inp = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            inp = {}
        blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
            "name": fn.get("name", ""),
            "input": inp if isinstance(inp, dict) else {},
        })
    return blocks


def make_handler(
    worker: EngineWorker,
    raw_think: bool = False,
    *,
    api_key: str = "",
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    chat_prefix_cache: bool = True,
    chat_cache: ChatHistoryCache | None = None,
    chat_template: str = "auto",
    cors_origin: str = "",
):
    active_cache = chat_cache if chat_cache is not None else (
        ChatHistoryCache(DEFAULT_CHAT_CACHE_SIZE) if (chat_prefix_cache and not raw_think) else None
    )
    last_gen_state = {"gen": getattr(worker, "generation", 0)}
    gen_lock = threading.Lock()

    def _sync_cache_generation() -> None:
        if active_cache is None:
            return
        cur_gen = getattr(worker, "generation", 0)
        with gen_lock:
            if cur_gen != last_gen_state["gen"]:
                active_cache.clear()
                last_gen_state["gen"] = cur_gen

    def _worker_arch() -> str:
        info = getattr(worker, "ready_info", None)
        if isinstance(info, dict):
            raw_arch = info.get("arch")
            if isinstance(raw_arch, str) and raw_arch.strip():
                return raw_arch.strip()
        attr = getattr(worker, "arch", None)
        if isinstance(attr, str) and attr.strip():
            return attr.strip()
        return "qwen4exp"

    def _worker_unloaded() -> bool:
        fn = getattr(worker, "is_unloaded", None)
        return bool(fn()) if callable(fn) else bool(getattr(worker, "unloaded", False))

    def _worker_pending() -> int:
        fn = getattr(worker, "pending_count", None)
        return int(fn()) if callable(fn) else int(getattr(worker, "waiting", 0))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = request_timeout

        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_cors(self):
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version")

        def _is_cross_origin_request(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return False
            if cors_origin and (cors_origin == "*" or origin == cors_origin):
                return False
            host = (self.headers.get("Host") or "").strip()
            if host and origin in (f"http://{host}", f"https://{host}"):
                return False
            return True

        def _check_json_content_type(self) -> bool:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    415,
                    {"error": {"message": f"Unsupported or missing Content-Type: {ctype or '(none)'} (expected application/json)", "type": "invalid_request_error"}},
                    close=True,
                )
                return False
            return True

        def _send_json(self, code: int, obj: dict, close: bool = False):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors()
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, obj: dict):
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def _send_anthropic_sse(self, event_name: str, obj: dict):
            self.wfile.write(
                (f"event: {event_name}\ndata: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
            )
            self.wfile.flush()

        def _check_auth(self, path: str) -> bool:
            if not api_key or (not path.startswith("/v1/") and path != "/api/unload"):
                return True
            x_key = self.headers.get("x-api-key", "")
            if x_key and hmac.compare_digest(x_key.encode("utf-8"), api_key.encode("utf-8")):
                return True
            auth = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not auth.startswith(prefix):
                self._send_json(401, {"error": {"message": "Missing or invalid Authorization header", "type": "authentication_error"}}, close=True)
                return False
            token = auth[len(prefix):]
            if not hmac.compare_digest(token.encode("utf-8"), api_key.encode("utf-8")):
                self._send_json(401, {"error": {"message": "Invalid API key", "type": "authentication_error"}}, close=True)
                return False
            return True

        def _read_json(self) -> dict:
            raw_cl = self.headers.get("Content-Length")
            if raw_cl is None:
                n = 0
            else:
                try:
                    n = int(raw_cl.strip())
                except ValueError as e:
                    raise RequestValidationError(f"Invalid Content-Length header: {raw_cl!r}") from e
                if n < 0:
                    raise RequestValidationError(f"Invalid Content-Length header: {n}")
                if n > max_body_bytes:
                    raise PayloadTooLargeError(
                        f"Request body too large: {n} bytes exceeds limit {max_body_bytes}"
                    )
            if n == 0:
                return {}
            raw = self.rfile.read(n)
            if len(raw) < n:
                raise RequestValidationError("Incomplete request body")
            try:
                body = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise RequestValidationError(f"Invalid UTF-8 body: {e}") from e
            try:
                data = json.loads(body)
            except (json.JSONDecodeError, RecursionError, ValueError) as e:
                raise RequestValidationError(f"Invalid JSON: {e}") from e
            if not isinstance(data, dict):
                raise RequestValidationError("JSON body must be an object")
            return data

        def _model_entry(self) -> dict:
            return {
                "id": worker.model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "hrx-loom",
                "arch": _worker_arch(),
            }

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if not self._check_auth(path):
                return
            if path == "/health":
                is_unloaded = _worker_unloaded()
                is_alive = worker.is_alive()
                w_arch = _worker_arch()
                max_ctx = worker.effective_max_seq() if hasattr(worker, "effective_max_seq") else DEFAULT_MAX_SEQ_ESTIMATE
                waiting = _worker_pending()
                if is_alive or is_unloaded:
                    has_valid_auth = (not api_key)
                    if api_key:
                        xk = self.headers.get("x-api-key", "")
                        ah = self.headers.get("Authorization", "")
                        if (xk and hmac.compare_digest(xk.encode("utf-8"), api_key.encode("utf-8"))) or (
                            ah.startswith("Bearer ") and hmac.compare_digest(ah[7:].encode("utf-8"), api_key.encode("utf-8"))
                        ):
                            has_valid_auth = True
                    engine_info = dict(worker.ready_info) if isinstance(worker.ready_info, dict) else {}
                    engine_info.setdefault("arch", w_arch)
                    if not has_valid_auth:
                        engine_info.pop("model", None)
                    self._send_json(200, {
                        "status": "ok",
                        "service": "strata-hrx-loom",
                        "version": SERVER_VERSION,
                        "model": worker.model_id,
                        "unloaded": is_unloaded,
                        "max_context": max_ctx,
                        "waiting": waiting,
                        "arch": w_arch,
                        "chat_template": resolve_chat_template(w_arch, chat_template),
                        "dflash_enabled": bool(getattr(worker, "dflash", "")),
                        "dflash_block": getattr(worker, "dflash_block", None),
                        "kv_type": getattr(worker, "kv_type", "") or None,
                        "kv_offload": getattr(worker, "kv_offload", "") or None,
                        "suffix": getattr(worker, "suffix", "") or None,
                        "iq_repack": getattr(worker, "iq_repack", "") or None,
                        "prefix_slots": getattr(worker, "prefix_slots", None),
                        "prefix_cache_dir": (getattr(worker, "prefix_cache_dir", "") or None) if has_valid_auth else None,
                        "engine": engine_info,
                    })
                else:
                    self._send_json(503, {
                        "status": "error",
                        "service": "strata-hrx-loom",
                        "version": SERVER_VERSION,
                        "model": worker.model_id,
                        "unloaded": False,
                        "max_context": max_ctx,
                        "waiting": waiting,
                        "error": "engine process is not running",
                    })
            elif path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [self._model_entry()]})
            elif path.startswith("/v1/models/"):
                requested_id = urllib.parse.unquote(path[len("/v1/models/"):])
                if requested_id == worker.model_id:
                    self._send_json(200, self._model_entry())
                else:
                    self._send_json(404, {"error": {"message": f"Model not found: {requested_id}", "type": "invalid_request_error"}})
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}"}})

        def _handle_anthropic_messages(self):
            try:
                req = self._read_json()
                oai_msgs, tools, tool_choice, user_stop, max_tokens, sampling, stream, reasoning_effort = (
                    _convert_anthropic_to_openai(req)
                )
                resolved_tmpl = resolve_chat_template(_worker_arch(), chat_template)
                effective_stop = _effective_stop_tokens(user_stop, resolved_tmpl)
                max_seq = worker.effective_max_seq() if hasattr(worker, "effective_max_seq") else DEFAULT_MAX_SEQ_ESTIMATE
                prompt = format_chat_prompt(
                    oai_msgs,
                    arch=_worker_arch(),
                    template=chat_template,
                    raw_think=raw_think,
                    chat_cache=active_cache,
                    max_seq=max_seq,
                    tools=tools,
                    tool_choice=tool_choice,
                    reasoning_effort=reasoning_effort,
                )
            except PayloadTooLargeError as e:
                self._send_json(413, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}}, close=True)
                return
            except RequestValidationError as e:
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}}, close=True)
                return

            try:
                self.connection.settimeout(max(request_timeout, 300.0))
            except OSError:
                pass

            mid = "msg_" + uuid.uuid4().hex[:16]
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._send_cors()
                self.end_headers()
                try:
                    self._send_anthropic_sse("message_start", {
                        "type": "message_start",
                        "message": {
                            "id": mid, "type": "message", "role": "assistant", "model": worker.model_id,
                            "content": [], "stop_reason": None, "stop_sequence": None,
                            "usage": {"input_tokens": 0, "output_tokens": 0},
                        },
                    })
                    splitter = make_stream_splitter(resolved_tmpl) if not raw_think else None
                    block_idx = 0
                    cur_block_type: str | None = None
                    content_parts: list[str] = []
                    buffer_content = bool(tools)

                    def _ensure_block(btype: str):
                        nonlocal block_idx, cur_block_type
                        if cur_block_type == btype:
                            return
                        if cur_block_type is not None:
                            self._send_anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                            block_idx += 1
                        cur_block_type = btype
                        blk = {"type": "thinking", "thinking": ""} if btype == "thinking" else {"type": "text", "text": ""}
                        self._send_anthropic_sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": blk})

                    for ev in worker.generate_stream(prompt, max_tokens, effective_stop, **sampling):
                        _sync_cache_generation()
                        ev_type = ev.get("event")
                        if ev_type == "token":
                            piece = ev.get("text", "")
                            if splitter is not None:
                                for channel, out_text in splitter.feed(piece):
                                    if channel == "reasoning_content":
                                        _ensure_block("thinking")
                                        self._send_anthropic_sse("content_block_delta", {
                                            "type": "content_block_delta", "index": block_idx,
                                            "delta": {"type": "thinking_delta", "thinking": out_text},
                                        })
                                    elif buffer_content:
                                        content_parts.append(out_text)
                                    else:
                                        _ensure_block("text")
                                        self._send_anthropic_sse("content_block_delta", {
                                            "type": "content_block_delta", "index": block_idx,
                                            "delta": {"type": "text_delta", "text": out_text},
                                        })
                            elif buffer_content:
                                content_parts.append(piece)
                            else:
                                _ensure_block("text")
                                self._send_anthropic_sse("content_block_delta", {
                                    "type": "content_block_delta", "index": block_idx,
                                    "delta": {"type": "text_delta", "text": piece},
                                })
                        elif ev_type == "done":
                            if splitter is not None:
                                for channel, out_text in splitter.flush():
                                    if channel == "reasoning_content":
                                        _ensure_block("thinking")
                                        self._send_anthropic_sse("content_block_delta", {
                                            "type": "content_block_delta", "index": block_idx,
                                            "delta": {"type": "thinking_delta", "thinking": out_text},
                                        })
                                    elif buffer_content:
                                        content_parts.append(out_text)
                                    else:
                                        _ensure_block("text")
                                        self._send_anthropic_sse("content_block_delta", {
                                            "type": "content_block_delta", "index": block_idx,
                                            "delta": {"type": "text_delta", "text": out_text},
                                        })
                            tool_calls: list[dict] = []
                            if buffer_content:
                                clean_txt, tool_calls = extract_tool_calls("".join(content_parts), resolved_tmpl)
                                if clean_txt:
                                    _ensure_block("text")
                                    self._send_anthropic_sse("content_block_delta", {
                                        "type": "content_block_delta", "index": block_idx,
                                        "delta": {"type": "text_delta", "text": clean_txt},
                                    })
                            if cur_block_type is not None:
                                self._send_anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                block_idx += 1
                                cur_block_type = None
                            for tb in _tool_calls_to_anthropic_blocks(tool_calls):
                                self._send_anthropic_sse("content_block_start", {
                                    "type": "content_block_start", "index": block_idx,
                                    "content_block": {"type": "tool_use", "id": tb["id"], "name": tb["name"], "input": {}},
                                })
                                self._send_anthropic_sse("content_block_delta", {
                                    "type": "content_block_delta", "index": block_idx,
                                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(tb["input"], ensure_ascii=False)},
                                })
                                self._send_anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                block_idx += 1
                            self._send_anthropic_sse("message_delta", {
                                "type": "message_delta",
                                "delta": {"stop_reason": _anthropic_stop_reason(ev, bool(tool_calls)), "stop_sequence": None},
                                "usage": {"output_tokens": ev.get("generated_tokens", 0)},
                                "timings": _build_timings(ev),
                            })
                            self._send_anthropic_sse("message_stop", {"type": "message_stop"})
                        elif ev_type == "error":
                            self._send_anthropic_sse("error", {"type": "error", "error": {"type": "api_error", "message": ev.get("message", "engine error")}})
                except EngineCrashedError as e:
                    try:
                        self._send_anthropic_sse("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}})
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return

            text_parts: list[str] = []
            done_ev: dict = {}
            try:
                for ev in worker.generate_stream(prompt, max_tokens, effective_stop, **sampling):
                    _sync_cache_generation()
                    ev_type = ev.get("event")
                    if ev_type == "token":
                        text_parts.append(ev.get("text", ""))
                    elif ev_type == "done":
                        done_ev = ev
                    elif ev_type == "error":
                        self._send_json(500, {"type": "error", "error": {"type": "api_error", "message": ev.get("message", "engine error")}})
                        return
            except EngineCrashedError as e:
                self._send_json(503, {"type": "error", "error": {"type": "overloaded_error", "message": str(e)}})
                return

            full_text = "".join(text_parts)
            reasoning, content = ("", full_text) if raw_think else split_response_text(full_text, resolved_tmpl)
            clean_content, tool_calls = extract_tool_calls(content, resolved_tmpl) if tools else (content, [])
            blocks: list[dict] = []
            if reasoning:
                blocks.append({"type": "thinking", "thinking": reasoning})
            if clean_content or not tool_calls:
                blocks.append({"type": "text", "text": clean_content})
            blocks.extend(_tool_calls_to_anthropic_blocks(tool_calls))
            self._send_json(200, {
                "id": mid,
                "type": "message",
                "role": "assistant",
                "model": worker.model_id,
                "content": blocks,
                "stop_reason": _anthropic_stop_reason(done_ev, bool(tool_calls)),
                "stop_sequence": None,
                "usage": {
                    "input_tokens": done_ev.get("prompt_tokens", 0),
                    "output_tokens": done_ev.get("generated_tokens", 0),
                },
                "timings": _build_timings(done_ev),
            })

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/unload":
                if self._is_cross_origin_request():
                    self._send_json(403, {"error": {"message": "Cross-origin /api/unload request rejected", "type": "permission_error"}}, close=True)
                    return
                if not self._check_auth(path):
                    return
                try:
                    raw_cl = self.headers.get("Content-Length")
                    if raw_cl is not None:
                        n = int(raw_cl.strip())
                        if 0 < n <= max_body_bytes:
                            self.rfile.read(n)
                except Exception:
                    pass
                unload_fn = getattr(worker, "unload", None)
                if callable(unload_fn):
                    unload_fn()
                if active_cache is not None:
                    active_cache.clear()
                self._send_json(200, {"status": "ok", "unloaded": True}, close=True)
                return
            if not self._check_auth(path):
                return
            if path not in ("/v1/messages", "/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}"}}, close=True)
                return
            if not self._check_json_content_type():
                return
            if path == "/v1/messages":
                self._handle_anthropic_messages()
                return
            try:
                req = self._read_json()
                sampling = _parse_sampling_params(req)
                max_tokens = _parse_max_tokens(req, default=256)
                stop = _parse_stop(req)
                is_chat = (path == "/v1/chat/completions")
                stream_raw = req.get("stream", False)
                if not isinstance(stream_raw, bool):
                    raise RequestValidationError("Invalid stream: expected boolean")
                stream = stream_raw

                tools: list[dict] | None = None
                tool_choice = None
                reasoning_effort: str | None = None
                input_history_pairs: list[tuple[str, str]] | None = None
                resolved_tmpl = resolve_chat_template(_worker_arch(), chat_template)
                user_stop = stop
                effective_stop = _effective_stop_tokens(user_stop, resolved_tmpl) if is_chat else user_stop
                if is_chat:
                    messages = _validate_messages(req.get("messages"))
                    tools = _validate_tools(req.get("tools"))
                    tool_choice = _validate_tool_choice(req.get("tool_choice"))
                    reasoning_effort = _parse_reasoning_effort(req)
                    input_history_pairs = _extract_normalized_history(messages)
                    max_seq = worker.effective_max_seq() if hasattr(worker, "effective_max_seq") else DEFAULT_MAX_SEQ_ESTIMATE
                    prompt = format_chat_prompt(
                        messages,
                        arch=_worker_arch(),
                        template=chat_template,
                        raw_think=raw_think,
                        chat_cache=active_cache,
                        max_seq=max_seq,
                        tools=tools,
                        tool_choice=tool_choice,
                        reasoning_effort=reasoning_effort,
                    )
                else:
                    prompt = _validate_prompt(req)
            except PayloadTooLargeError as e:
                self._send_json(413, {"error": {"message": str(e), "type": "invalid_request_error"}}, close=True)
                return
            except RequestValidationError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}}, close=True)
                return

            # Allow longer generation/SSE lifetime once request headers/body are validated.
            try:
                self.connection.settimeout(max(request_timeout, 300.0))
            except OSError:
                pass

            cid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:12]
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._send_cors()
                self.end_headers()

                splitter = make_stream_splitter(resolved_tmpl) if (is_chat and not raw_think) else None
                raw_parts: list[str] = []
                stream_content_buf: list[str] = []
                buffer_content_for_tools = bool(is_chat and tools)
                try:
                    if is_chat:
                        self._send_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": worker.model_id,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        })
                    for ev in worker.generate_stream(prompt, max_tokens, effective_stop, **sampling):
                        _sync_cache_generation()
                        ev_type = ev.get("event")
                        if ev_type == "token":
                            piece = ev.get("text", "")
                            if is_chat and active_cache is not None:
                                raw_parts.append(piece)
                            if is_chat:
                                if splitter is not None:
                                    for channel, out_text in splitter.feed(piece):
                                        if buffer_content_for_tools and channel == "content":
                                            stream_content_buf.append(out_text)
                                        else:
                                            self._send_sse({
                                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                                "model": worker.model_id,
                                                "choices": [{"index": 0, "delta": {channel: out_text}, "finish_reason": None}],
                                            })
                                elif buffer_content_for_tools:
                                    stream_content_buf.append(piece)
                                else:
                                    self._send_sse({
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": worker.model_id,
                                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                    })
                            else:
                                self._send_sse({
                                    "id": cid, "object": "text_completion", "created": created,
                                    "model": worker.model_id,
                                    "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                                })
                        elif ev_type == "done":
                            if splitter is not None:
                                for channel, out_text in splitter.flush():
                                    if buffer_content_for_tools and channel == "content":
                                        stream_content_buf.append(out_text)
                                    else:
                                        self._send_sse({
                                            "id": cid, "object": "chat.completion.chunk", "created": created,
                                            "model": worker.model_id,
                                            "choices": [{"index": 0, "delta": {channel: out_text}, "finish_reason": None}],
                                        })
                            extracted_tcs: list[dict] = []
                            if buffer_content_for_tools:
                                clean_stream_content, extracted_tcs = extract_tool_calls("".join(stream_content_buf), resolved_tmpl)
                                if clean_stream_content:
                                    self._send_sse({
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": worker.model_id,
                                        "choices": [{"index": 0, "delta": {"content": clean_stream_content}, "finish_reason": None}],
                                    })
                                if extracted_tcs:
                                    delta_tcs = [
                                        {
                                            "index": i,
                                            "id": tc["id"],
                                            "type": tc["type"],
                                            "function": tc["function"],
                                        }
                                        for i, tc in enumerate(extracted_tcs)
                                    ]
                                    self._send_sse({
                                        "id": cid, "object": "chat.completion.chunk", "created": created,
                                        "model": worker.model_id,
                                        "choices": [{"index": 0, "delta": {"tool_calls": delta_tcs}, "finish_reason": None}],
                                    })
                            if is_chat and not extracted_tcs and active_cache is not None and input_history_pairs is not None:
                                raw_full_text = "".join(raw_parts)
                                if _should_cache_assistant_reply(ev, raw_full_text, user_stop):
                                    _, clean_content = split_response_text(raw_full_text, resolved_tmpl)
                                    cache_key = _compute_history_key(input_history_pairs + [("assistant", clean_content)])
                                    active_cache.put(cache_key, raw_full_text)
                            timings = _build_timings(ev)
                            finish_reason = "tool_calls" if extracted_tcs else ev.get("finish_reason", "stop")
                            if is_chat:
                                end_chunk = {
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                    "timings": timings,
                                }
                            else:
                                end_chunk = {
                                    "id": cid, "object": "text_completion", "created": created,
                                    "model": worker.model_id,
                                    "choices": [{"index": 0, "text": "", "finish_reason": ev.get("finish_reason", "stop")}],
                                    "timings": timings,
                                }
                            self._send_sse(end_chunk)
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        elif ev_type == "error":
                            self._send_sse({"error": {"message": ev.get("message", "engine error")}})
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                except EngineCrashedError as e:
                    try:
                        self._send_sse({"error": {"message": str(e), "type": "server_error"}})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return

            # Non-streaming response
            text_parts = []
            done_ev = {}
            try:
                for ev in worker.generate_stream(prompt, max_tokens, effective_stop, **sampling):
                    _sync_cache_generation()
                    ev_type = ev.get("event")
                    if ev_type == "token":
                        text_parts.append(ev.get("text", ""))
                    elif ev_type == "done":
                        done_ev = ev
                    elif ev_type == "error":
                        self._send_json(500, {"error": {"message": ev.get("message", "engine error")}})
                        return
            except EngineCrashedError as e:
                self._send_json(503, {"error": {"message": str(e), "type": "server_error"}})
                return

            full_text = "".join(text_parts)
            pt = done_ev.get("prompt_tokens", 0)
            gt = done_ev.get("generated_tokens", 0)
            timings = _build_timings(done_ev)
            if is_chat:
                message: dict = {"role": "assistant", "content": full_text}
                extracted_tcs: list[dict] = []
                if not raw_think:
                    reasoning, content = split_response_text(full_text, resolved_tmpl)
                    if tools:
                        content, extracted_tcs = extract_tool_calls(content, resolved_tmpl)
                    if extracted_tcs:
                        message["content"] = content if content else None
                        message["tool_calls"] = extracted_tcs
                    else:
                        message["content"] = content
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    if not extracted_tcs and active_cache is not None and input_history_pairs is not None:
                        if _should_cache_assistant_reply(done_ev, full_text, user_stop):
                            cache_key = _compute_history_key(input_history_pairs + [("assistant", content)])
                            active_cache.put(cache_key, full_text)
                elif tools:
                    content, extracted_tcs = extract_tool_calls(full_text, resolved_tmpl)
                    if extracted_tcs:
                        message["content"] = content if content else None
                        message["tool_calls"] = extracted_tcs
                finish_reason = "tool_calls" if extracted_tcs else done_ev.get("finish_reason", "stop")
                resp = {
                    "id": cid, "object": "chat.completion", "created": created, "model": worker.model_id,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": gt, "total_tokens": pt + gt},
                    "timings": timings,
                }
            else:
                resp = {
                    "id": cid, "object": "text_completion", "created": created, "model": worker.model_id,
                    "choices": [{"index": 0, "text": full_text, "finish_reason": done_ev.get("finish_reason", "stop")}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": gt, "total_tokens": pt + gt},
                    "timings": timings,
                }
            self._send_json(200, resp)

    return Handler


def _run_self_test() -> int:
    """Offline self-test requiring no GPU, model, or engine binary."""
    # 1. Hardcoded machine path check
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        src = f.read()
    assert ("D:" + "\\hrx-strata") not in src and ("D:" + "\\llm") not in src, "Hardcoded path found!"

    # 2. --ngram auto handling
    assert _is_ngram_auto("") and _is_ngram_auto("auto") and _is_ngram_auto("AUTO")
    assert not _is_ngram_auto("table.bin")
    _validate_worker_paths(os.path.abspath(__file__), os.path.abspath(__file__), "auto")
    _validate_worker_paths(os.path.abspath(__file__), os.path.abspath(__file__), "AUTO")
    try:
        _validate_worker_paths(os.path.abspath(__file__), os.path.abspath(__file__), "no_such_ngram.bin")
        raise AssertionError("Missing ngram file should fail")
    except FileNotFoundError:
        pass

    # 3. ThinkStreamSplitter & split_think_text
    def run_stream(chunks):
        sp = ThinkStreamSplitter()
        r, c = [], []
        for ch in chunks:
            for k, v in sp.feed(ch):
                (r if k == "reasoning_content" else c).append(v)
        for k, v in sp.flush():
            (r if k == "reasoning_content" else c).append(v)
        return "".join(r), "".join(c)

    splitter_cases = [
        (["<th", "ink>", "reason", "</th", "ink>", "answer"], ("reason", "answer")),
        (list("<think>hello</think>\n\nworld"), ("hello", "world")),
        (["<th", "e ", "cat"], ("", "<the cat")),
        (["<think>", "a < b ", "</th", "e>", " more</think>", "ans"], ("a < b </the> more", "ans")),
        (["plain ", "text"], ("", "plain text")),
        (["<think>", "unclosed"], ("unclosed", "")),
        (["<th"], ("", "<th")),
        (["<think>a<</think>b"], ("a<", "b")),
        (["<think>r1</think>\n", "<think>r2</think>\n", "ans"], ("r1r2", "ans")),
        (["<think>r</think>\n", "  indented"], ("r", "  indented")),
    ]
    for chunks, expected in splitter_cases:
        assert run_stream(chunks) == expected, f"Stream mismatch for {chunks}"
        assert split_think_text("".join(chunks)) == expected, f"Non-stream mismatch for {chunks}"

    # 4. Multi-turn ChatHistoryCache unit tests
    cache = ChatHistoryCache(maxsize=2)
    k1 = _compute_history_key([("user", "u1"), ("assistant", "same")])
    k2 = _compute_history_key([("user", "u2"), ("assistant", "same")])
    assert k1 != k2, "History prefix keys must not collide"
    cache.put(k1, "<think>r1</think>\n\nsame")
    cache.put(k2, "<think>r2</think>\n\nsame")
    assert cache.get(k1) == "<think>r1</think>\n\nsame"
    k3 = _compute_history_key([("user", "u3"), ("assistant", "same")])
    cache.put(k3, "<think>r3</think>\n\nsame")
    # k2 was LRU and must be evicted
    assert cache.get(k2) is None and cache.get(k1) is not None and cache.get(k3) is not None

    p_hit = format_qwen4_chat(
        [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "same"}, {"role": "user", "content": "next"}],
        raw_think=False,
        chat_cache=cache,
        max_seq=4096,
    )
    assert "<think>r1</think>\n\nsame" in p_hit
    p_fb = format_qwen4_chat(
        [{"role": "user", "content": "uX"}, {"role": "assistant", "content": "ans", "reasoning_content": "rcX"}],
        raw_think=False,
        chat_cache=cache,
        max_seq=4096,
    )
    assert "<think>\nrcX\n</think>\n\nans" in p_fb
    p_trunc = format_qwen4_chat(
        [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "same"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "same"},
        ],
        raw_think=False,
        chat_cache=ChatHistoryCache(maxsize=8),
        max_seq=80,
    )
    assert "<think>" not in p_trunc
    assert not _should_cache_assistant_reply({"finish_reason": "stop"}, "abcSTOP", ["STOP"])
    assert not _should_cache_assistant_reply({"finish_reason": "stop", "stop_reason": "stop"}, "abc", [])
    assert not _should_cache_assistant_reply({"finish_reason": "stop", "stop_reason": "stop_string"}, "abc", [])
    assert not _should_cache_assistant_reply({"finish_reason": "length"}, "abc", [])
    assert not _should_cache_assistant_reply({"finish_reason": "stop", "hit_stop": True}, "abc", [])
    assert _should_cache_assistant_reply({"finish_reason": "stop", "stop_reason": "eos"}, "abc", [])
    assert _should_cache_assistant_reply({"finish_reason": "stop"}, "abc", ["STOP"])

    # 4b. resolve_default_exe() checks both SCRIPT_DIR/build and SCRIPT_DIR (post-install layout)
    import tempfile
    global SCRIPT_DIR
    orig_script_dir = SCRIPT_DIR
    orig_env_exe = os.environ.pop("STRATA_HRX_EXE", None)
    try:
        with tempfile.TemporaryDirectory() as td:
            SCRIPT_DIR = td
            bin_name = "strata_hrx_mtp.exe" if os.name == "nt" else "strata_hrx_mtp"
            sibling = os.path.join(td, bin_name)
            with open(sibling, "wb") as f:
                f.write(b"")
            assert resolve_default_exe() == sibling
            built_dir = os.path.join(td, "build")
            os.makedirs(built_dir, exist_ok=True)
            built = os.path.join(built_dir, bin_name)
            with open(built, "wb") as f:
                f.write(b"")
            assert resolve_default_exe() == built
    finally:
        SCRIPT_DIR = orig_script_dir
        if orig_env_exe is not None:
            os.environ["STRATA_HRX_EXE"] = orig_env_exe

    # 5. EngineWorker crash detection, drain, and auto-respawn with mock subprocess
    class MockProc:
        def __init__(self, script_lines, fail_on_write=False, exit_after_lines=None):
            self.stdin = io.StringIO()
            self._lines = list(script_lines)
            self._fail_on_write = fail_on_write
            self._exit_after_lines = exit_after_lines
            self._read_count = 0
            self._dead = False
            self.stdout = self

        def readline(self):
            if self._dead:
                return ""
            if self._exit_after_lines is not None and self._read_count >= self._exit_after_lines:
                self._dead = True
                return ""
            if not self._lines:
                self._dead = True
                return ""
            self._read_count += 1
            return self._lines.pop(0) + "\n"

        def poll(self):
            return 1 if self._dead else None

        def kill(self):
            self._dead = True

        def wait(self, timeout=None):
            self._dead = True
            return 1

    spawn_count = {"n": 0}
    def mock_popen(*args, **kwargs):
        spawn_count["n"] += 1
        if spawn_count["n"] == 1:
            return MockProc([
                json.dumps({"event": "ready", "max_seq": 4096}),
                json.dumps({"event": "token", "text": "<th"}),
                json.dumps({"event": "token", "text": "ink>r</think>\n\n"}),
                json.dumps({"event": "token", "text": "ok"}),
                json.dumps({"event": "done", "prompt_tokens": 5, "generated_tokens": 3, "prefix_cached": 0, "finish_reason": "stop"}),
                json.dumps({"event": "token", "text": "partial"}),
                # Next readline hits EOF -> simulated crash mid-generation
            ])
        return MockProc([
            json.dumps({"event": "ready", "max_seq": 4096}),
            json.dumps({"event": "token", "text": "recovered"}),
            json.dumps({"event": "done", "prompt_tokens": 5, "generated_tokens": 1, "prefix_cached": 0, "finish_reason": "stop"}),
            json.dumps({"event": "token", "text": "drain1"}),
            json.dumps({"event": "done", "prompt_tokens": 5, "generated_tokens": 1, "prefix_cached": 0, "finish_reason": "stop"}),
            json.dumps({"event": "token", "text": "AFTER_DRAIN"}),
            json.dumps({"event": "done", "prompt_tokens": 5, "generated_tokens": 1, "prefix_cached": 0, "finish_reason": "stop"}),
        ])

    mw = EngineWorker(
        exe="mock_exe",
        model="mock-model-00001-of-00002.gguf",
        ngram="Auto",
        mtp=3,
        draft_vocab=65536,
        device="",
        max_seq=4096,
        _popen_factory=mock_popen,
        _skip_path_check=True,
    )
    assert mw.model_id == "mock-model"
    assert "--ngram" in mw._cmd and mw._cmd[mw._cmd.index("--ngram") + 1] == "auto"
    assert mw.is_alive() and spawn_count["n"] == 1

    evs = list(mw.generate_stream("p1", 16))
    assert evs[-1]["event"] == "done"

    # Crash mid-generation
    try:
        list(mw.generate_stream("p2", 16))
        raise AssertionError("Expected EngineCrashedError on EOF")
    except EngineCrashedError:
        pass
    assert not mw.is_alive()

    # Next request auto-respawns
    evs2 = list(mw.generate_stream("p3", 16))
    assert spawn_count["n"] == 2 and mw.is_alive()
    assert "".join(e.get("text", "") for e in evs2 if e.get("event") == "token") == "recovered"

    # Early close drains until done so next request stays framed
    gen = mw.generate_stream("p4", 16)
    assert next(gen)["text"] == "drain1"
    gen.close()
    evs3 = list(mw.generate_stream("p5", 16))
    assert "".join(e.get("text", "") for e in evs3 if e.get("event") == "token") == "AFTER_DRAIN"

    # 6. HTTP E2E tests (auth, /v1/models/<id>, 400/401/404/413, crash 503/SSE error, multi-turn LRU)
    class FakeHTTPWorker:
        model_id = "test-model"
        ready_info = {"max_seq": 4096}
        def __init__(self):
            self.alive = True
            self.crash_next = False
            self.last_prompt = None
            self.last_kwargs = None
            self.reply_tokens = ["<th", "ink>", "step1", "</th", "ink>\n\n", "final"]
            self.reply_done = {
                "event": "done", "prompt_tokens": 12, "generated_tokens": 6,
                "prefix_cached": 8, "ttft_ms": 5.0, "decode_ms": 10.0,
                "tps": 200.0, "accept_rate": 0.8, "finish_reason": "stop",
            }
        def is_alive(self):
            return self.alive
        def effective_max_seq(self):
            return 4096
        def generate_stream(self, prompt, max_tokens, stop=None, **kwargs):
            self.last_prompt = prompt
            self.last_kwargs = kwargs
            if self.crash_next:
                self.alive = False
                self.crash_next = False
                raise EngineCrashedError("simulated crash")
            for t in self.reply_tokens:
                yield {"event": "token", "text": t}
            yield dict(self.reply_done)

    def http_req(port, method, path, body=None, headers=None):
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    fw = FakeHTTPWorker()
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(fw, raw_think=False, api_key="secret-123", max_body_bytes=512, request_timeout=5.0),
    )
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        auth_hdr = {"Authorization": "Bearer secret-123"}

        # /health requires no auth
        code, txt = http_req(port, "GET", "/health")
        assert code == 200 and json.loads(txt)["status"] == "ok"
        fw.alive = False
        code, txt = http_req(port, "GET", "/health")
        assert code == 503 and json.loads(txt)["status"] == "error"
        fw.alive = True

        # Auth checks
        code, _ = http_req(port, "GET", "/v1/models")
        assert code == 401
        code, _ = http_req(port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert code == 401
        code, txt = http_req(port, "GET", "/v1/models", headers=auth_hdr)
        assert code == 200 and json.loads(txt)["data"][0]["id"] == "test-model"

        # /v1/models/<id>
        code, txt = http_req(port, "GET", "/v1/models/test-model", headers=auth_hdr)
        assert code == 200 and json.loads(txt)["id"] == "test-model"
        code, _ = http_req(port, "GET", "/v1/models/unknown-model", headers=auth_hdr)
        assert code == 404

        # 400 validations
        bad_payloads = [
            {"messages": []},
            {"messages": [{"role": "user", "content": 123}]},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "10"},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": True},
            {"messages": [{"role": "user", "content": "hi"}], "stop": 42},
            {"messages": [{"role": "user", "content": "hi"}], "stop": ["ok", 99]},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": "hot"},
            {"messages": [{"role": "user", "content": "hi"}], "stream": "yes"},
        ]
        for bp in bad_payloads:
            code, _ = http_req(port, "POST", "/v1/chat/completions", body=bp, headers=auth_hdr)
            assert code == 400, f"Expected 400 for {bp}, got {code}"
        code, _ = http_req(port, "POST", "/v1/completions", body={"prompt": 123}, headers=auth_hdr)
        assert code == 400
        code, _ = http_req(port, "POST", "/v1/chat/completions", body=b"{not-json", headers=auth_hdr)
        assert code == 400

        # Invalid/negative Content-Length (400) & oversized Content-Length (413)
        for raw_cl, expected_code in [("abc", 400), ("-5", 400), ("99999", 413)]:
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                s.sendall(
                    f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Authorization: Bearer secret-123\r\nContent-Length: {raw_cl}\r\n\r\n".encode("ascii")
                )
                resp_head = s.recv(4096).decode("utf-8", errors="replace")
                assert f" {expected_code} " in resp_head, f"CL={raw_cl}: expected {expected_code}, got {resp_head!r}"
            finally:
                s.close()

        # Multi-turn chat Turn 1 (non-stream) caches raw <think>, Turn 2 restores it!
        code, txt = http_req(
            port, "POST", "/v1/chat/completions",
            body={"messages": [{"role": "user", "content": "q1"}], "temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 42},
            headers=auth_hdr,
        )
        assert code == 200
        r1 = json.loads(txt)
        assert fw.last_kwargs == {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 42}
        assert r1["choices"][0]["message"] == {"role": "assistant", "content": "final", "reasoning_content": "step1"}
        assert r1["timings"]["prefix_cached"] == 8

        fw.reply_tokens = ["<think>step2</think>\n\n", "ans2"]
        code, txt = http_req(
            port, "POST", "/v1/chat/completions",
            body={
                "messages": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "final"},
                    {"role": "user", "content": "q2"},
                ],
                "stream": True,
                "temperature": 0.0,
            },
            headers=auth_hdr,
        )
        assert code == 200
        assert "<think>step1</think>\n\nfinal" in fw.last_prompt, f"Turn 2 did not restore raw think: {fw.last_prompt!r}"
        assert fw.last_kwargs == {"temperature": 0.0}
        rs, cs = [], []
        for line in txt.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                obj = json.loads(line[6:])
                d = obj["choices"][0]["delta"]
                if "reasoning_content" in d:
                    rs.append(d["reasoning_content"])
                if "content" in d:
                    cs.append(d["content"])
        assert "".join(rs) == "step2" and "".join(cs) == "ans2"

        # Turn 3 verifies streamed Turn 2 was also cached and restored!
        code, _ = http_req(
            port, "POST", "/v1/chat/completions",
            body={
                "messages": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "final"},
                    {"role": "user", "content": "q2"},
                    {"role": "assistant", "content": "ans2"},
                    {"role": "user", "content": "q3"},
                ],
            },
            headers=auth_hdr,
        )
        assert code == 200
        assert "<think>step2</think>\n\nans2" in fw.last_prompt, "Streamed Turn 2 was not restored in Turn 3"

        # Crash handling: non-stream -> 503, stream -> SSE error
        fw.crash_next = True
        code, txt = http_req(port, "POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "x"}]}, headers=auth_hdr)
        assert code == 503 and "simulated crash" in txt
        fw.alive = True
        fw.crash_next = True
        code, txt = http_req(port, "POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "x"}], "stream": True}, headers=auth_hdr)
        assert code == 200 and "simulated crash" in txt and "data: [DONE]" in txt
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 7. v1.1 Architecture auto-detection, chat templates (qwen/gemma/llama3), Gemma multi-turn cache, offload flags
    assert resolve_chat_template("qwen4exp") == "qwen"
    assert resolve_chat_template("qwen2") == "qwen"
    assert resolve_chat_template("qwen3") == "qwen"
    assert resolve_chat_template("gemma3") == "gemma"
    assert resolve_chat_template("gemma2") == "gemma"
    assert resolve_chat_template("llama") == "llama3"
    assert resolve_chat_template("mistral") == "llama3"
    assert resolve_chat_template("") == "qwen"
    assert resolve_chat_template("qwen4exp", "gemma") == "gemma"
    assert resolve_chat_template("gemma3", "llama3") == "llama3"

    g_cache = ChatHistoryCache(maxsize=8)
    g_turn1_msgs = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hello"}]
    g_p1 = format_chat_prompt(g_turn1_msgs, arch="gemma3", chat_cache=g_cache, max_seq=4096)
    assert g_p1 == "<start_of_turn>user\nBe concise.\n\nHello<end_of_turn>\n<start_of_turn>model\n", f"Gemma p1: {g_p1!r}"
    # Store non-think plain reply (as Gemma 3 produces) and verify transparent splitter + LRU hit
    sp_g = ThinkStreamSplitter()
    g_evs = sp_g.feed("Hi there!") + sp_g.flush()
    assert g_evs == [("content", "Hi there!")]
    g_key = _compute_history_key(_extract_normalized_history(g_turn1_msgs) + [("assistant", "Hi there!")])
    g_cache.put(g_key, "Hi there!")
    g_turn2_msgs = g_turn1_msgs + [{"role": "assistant", "content": "Hi there!"}, {"role": "user", "content": "Bye"}]
    g_p2 = format_chat_prompt(g_turn2_msgs, arch="gemma3", chat_cache=g_cache, max_seq=4096)
    assert g_p2 == (
        "<start_of_turn>user\nBe concise.\n\nHello<end_of_turn>\n"
        "<start_of_turn>model\nHi there!<end_of_turn>\n"
        "<start_of_turn>user\nBye<end_of_turn>\n"
        "<start_of_turn>model\n"
    ), f"Gemma p2: {g_p2!r}"
    # Gemma system-only edge case
    g_sys_only = format_chat_prompt([{"role": "system", "content": "Only sys"}], arch="gemma3")
    assert g_sys_only == "<start_of_turn>user\nOnly sys<end_of_turn>\n<start_of_turn>model\n"
    # Gemma multi-turn cache with synthetic <think> raw reply
    g_think_cache = ChatHistoryCache(maxsize=4)
    g_tkey = _compute_history_key(_extract_normalized_history(g_turn1_msgs) + [("assistant", "Hi!")])
    g_think_cache.put(g_tkey, "<think>gt</think>\n\nHi!")
    g_tp2 = format_chat_prompt(
        g_turn1_msgs + [{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "Next"}],
        arch="gemma3",
        chat_cache=g_think_cache,
        max_seq=4096,
    )
    assert "<start_of_turn>model\n<think>gt</think>\n\nHi!<end_of_turn>\n" in g_tp2

    l_prompt = format_chat_prompt(
        [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hi"}],
        arch="llama",
    )
    assert l_prompt == (
        "<|start_header_id|>system<|end_header_id|>\n\nSys<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    ), f"Llama3 prompt: {l_prompt!r}"

    # Offload CLI args & omitted --ngram for Dense models
    def mock_gemma_popen(*args, **kwargs):
        return MockProc([json.dumps({"event": "ready", "arch": "gemma3", "max_seq": 4096})])

    gw = EngineWorker(
        exe="mock_exe",
        model="gemma-3-27b-it-Q4_K_M.gguf",
        ngram="",
        mtp=0,
        draft_vocab=0,
        device="",
        max_seq=4096,
        prefill_chunk=128,
        vram_budget_mb=0,
        offload="staging",
        _popen_factory=mock_gemma_popen,
        _skip_path_check=True,
    )
    assert gw.arch == "gemma3"
    assert "--ngram" not in gw._cmd
    assert "--mtp" not in gw._cmd
    assert "--prefill-chunk" in gw._cmd and gw._cmd[gw._cmd.index("--prefill-chunk") + 1] == "128"
    assert "--vram-budget-mb" in gw._cmd and gw._cmd[gw._cmd.index("--vram-budget-mb") + 1] == "0"
    assert "--offload" in gw._cmd and gw._cmd[gw._cmd.index("--offload") + 1] == "staging"

    # --prefill-chunk validation (omitted, 1, invalid 0 / -4 / env)
    assert "--prefill-chunk" not in mw._cmd
    for bad_pc in (0, -4, True):
        try:
            EngineWorker(
                exe="mock_exe", model="m.gguf", ngram="", mtp=0, draft_vocab=0, device="",
                prefill_chunk=bad_pc, _popen_factory=mock_gemma_popen, _skip_path_check=True,
            )
            raise AssertionError(f"Expected ValueError for prefill_chunk={bad_pc!r}")
        except ValueError:
            pass
    old_pc_env = os.environ.get("STRATA_HRX_PREFILL_CHUNK")
    try:
        os.environ["STRATA_HRX_PREFILL_CHUNK"] = "256"
        assert parse_env_positive_int("STRATA_HRX_PREFILL_CHUNK", None) == 256
        for bad_env in ("0", "-1", "abc"):
            os.environ["STRATA_HRX_PREFILL_CHUNK"] = bad_env
            try:
                parse_env_positive_int("STRATA_HRX_PREFILL_CHUNK", None)
                raise AssertionError(f"Expected ValueError for STRATA_HRX_PREFILL_CHUNK={bad_env!r}")
            except ValueError:
                pass
    finally:
        if old_pc_env is None:
            os.environ.pop("STRATA_HRX_PREFILL_CHUNK", None)
        else:
            os.environ["STRATA_HRX_PREFILL_CHUNK"] = old_pc_env

    # HTTP E2E verifying /health arch & auto-switched Gemma chat template
    gw_http = FakeHTTPWorker()
    gw_http.model_id = "gemma-3-4b-it"
    gw_http.ready_info = {"arch": "gemma3", "max_seq": 4096}
    gw_http.reply_tokens = ["Hello", " from Gemma!"]
    g_httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gw_http, raw_think=False))
    g_port = g_httpd.server_address[1]
    threading.Thread(target=g_httpd.serve_forever, daemon=True).start()
    try:
        code, txt = http_req(g_port, "GET", "/health")
        h = json.loads(txt)
        assert code == 200 and h["arch"] == "gemma3" and h["engine"]["arch"] == "gemma3" and h["chat_template"] == "gemma"
        code, txt = http_req(g_port, "GET", "/v1/models/gemma-3-4b-it")
        assert code == 200 and json.loads(txt)["arch"] == "gemma3"
        code, txt = http_req(
            g_port, "POST", "/v1/chat/completions",
            body={"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]},
        )
        r = json.loads(txt)
        assert code == 200
        assert gw_http.last_prompt == "<start_of_turn>user\nS\n\nU<end_of_turn>\n<start_of_turn>model\n"
        assert r["choices"][0]["message"] == {"role": "assistant", "content": "Hello from Gemma!"}
    finally:
        g_httpd.shutdown()
        g_httpd.server_close()

    # 8. v1.3 Muse Glimmer template, channel reasoning_content separation, eot/eos stop tokens, multi-turn LRU
    assert resolve_chat_template("muse-glimmer") == "muse"
    assert resolve_chat_template("muse") == "muse"
    assert resolve_chat_template("qwen4exp", "muse") == "muse"
    assert _should_cache_assistant_reply({"finish_reason": "stop", "stop_reason": "eot"}, "abc", [])
    assert _effective_stop_tokens(["STOP"], "muse") == ["STOP", "<|eot|>", "<|end_of_text|>"]
    assert _effective_stop_tokens(["STOP", "<|eot|>"], "muse") == ["STOP", "<|eot|>", "<|end_of_text|>"]
    assert _effective_stop_tokens(["STOP"], "qwen") == ["STOP"]

    def run_muse_stream(chunks):
        sp = MuseStreamSplitter()
        r, c = [], []
        for ch in chunks:
            for k, v in sp.feed(ch):
                (r if k == "reasoning_content" else c).append(v)
        for k, v in sp.flush():
            (r if k == "reasoning_content" else c).append(v)
        return "".join(r), "".join(c)

    muse_cases = [
        (
            ["<|start|>assistant to=self<|message|>step", " one<|eom|><|start|>assistant to=user<|message|>final", " ans<|eot|>"],
            ("step one", "final ans"),
        ),
        (
            [" to", "=self", "<|mes", "sage|>", "think", "<|eo", "m|>", "<|start|>", "assistant", " to=user", "<|message|>", "ok", "<|eo", "t|>"],
            ("think", "ok"),
        ),
        (
            list(" to=self<|message|>abc<|eom|><|start|>assistant to=user<|message|>xyz<|end_of_text|>"),
            ("abc", "xyz"),
        ),
        (
            [" to=user<|message|>direct ", "reply<|eot|>"],
            ("", "direct reply"),
        ),
        (
            ["<|message|>plain msg<|eot|>"],
            ("", "plain msg"),
        ),
        (
            ["plain ", "text<|eot|>"],
            ("", "plain text"),
        ),
        (
            ["to=", "something"],
            ("", "to=something"),
        ),
        (
            [" to=self<|message|>r1<|eom|>\n<|start|>assistant to=self<|message|>r2<|eom|><|start|>assistant to=user<|message|>ans<|eot|>"],
            ("r1r2", "ans"),
        ),
        (
            [" to=self<|message|>partial reasoning"],
            ("partial reasoning", ""),
        ),
        (
            ["   hello <world>"],
            ("", "   hello <world>"),
        ),
    ]
    for chunks, expected in muse_cases:
        assert run_muse_stream(chunks) == expected, f"Muse stream mismatch for {chunks}"
        assert split_response_text("".join(chunks), "muse") == expected, f"Muse non-stream mismatch for {chunks}"

    m_msgs1 = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    m_p1 = format_chat_prompt(m_msgs1, arch="muse-glimmer")
    assert m_p1 == (
        "<|begin_of_text|><|start|>system<|message|>Be brief.<|eot|>"
        "<|start|>user<|message|>Hi<|eot|>"
        "<|start|>assistant"
    ), f"Muse p1 mismatch: {m_p1!r}"

    # HTTP E2E for muse-glimmer: /health, auto template, reasoning separation (non-stream & SSE), multi-turn LRU, eot stop
    class FakeMuseWorker(FakeHTTPWorker):
        def __init__(self):
            super().__init__()
            self.model_id = "Muse-Glimmer-1.5-30B-UD-IQ3_XXS"
            self.ready_info = {"arch": "muse-glimmer", "max_seq": 4096}
            self.last_stop = None
            self.reply_tokens = [
                " to=self<|mes", "sage|>Check math.<|eo", "m|>",
                "<|start|>assistant to=user<|message|>42", "<|eo", "t|>",
            ]
            self.reply_done = {
                "event": "done", "prompt_tokens": 20, "generated_tokens": 18,
                "prefix_cached": 0, "ttft_ms": 10.0, "decode_ms": 20.0,
                "tps": 100.0, "accept_rate": 0.0, "finish_reason": "stop", "stop_reason": "eot",
            }
        def generate_stream(self, prompt, max_tokens, stop=None, **kwargs):
            self.last_stop = list(stop or [])
            yield from super().generate_stream(prompt, max_tokens, stop=stop, **kwargs)

    mw_http = FakeMuseWorker()
    m_httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mw_http, raw_think=False))
    m_port = m_httpd.server_address[1]
    threading.Thread(target=m_httpd.serve_forever, daemon=True).start()
    try:
        code, txt = http_req(m_port, "GET", "/health")
        mh = json.loads(txt)
        assert code == 200 and mh["arch"] == "muse-glimmer" and mh["chat_template"] == "muse"
        code, txt = http_req(m_port, "POST", "/v1/chat/completions", body={"messages": m_msgs1})
        mr1 = json.loads(txt)
        assert code == 200
        assert mw_http.last_prompt == m_p1
        assert "<|eot|>" in mw_http.last_stop and "<|end_of_text|>" in mw_http.last_stop
        assert mr1["choices"][0]["message"] == {
            "role": "assistant", "reasoning_content": "Check math.", "content": "42",
        }
        # Turn 2 SSE: stripped assistant content "42" must restore exact raw Muse channel output!
        mw_http.reply_tokens = [" to=self<|message|>More.<|eom|><|start|>assistant to=user<|message|>Done!<|end_of_text|>"]
        code, txt = http_req(
            m_port, "POST", "/v1/chat/completions",
            body={
                "messages": m_msgs1 + [{"role": "assistant", "content": "42"}, {"role": "user", "content": "Next"}],
                "stream": True,
            },
        )
        assert code == 200
        expected_prefix = m_p1 + " to=self<|message|>Check math.<|eom|><|start|>assistant to=user<|message|>42<|eot|>"
        assert mw_http.last_prompt == expected_prefix + "<|start|>user<|message|>Next<|eot|><|start|>assistant", (
            f"Muse Turn 2 prefix mismatch: {mw_http.last_prompt!r}"
        )
        rs, cs = [], []
        for line in txt.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                obj = json.loads(line[6:])
                d = obj["choices"][0]["delta"]
                if "reasoning_content" in d:
                    rs.append(d["reasoning_content"])
                if "content" in d:
                    cs.append(d["content"])
        assert "".join(rs) == "More." and "".join(cs) == "Done!"
    finally:
        m_httpd.shutdown()
        m_httpd.server_close()

    # 9. v0.1.0 alias, auto-unload, /api/unload, tools/tool_calls, reasoning_effort, timings, Anthropic /v1/messages
    assert SERVER_VERSION == "0.3.1"
    assert _parse_reasoning_effort({"reasoning_effort": "off"}) == "off"
    assert _parse_reasoning_effort({"reasoning_effort": "HIGH"}) == "high"
    p_eff_off = format_chat_prompt([{"role": "user", "content": "hi"}], arch="qwen4exp", reasoning_effort="off")
    assert p_eff_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")

    # Tool extraction: JSON <tool_call>, XML <function=...>, Muse to=<tool>
    tc_c1, tc1 = extract_tool_calls('Sure.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>', "qwen")
    assert tc_c1 == "Sure." and len(tc1) == 1 and tc1[0]["function"]["name"] == "get_weather"
    assert json.loads(tc1[0]["function"]["arguments"]) == {"city": "Tokyo"}
    tc_c2, tc2 = extract_tool_calls('<function=add><parameter=a>3</parameter><parameter=b>4</parameter><parameter=label>sum</parameter></function>', "qwen")
    assert tc_c2 == "" and len(tc2) == 1 and tc2[0]["function"]["name"] == "add"
    assert json.loads(tc2[0]["function"]["arguments"]) == {"a": 3, "b": 4, "label": "sum"}
    tc_c3, tc3 = extract_tool_calls('<|start|>assistant to=read_file<|message|>{"path": "a.py"}<|eom|>', "muse")
    assert tc_c3 == "" and len(tc3) == 1 and tc3[0]["function"]["name"] == "read_file"
    assert json.loads(tc3[0]["function"]["arguments"]) == {"path": "a.py"}
    tc_c4, tc4 = extract_tool_calls(' to=user<|message|>hello', "muse")
    assert tc4 == [] and tc_c4 == ' to=user<|message|>hello'
    tc_c5, tc5 = extract_tool_calls(
        '<|start|>assistant to=a<|message|>{"x": 1}<|start|>assistant to=b<|message|>{"y": 2}',
        "muse",
    )
    assert tc_c5 == "" and [c["function"]["name"] for c in tc5] == ["a", "b"]

    # Tool prompt injection & history formatting
    sample_tools = [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
    pt_q = format_chat_prompt(
        [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": '{"expr":"2+2"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "4"},
        ],
        arch="qwen4exp", tools=sample_tools, tool_choice="required",
    )
    assert "<tools>" in pt_q and "<tool_call>" in pt_q and "<tool_response>\n4\n</tool_response>" in pt_q and "You must call at least one tool." in pt_q
    pt_m = format_chat_prompt([{"role": "user", "content": "2+2?"}], arch="muse-glimmer", tools=sample_tools)
    assert "<tools>" in pt_m and "to=<tool_name><|message|>" in pt_m

    # Worker alias + unload + auto-reload + idle auto-unload
    ul_spawn = {"n": 0}
    def mock_ul_popen(*args, **kwargs):
        ul_spawn["n"] += 1
        return MockProc([
            json.dumps({"event": "ready", "arch": "qwen4exp", "max_seq": 16384}),
            json.dumps({"event": "token", "text": "ok"}),
            json.dumps({"event": "done", "prompt_tokens": 10, "generated_tokens": 2, "ttft_ms": 20.0, "decode_ms": 10.0, "tps": 200.0, "finish_reason": "stop"}),
        ])
    uw = EngineWorker(
        exe="mock_exe", model="Swift-Qwen4-35B-A3B.gguf", ngram="auto", mtp=3, draft_vocab=65536,
        device="", max_seq=16384, alias="qwen4-jp", _popen_factory=mock_ul_popen, _skip_path_check=True,
    )
    assert uw.model_id == "qwen4-jp" and uw.effective_max_seq() == 16384 and uw.generation == 1
    assert uw.unload() and uw.is_unloaded() and not uw.is_alive()
    # Request transparently reloads engine
    evs_r = list(uw.generate_stream("hi", 8))
    assert ul_spawn["n"] == 2 and not uw.is_unloaded() and uw.generation == 2 and evs_r[-1]["event"] == "done"
    # Idle auto-unload triggers cleanly
    uw.last_activity = time.monotonic() - 10.0
    assert uw.try_unload_if_idle(0.1) and uw.is_unloaded()

    # HTTP E2E: /health while unloaded (200), POST /api/unload, tools (non-stream & SSE), timings, Anthropic /v1/messages
    class FakeV010Worker(FakeHTTPWorker):
        def __init__(self):
            super().__init__()
            self.model_id = "qwen4-jp"
            self.ready_info = {"arch": "qwen4exp", "max_seq": 16384}
            self.unloaded = False
            self.generation = 1
        def is_unloaded(self):
            return self.unloaded
        def pending_count(self):
            return 0
        def effective_max_seq(self):
            return 16384
        def unload(self):
            self.unloaded = True
            self.alive = False
            return True
        def generate_stream(self, prompt, max_tokens, stop=None, **kwargs):
            if self.unloaded:
                self.unloaded = False
                self.alive = True
                self.generation += 1
            yield from super().generate_stream(prompt, max_tokens, stop=stop, **kwargs)

    vw = FakeV010Worker()
    v_httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(vw, raw_think=False, api_key="k1"))
    v_port = v_httpd.server_address[1]
    threading.Thread(target=v_httpd.serve_forever, daemon=True).start()
    try:
        vh = {"Authorization": "Bearer k1"}
        code, _ = http_req(v_port, "POST", "/api/unload", body={})
        assert code == 401
        code, txt = http_req(v_port, "POST", "/api/unload", body={}, headers=vh)
        assert code == 200 and json.loads(txt) == {"status": "ok", "unloaded": True}
        code, txt = http_req(v_port, "GET", "/health")
        hd = json.loads(txt)
        assert code == 200 and hd["status"] == "ok" and hd["service"] == "strata-hrx-loom"
        assert hd["model"] == "qwen4-jp" and hd["unloaded"] is True and hd["max_context"] == 16384 and hd["waiting"] == 0

        # OpenAI tools non-stream (auto-reloads from unloaded!)
        vw.reply_tokens = ['<think>use tool</think>\n', '<tool_call>{"name":"calc","arguments":{"x":7}}</tool_call>']
        vw.reply_done = {"event": "done", "prompt_tokens": 100, "generated_tokens": 20, "ttft_ms": 50.0, "decode_ms": 100.0, "tps": 200.0, "finish_reason": "stop"}
        code, txt = http_req(
            v_port, "POST", "/v1/chat/completions",
            body={"messages": [{"role": "user", "content": "calc 7"}], "tools": sample_tools, "reasoning_effort": "low"},
            headers=vh,
        )
        tr = json.loads(txt)
        assert code == 200 and not vw.unloaded
        assert tr["model"] == "qwen4-jp" and tr["choices"][0]["finish_reason"] == "tool_calls"
        assert tr["choices"][0]["message"]["reasoning_content"] == "use tool"
        assert tr["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "calc"
        assert tr["timings"]["predicted_per_second"] == 200.0 and tr["timings"]["prompt_per_second"] == 2000.0
        assert tr["timings"]["predicted_ms"] == 100.0 and tr["timings"]["prompt_ms"] == 50.0

        # OpenAI tools SSE
        code, txt = http_req(
            v_port, "POST", "/v1/chat/completions",
            body={"messages": [{"role": "user", "content": "calc 7"}], "tools": sample_tools, "stream": True},
            headers=vh,
        )
        assert code == 200 and '"tool_calls"' in txt and '"finish_reason": "tool_calls"' in txt and "data: [DONE]" in txt

        # Anthropic /v1/messages (x-api-key auth, non-stream & SSE)
        code, _ = http_req(v_port, "POST", "/v1/messages", body={"messages": [{"role": "user", "content": "hi"}]})
        assert code == 401
        vw.reply_tokens = ['<think>t</think>\n', 'Hello Claude!']
        code, txt = http_req(
            v_port, "POST", "/v1/messages",
            body={"system": "Be nice", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
            headers={"x-api-key": "k1"},
        )
        ar = json.loads(txt)
        assert code == 200 and ar["type"] == "message" and ar["model"] == "qwen4-jp" and ar["stop_reason"] == "end_turn"
        assert ar["content"][0] == {"type": "thinking", "thinking": "t"} and ar["content"][1] == {"type": "text", "text": "Hello Claude!"}
        code, txt = http_req(
            v_port, "POST", "/v1/messages",
            body={"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 64},
            headers={"x-api-key": "k1"},
        )
        assert code == 200 and "event: message_start" in txt and "thinking_delta" in txt and "text_delta" in txt and "event: message_stop" in txt
        # Anthropic tool_use response
        vw.reply_tokens = ['<tool_call>{"name":"calc","arguments":{"x":9}}</tool_call>']
        code, txt = http_req(
            v_port, "POST", "/v1/messages",
            body={"messages": [{"role": "user", "content": "9"}], "tools": [{"name": "calc", "input_schema": {"type": "object"}}]},
            headers={"x-api-key": "k1"},
        )
        atr = json.loads(txt)
        assert code == 200 and atr["stop_reason"] == "tool_use" and atr["content"][0]["type"] == "tool_use" and atr["content"][0]["input"] == {"x": 9}
    finally:
        v_httpd.shutdown()
        v_httpd.server_close()

    # 10. DFlash-2 & KV cache options forwarding, validation, timings passthrough, /health config
    df_w = EngineWorker(
        exe="mock_exe",
        model="Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
        ngram="",
        mtp=0,
        draft_vocab=0,
        device="",
        max_seq=16384,
        dflash="dflash-muse.gguf",
        dflash_block=16,
        kv_type="q8_0",
        kv_offload="gtt",
        suffix="auto",
        iq_repack="1",
        prefix_slots=4,
        prefix_cache_dir="tmp_kv_cache",
        alias="muse-df",
        _popen_factory=mock_ul_popen,
        _skip_path_check=True,
    )
    assert "--dflash" in df_w._cmd and df_w._cmd[df_w._cmd.index("--dflash") + 1] == "dflash-muse.gguf"
    assert "--dflash-block" in df_w._cmd and df_w._cmd[df_w._cmd.index("--dflash-block") + 1] == "16"
    assert "--kv-type" in df_w._cmd and df_w._cmd[df_w._cmd.index("--kv-type") + 1] == "q8_0"
    assert "--kv-offload" in df_w._cmd and df_w._cmd[df_w._cmd.index("--kv-offload") + 1] == "gtt"
    assert "--suffix" in df_w._cmd and df_w._cmd[df_w._cmd.index("--suffix") + 1] == "auto"
    assert "--iq-repack" in df_w._cmd and df_w._cmd[df_w._cmd.index("--iq-repack") + 1] == "1"
    assert "--prefix-slots" in df_w._cmd and df_w._cmd[df_w._cmd.index("--prefix-slots") + 1] == "4"
    assert "--prefix-cache-dir" in df_w._cmd and df_w._cmd[df_w._cmd.index("--prefix-cache-dir") + 1] == "tmp_kv_cache"
    assert "--dflash" not in uw._cmd and "--dflash-block" not in uw._cmd and "--kv-type" not in uw._cmd and "--kv-offload" not in uw._cmd
    assert "--suffix" not in uw._cmd and "--iq-repack" not in uw._cmd
    assert "--prefix-slots" not in uw._cmd and "--prefix-cache-dir" not in uw._cmd

    for bad_kw in (
        {"dflash_block": 0},
        {"dflash_block": -1},
        {"dflash_block": True},
        {"kv_type": "int4"},
        {"kv_offload": "cpu"},
        {"suffix": "yes"},
        {"iq_repack": "2"},
        {"prefix_slots": 0},
        {"prefix_slots": -1},
        {"prefix_slots": True},
    ):
        try:
            EngineWorker(
                exe="mock_exe", model="m.gguf", ngram="", mtp=0, draft_vocab=0, device="",
                _popen_factory=mock_ul_popen, _skip_path_check=True, **bad_kw,
            )
            raise AssertionError(f"Expected ValueError for {bad_kw}")
        except ValueError:
            pass
    try:
        _validate_worker_paths(os.path.abspath(__file__), os.path.abspath(__file__), "", dflash="no_such_dflash.gguf")
        raise AssertionError("Missing dflash file should fail")
    except FileNotFoundError as e:
        assert "STRATA_HRX_DFLASH" in str(e)

    t_df = _build_timings({
        "prompt_tokens": 50,
        "generated_tokens": 24,
        "ttft_ms": 25.0,
        "decode_ms": 100.0,
        "tps": 240.0,
        "accept_rate": 62.5,
        "dflash_rounds": 4,
        "dflash_mean_accept": 6.0,
        "dflash_accept_rate": 62.5,
        "suffix_hits": 2,
        "prefix_slot": 1,
        "prefix_disk_hit": 1,
        "dflash": {"mean_accept": 6.0, "accept_rate": 62.5},
    })
    assert t_df["dflash_rounds"] == 4 and t_df["dflash_mean_accept"] == 6.0 and t_df["dflash_accept_rate"] == 62.5
    assert t_df["suffix_hits"] == 2 and t_df["prefix_slot"] == 1 and t_df["prefix_disk_hit"] == 1
    assert t_df["dflash"] == {"mean_accept": 6.0, "accept_rate": 62.5}

    old_ps_env = os.environ.get("STRATA_HRX_PREFIX_SLOTS")
    try:
        os.environ["STRATA_HRX_PREFIX_SLOTS"] = "4"
        assert parse_env_positive_int("STRATA_HRX_PREFIX_SLOTS", None) == 4
        for bad_ps_env in ("0", "-2", "abc"):
            os.environ["STRATA_HRX_PREFIX_SLOTS"] = bad_ps_env
            try:
                parse_env_positive_int("STRATA_HRX_PREFIX_SLOTS", None)
                raise AssertionError(f"Expected ValueError for STRATA_HRX_PREFIX_SLOTS={bad_ps_env!r}")
            except ValueError:
                pass
    finally:
        if old_ps_env is None:
            os.environ.pop("STRATA_HRX_PREFIX_SLOTS", None)
        else:
            os.environ["STRATA_HRX_PREFIX_SLOTS"] = old_ps_env

    df_httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(df_w, raw_think=False))
    df_port = df_httpd.server_address[1]
    threading.Thread(target=df_httpd.serve_forever, daemon=True).start()
    try:
        code, txt = http_req(df_port, "GET", "/health")
        dh = json.loads(txt)
        assert code == 200 and dh["dflash_enabled"] is True and dh["dflash_block"] == 16
        assert dh["kv_type"] == "q8_0" and dh["kv_offload"] == "gtt"
        assert dh["suffix"] == "auto" and dh["iq_repack"] == "1"
        assert dh["prefix_slots"] == 4 and dh["prefix_cache_dir"] == "tmp_kv_cache"
    finally:
        df_httpd.shutdown()
        df_httpd.server_close()

    print(
        f"SELF-TEST PASS (v{SERVER_VERSION}): {len(splitter_cases)} splitter cases, {len(muse_cases)} muse cases, ngram auto, "
        "multi-turn LRU cache, crash/respawn/drain, auth/models/400/401/404/413/503 HTTP E2E, "
        "v1.1 arch templates (qwen/gemma/llama3) & offload flags, v1.2 prefill-chunk, v1.3 muse-glimmer, "
        "v0.1.0 alias/auto-unload/api-unload/tools/reasoning_effort/timings/Anthropic, dflash/kv/suffix/iq-repack/prefix-cache"
    )
    return 0


def main():
    try:
        env_max_seq = parse_env_max_seq()
        env_prefill_chunk = parse_env_positive_int("STRATA_HRX_PREFILL_CHUNK", None)
        env_max_body_bytes = parse_env_positive_int("STRATA_HRX_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES)
        env_vram_budget_mb = parse_env_nonneg_int("STRATA_HRX_VRAM_BUDGET_MB", None)
        env_dflash_block = parse_env_positive_int("STRATA_HRX_DFLASH_BLOCK", None)
        env_prefix_slots = parse_env_positive_int("STRATA_HRX_PREFIX_SLOTS", None)
        env_auto_unload = parse_env_nonneg_float("STRATA_HRX_AUTO_UNLOAD", 0.0)
    except ValueError as e:
        print(f"[SERVER] Error: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

    env_offload = os.environ.get("STRATA_HRX_OFFLOAD", "").strip().lower()
    env_kv_type = os.environ.get("STRATA_HRX_KV_TYPE", "").strip().lower()
    env_kv_offload = os.environ.get("STRATA_HRX_KV_OFFLOAD", "").strip().lower()
    env_dflash = os.environ.get("STRATA_HRX_DFLASH", "").strip()
    env_suffix = os.environ.get("STRATA_HRX_SUFFIX", "").strip().lower()
    env_iq_repack = os.environ.get("STRATA_HRX_IQ_REPACK", "").strip().lower()
    env_prefix_cache_dir = os.environ.get("STRATA_HRX_PREFIX_CACHE_DIR", "").strip()
    env_chat_template = os.environ.get("STRATA_HRX_CHAT_TEMPLATE", "auto").strip().lower() or "auto"

    ap = argparse.ArgumentParser(description="OpenAI-compatible server for standalone HRX-Loom engine")
    ap.add_argument("--version", action="store_true", help="Print server version and exit")
    ap.add_argument("--exe", default=resolve_default_exe(), help="Path to strata_hrx_mtp executable (or STRATA_HRX_EXE)")
    ap.add_argument("--model", default=os.environ.get("STRATA_HRX_MODEL", "").strip(), help="Path to GGUF model (or STRATA_HRX_MODEL)")
    ap.add_argument("--alias", default=os.environ.get("STRATA_HRX_ALIAS", "").strip(), help="Public model alias (or STRATA_HRX_ALIAS)")
    ap.add_argument("--ngram", default=os.environ.get("STRATA_HRX_NGRAM", "").strip(), help="Optional path or 'auto' (or STRATA_HRX_NGRAM)")
    ap.add_argument("--device", default=os.environ.get("STRATA_HRX_DEVICE", "").strip(), help="Optional GPU device selector (or STRATA_HRX_DEVICE)")
    ap.add_argument("--max-seq", type=int, default=env_max_seq, help="Maximum sequence length passed to engine (or STRATA_HRX_MAX_SEQ)")
    ap.add_argument("--prefill-chunk", type=int, default=env_prefill_chunk, help="Prefill batch chunk size passed to engine (>= 1, or STRATA_HRX_PREFILL_CHUNK)")
    ap.add_argument("--vram-budget-mb", type=int, default=env_vram_budget_mb, help="VRAM budget in MiB for engine offload (0=auto, or STRATA_HRX_VRAM_BUDGET_MB)")
    ap.add_argument("--offload", choices=VALID_OFFLOAD_MODES, default=env_offload or None, help="Offload mode: auto|gtt|staging|none (or STRATA_HRX_OFFLOAD)")
    ap.add_argument("--kv-type", choices=VALID_KV_TYPES, default=env_kv_type or None, help="KV cache type: f32|f16|q8_0|q4_0 (or STRATA_HRX_KV_TYPE)")
    ap.add_argument("--kv-offload", choices=VALID_KV_OFFLOAD_MODES, default=env_kv_offload or None, help="KV cache placement: auto|vram|gtt (or STRATA_HRX_KV_OFFLOAD)")
    ap.add_argument("--dflash", default=env_dflash, help="Optional DFlash-2 drafter GGUF path (or STRATA_HRX_DFLASH)")
    ap.add_argument("--dflash-block", type=int, default=env_dflash_block, help="Optional DFlash-2 block size (>= 1, or STRATA_HRX_DFLASH_BLOCK)")
    ap.add_argument("--suffix", choices=VALID_AUTO_TOGGLE_MODES, default=env_suffix or None, help="SuffixDrafter mode: auto|0|1 (or STRATA_HRX_SUFFIX)")
    ap.add_argument("--iq-repack", choices=VALID_AUTO_TOGGLE_MODES, default=env_iq_repack or None, help="Lossless RepackR4 mode: auto|0|1 (or STRATA_HRX_IQ_REPACK)")
    ap.add_argument("--prefix-slots", type=int, default=env_prefix_slots, help="KV prefix cache slot count (>= 1, or STRATA_HRX_PREFIX_SLOTS)")
    ap.add_argument("--prefix-cache-dir", default=env_prefix_cache_dir, help="Optional KV prefix cache disk persistence directory (or STRATA_HRX_PREFIX_CACHE_DIR)")
    ap.add_argument("--chat-template", choices=VALID_CHAT_TEMPLATES, default=env_chat_template if env_chat_template in VALID_CHAT_TEMPLATES else "auto", help="Chat template override: auto|qwen|gemma|llama3|muse (or STRATA_HRX_CHAT_TEMPLATE)")
    ap.add_argument("--auto-unload", type=float, default=env_auto_unload, help="Idle seconds before unloading engine (0=disabled, or STRATA_HRX_AUTO_UNLOAD)")
    ap.add_argument("--mtp", type=int, default=3)
    ap.add_argument("--draft-vocab", type=int, default=65536)
    ap.add_argument("--raw-think", action="store_true", help="Do not separate <think>...</think> into reasoning_content")
    ap.add_argument("--no-chat-prefix-cache", action="store_true", help="Disable multi-turn <think> restoration LRU cache")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_HRX_API_KEY", "").strip(), help="Optional Bearer/x-api-key API key for /v1/* (or STRATA_HRX_API_KEY)")
    ap.add_argument("--cors-origin", default=os.environ.get("STRATA_HRX_CORS_ORIGIN", "").strip(), help="Optional Access-Control-Allow-Origin header value (disabled by default, or STRATA_HRX_CORS_ORIGIN)")
    ap.add_argument("--max-body-bytes", type=int, default=env_max_body_bytes, help="Max HTTP request body size in bytes (or STRATA_HRX_MAX_BODY_BYTES)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test without GPU/model/engine and exit")
    args = ap.parse_args()

    if args.version:
        print(f"strata-hrx-loom server {SERVER_VERSION}")
        sys.exit(0)
    if args.self_test:
        sys.exit(_run_self_test())

    if env_offload and env_offload not in VALID_OFFLOAD_MODES and args.offload == env_offload:
        print(f"[SERVER] Error: Invalid STRATA_HRX_OFFLOAD={env_offload!r}", file=sys.stderr, flush=True)
        sys.exit(1)
    if env_kv_type and env_kv_type not in VALID_KV_TYPES and args.kv_type == env_kv_type:
        print(f"[SERVER] Error: Invalid STRATA_HRX_KV_TYPE={env_kv_type!r}", file=sys.stderr, flush=True)
        sys.exit(1)
    if env_kv_offload and env_kv_offload not in VALID_KV_OFFLOAD_MODES and args.kv_offload == env_kv_offload:
        print(f"[SERVER] Error: Invalid STRATA_HRX_KV_OFFLOAD={env_kv_offload!r}", file=sys.stderr, flush=True)
        sys.exit(1)
    if env_suffix and env_suffix not in VALID_AUTO_TOGGLE_MODES and args.suffix == env_suffix:
        print(f"[SERVER] Error: Invalid STRATA_HRX_SUFFIX={env_suffix!r}", file=sys.stderr, flush=True)
        sys.exit(1)
    if env_iq_repack and env_iq_repack not in VALID_AUTO_TOGGLE_MODES and args.iq_repack == env_iq_repack:
        print(f"[SERVER] Error: Invalid STRATA_HRX_IQ_REPACK={env_iq_repack!r}", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.dflash_block is not None and args.dflash_block < 1:
        print(f"[SERVER] Error: --dflash-block must be an integer >= 1, got {args.dflash_block}", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.prefix_slots is not None and args.prefix_slots < 1:
        print(f"[SERVER] Error: --prefix-slots must be an integer >= 1, got {args.prefix_slots}", file=sys.stderr, flush=True)
        sys.exit(1)
    if not math.isfinite(args.auto_unload) or args.auto_unload < 0.0:
        print(f"[SERVER] Error: --auto-unload must be a non-negative number, got {args.auto_unload}", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.prefill_chunk is not None and args.prefill_chunk < 1:
        print(f"[SERVER] Error: --prefill-chunk must be an integer >= 1, got {args.prefill_chunk}", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.vram_budget_mb is not None and args.vram_budget_mb < 0:
        print(f"[SERVER] Error: --vram-budget-mb must be a non-negative integer, got {args.vram_budget_mb}", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.max_seq is not None and args.max_seq <= 0:
        print(f"[SERVER] Error: --max-seq must be a positive integer, got {args.max_seq}", file=sys.stderr, flush=True)
        sys.exit(1)
    if args.max_body_bytes is None or args.max_body_bytes <= 0:
        print(f"[SERVER] Error: --max-body-bytes must be a positive integer, got {args.max_body_bytes}", file=sys.stderr, flush=True)
        sys.exit(1)

    loom_bin_dir = os.environ.get("STRATA_HRX_LOOM_BIN_DIR", "").strip()
    try:
        worker = EngineWorker(
            exe=args.exe,
            model=args.model,
            ngram=args.ngram,
            mtp=args.mtp,
            draft_vocab=args.draft_vocab,
            device=args.device,
            max_seq=args.max_seq,
            prefill_chunk=args.prefill_chunk,
            vram_budget_mb=args.vram_budget_mb,
            offload=args.offload or "",
            dflash=args.dflash,
            dflash_block=args.dflash_block,
            kv_type=args.kv_type or "",
            kv_offload=args.kv_offload or "",
            suffix=args.suffix or "",
            iq_repack=args.iq_repack or "",
            prefix_slots=args.prefix_slots,
            prefix_cache_dir=args.prefix_cache_dir,
            alias=args.alias,
            loom_bin_dir=loom_bin_dir,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[SERVER] Error: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            worker,
            raw_think=args.raw_think,
            api_key=args.api_key,
            max_body_bytes=args.max_body_bytes,
            chat_prefix_cache=not args.no_chat_prefix_cache,
            chat_template=args.chat_template,
            cors_origin=args.cors_origin,
        ),
    )

    idle_stop = threading.Event()
    if args.auto_unload > 0.0:
        def _idle_watcher():
            interval = min(1.0, max(0.05, args.auto_unload / 4.0))
            while not idle_stop.wait(interval):
                worker.try_unload_if_idle(args.auto_unload)
        threading.Thread(target=_idle_watcher, daemon=True).start()

    def shutdown(sig, frame):
        print("\n[SERVER] Shutting down...", flush=True)
        idle_stop.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    resolved_tmpl = resolve_chat_template(worker.arch, args.chat_template)
    print(
        f"[SERVER] v{SERVER_VERSION} listening on http://{args.host}:{args.port} "
        f"(model={worker.model_id}, arch={worker.arch}, chat_template={resolved_tmpl}, "
        f"mtp={args.mtp}, draft_vocab={args.draft_vocab}, max_seq={args.max_seq}, "
        f"prefill_chunk={args.prefill_chunk}, "
        f"vram_budget_mb={args.vram_budget_mb}, offload={args.offload or 'default'}, "
        f"kv_type={args.kv_type or 'default'}, kv_offload={args.kv_offload or 'default'}, "
        f"dflash={args.dflash or 'off'}, dflash_block={args.dflash_block}, "
        f"suffix={args.suffix or 'default'}, iq_repack={args.iq_repack or 'default'}, "
        f"prefix_slots={args.prefix_slots}, prefix_cache_dir={args.prefix_cache_dir or 'off'}, "
        f"auto_unload={args.auto_unload}, "
        f"raw_think={args.raw_think}, chat_prefix_cache={not args.no_chat_prefix_cache}, "
        f"auth={'on' if args.api_key else 'off'})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        idle_stop.set()
        httpd.server_close()
        worker.close()
        print("[SERVER] Clean exit.", flush=True)


if __name__ == "__main__":
    main()
