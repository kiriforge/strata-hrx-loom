# Strata HRX-Loom OpenAI-Compatible Multimodal HTTP Server

`tools/strata_vlm_server.py` wraps a resident `strata_hrx_mtp --serve-stdio` process using only the Python standard library, keeping the LLM resident in VRAM while streaming Vision (`mmproj`) layers and caching image embeddings in host RAM.

## Quick Start (Windows PowerShell)
```powershell
python tools\strata_vlm_server.py `
  --exe .\build\Release\strata_hrx_mtp.exe `
  --model <path-to>/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf `
  --mmproj <path-to>/mmproj-Qwen2.5-VL-7B-f16.gguf `
  --image-max-pixels 589824 `
  --kv-type q8_0 `
  --host 127.0.0.1 `
  --port 8080
```

## Endpoints
- `GET /health` — Backend status, GGUF `arch`, `model`, and active `chat_format` (always unauthenticated).
- `GET /v1/models` & `GET /v1/models/<id>` — OpenAI model metadata.
- `POST /v1/chat/completions` — Text & OpenAI multimodal `content: [{"type":"text",...}, {"type":"image_url","image_url":{"url":...}}]` (supports `stream: false|true`).
- `POST /v1/completions` — Legacy OpenAI text completions (`stream: false|true`).

## Key Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--chat-format` | `auto` | `auto\|chatml\|gemma\|mistral\|llama3\|generic` (`auto` infers from GGUF `arch` and sets native stop tokens). |
| `--image-max-pixels` | `0` | Max pixel budget for aspect-ratio-preserving dynamic resolution (`0` = fixed ViT resolution). |
| `--api-key` | `""` | Require `Authorization: Bearer <key>` on `/v1/*` endpoints. |
| `--allow-remote-images` | off | Fetch `http://` / `https://` `image_url` entries (up to 20 MB) into base64 data URIs. |
| `--kv-type` | `f16` | KV cache precision (`f16` or `q8_0`). |

## Supported Image Inputs
- Local file paths & `file://` URIs (Windows `file:///<drive>:/...`, POSIX `file:///...`, `%XX` UTF-8 percent-encoding)
- Base64 data URIs (`data:image/png;base64,...`, `data:image/jpeg;base64,...`, `data:image/bmp;base64,...`)
- Remote `http(s)://` URLs (when `--allow-remote-images` is enabled)
- Formats: Baseline JPEG (with EXIF Orientation 1–8 auto-rotation), 8-bit & 16-bit PNG, 24/32-bit BMP, PPM P6.
