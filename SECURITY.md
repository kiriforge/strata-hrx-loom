# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

If you discover a security issue (for example, in HTTP request parsing, authentication, GGUF bounds checking, or JSON-lines IPC), please **do not** open a public issue with exploit details.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability" on the repository's Security tab). Include:
- Affected version and component (`strata_hrx_mtp`, `server.py`, `verify_gate.py`, or `kernels/*.loom`)
- Minimal reproduction steps (without personal paths or secrets)
- Expected impact

## Hardening Defaults

When running [`server.py`](server.py):
- It binds to `127.0.0.1` by default. If you intentionally expose it on a LAN interface, always enable `--api-key` (or `STRATA_HRX_API_KEY`).
- Request body size is capped at 16 MiB by default (`--max-body-bytes` / `STRATA_HRX_MAX_BODY_BYTES`), returning HTTP `413` on overflow without buffering the payload.
- `--max-seq` and GGUF tensor bounds are validated with overflow-safe checks prior to buffer allocation and reads.
