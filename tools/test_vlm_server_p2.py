"""Offline unit tests for p15 P2 hardening in tools/strata_vlm_server.py."""
import http.client
import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import strata_vlm_server as vlm


class DummyBackend:
    def __init__(self):
        self.model = "dummy.gguf"
        self.mmproj = "dummy-mmproj.gguf"
        self.loaded = True
        self.lock = threading.Lock()

    def is_ready(self):
        return True

    def generate(self, *args, **kwargs):
        return {"text": "ok", "prompt_tokens": 1, "completion_tokens": 1}


def main():
    # 1. MAX_IMAGES_PER_REQUEST (>8 images rejected)
    urls = ["data:image/png;base64,AA==" for _ in range(vlm.MAX_IMAGES_PER_REQUEST + 1)]
    content = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
    try:
        vlm.resolve_image_urls(urls, allow_remote_images=False, allow_local_dirs=None)
        raise AssertionError("Expected ValueError for >MAX_IMAGES_PER_REQUEST")
    except ValueError as e:
        assert "Too many images" in str(e), f"Unexpected error: {e}"

    # 2. HTTP 400 / 413 responses on invalid JSON, invalid params, and oversized body
    srv = vlm.build_server(DummyBackend(), host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 2a. Invalid JSON -> 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=b"{bad json", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400, f"Expected 400 for bad JSON, got {resp.status}"
        conn.close()

        # 2b. Oversized Content-Length (> MAX_BODY_BYTES) -> 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(vlm.MAX_BODY_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 413, f"Expected 413 for oversized body, got {resp.status}"
        conn.close()

        # 2c. Invalid generation parameter (non-numeric temperature) -> 400
        bad_payload = json.dumps({
            "model": "dummy",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": "not-a-number",
        }).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=bad_payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400, f"Expected 400 for invalid temperature, got {resp.status}"
        conn.close()

        # 2d. Too many images over HTTP -> 400
        too_many_payload = json.dumps({
            "model": "dummy",
            "messages": [{"role": "user", "content": content}],
        }).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=too_many_payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400, f"Expected 400 for >MAX_IMAGES_PER_REQUEST, got {resp.status}"
        conn.close()

        # 2e. /v1/completions invalid generation parameter -> 400
        bad_cmpl_payload = json.dumps({
            "model": "dummy",
            "prompt": "hi",
            "temperature": "not-a-number",
        }).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/completions", body=bad_cmpl_payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400, f"Expected 400 for invalid /v1/completions temperature, got {resp.status}"
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

    print("VLM SERVER P2 TESTS PASS (6/6)")


if __name__ == "__main__":
    main()
