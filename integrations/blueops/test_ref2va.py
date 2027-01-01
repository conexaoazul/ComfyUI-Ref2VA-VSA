import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

import ref2va as r

IMG = b"\x89PNG\r\n\x1a\nsynthetic-fixture"
MP4 = b"\x00\x00\x00\x18ftypisomfixture"
PID = str(uuid.uuid4())
REQ = {"schema_version": 1, "job_id": "qa-001", "profile": r.PROFILE,
       "reference_sha256": hashlib.sha256(IMG).hexdigest(), "rights_id": "synthetic-qa",
       "prompt": "Original fictional mascot waves, without music.", "seed": 42}


class FakeComfy:
    def __init__(self):
        self.post_count = 0
        self.busy = False
        self.reject = False

    def json(self, route, data=None):
        if route == "/system_stats":
            return {"devices": [{"type": "cuda", "name": "fake CUDA", "vram_total": 24*1024**3, "vram_free": 20*1024**3}]}
        if route == "/queue":
            return {"queue_running": [1] if self.busy else [], "queue_pending": []}
        if route == "/object_info":
            d = {}
            for n in r.graph().values():
                entry = d.setdefault(n["class_type"], {"input": {"required": {}}})
                for k, v in n["inputs"].items():
                    if k in {"unet_name", "clip_name", "vae_name", "lora_name", "gate_file"}:
                        entry["input"]["required"].setdefault(k, [[]])[0].append(v)
            return d
        if route == "/prompt":
            self.post_count += 1
            self.submitted = data
            if self.reject:
                raise TimeoutError("ambiguous prompt submission")
            return {"prompt_id": PID, "node_errors": {}}
        if route == "/history/" + PID:
            return {PID: {"status": {"status_str": "success", "completed": True},
                          "outputs": {"16": {"images": [{"type": "output", "subfolder": "video/blueops", "filename": REQ["job_id"] + "_00001_.mp4"}]}}}}
        raise AssertionError(route)

    def upload(self, job, b, ext, mime):
        assert b == IMG
        return "blueops/" + job + ext

    def call(self, route, **kw):
        assert route.startswith("/view?")
        return MP4


class TestRef2VA(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.img = self.root / "test.png"
        self.img.write_bytes(IMG)
        self.api = FakeComfy()

    def tearDown(self):
        self.tmp.cleanup()

    def test_schema_strict(self):
        for bad in ({"seed": True}, {"job_id": "../escape"}, {"prompt": ""}, {"reference_sha256": "x"}, {"extra": True}, {"schema_version": True}, {"profile": "anything"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                r.validate_request({**REQ, **bad})

    def test_digest(self):
        with self.assertRaises(ValueError):
            r.reference(self.img, "0"*64)

    def test_loopback_only(self):
        for url in ("https://example.com:8188", "http://localhost:8188", "http://127.0.0.1:8188/path", "http://user@127.0.0.1:8188"):
            with self.assertRaises(ValueError):
                r.Comfy(url)

    def test_graph_pin_and_fixed_profile(self):
        g = r.build_prompt(r.graph(), REQ, "blueops/qa-001.png")
        self.assertEqual(g["6"]["inputs"]["width"], 1344)
        self.assertEqual(g["6"]["inputs"]["length"], 124)
        self.assertEqual(g["10"]["inputs"]["steps"], 4)
        self.assertEqual(g["8"]["inputs"]["noise_seed"], 42)
        self.assertEqual(g["16"]["inputs"]["filename_prefix"], "video/blueops/qa-001")

    def test_busy_blocks_submission(self):
        self.api.busy = True
        with self.assertRaises(ValueError):
            r.run(REQ, self.img, self.root, self.api)
        self.assertEqual(self.api.post_count, 0)

    def test_no_cuda_blocks(self):
        with patch.object(self.api, "json", return_value={"devices": []}), self.assertRaises(ValueError):
            r.preflight(self.api, r.graph())

    def test_candidate_and_duplicate_guard(self):
        with patch.object(r, "probe", return_value={"width": 1344, "height": 768, "duration_s": 5.16, "fps": 24, "audio": True}):
            manifest = r.run(REQ, self.img, self.root, self.api)
        self.assertEqual(manifest["status"], "review_required")
        self.assertEqual(manifest["publication"], "disabled")
        self.assertEqual(manifest["artifact_sha256"], hashlib.sha256(MP4).hexdigest())
        self.assertEqual(self.api.post_count, 1)
        with self.assertRaises(FileExistsError):
            r.run(REQ, self.img, self.root, self.api)
        self.assertEqual(self.api.post_count, 1)

    def test_ambiguous_submit_not_retried(self):
        self.api.reject = True
        with self.assertRaises(TimeoutError):
            r.run(REQ, self.img, self.root, self.api)
        self.assertEqual(json.loads((self.root/REQ["job_id"]/"manifest.json").read_text())["status"], "blocked_or_unknown")
        with self.assertRaises(FileExistsError):
            r.run(REQ, self.img, self.root, self.api)
        self.assertEqual(self.api.post_count, 1)

    def test_reject_cross_job_output(self):
        h = self.api.json("/history/" + PID)
        h[PID]["outputs"]["16"]["images"][0]["filename"] = "other_00001_.mp4"
        with self.assertRaises(ValueError):
            r.output_record(h, PID, REQ["job_id"])

    def test_failed_history(self):
        h = self.api.json("/history/" + PID)
        h[PID]["status"]["status_str"] = "error"
        with self.assertRaises(ValueError):
            r.output_record(h, PID, REQ["job_id"])


if __name__ == "__main__":
    unittest.main()
