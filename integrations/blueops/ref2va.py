"""Private, single-job Ref2VA runner. No cloud, publication or arbitrary graphs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

WORKFLOW = Path(__file__).resolve().parents[2] / "workflows/ref2va_vsa_4step_rtx4090.json"
GRAPH_SHA = "188ed06b071a94800320ca4052d3e813fab1f6f0e8abb130ffe23ebdfa133d38"
PROFILE = "ref2va-vsa-4090-5s"
ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
HEX = re.compile(r"^[a-f0-9]{64}$")
MAX_IMAGE = 16 * 1024 * 1024
MAX_VIDEO = 256 * 1024 * 1024
FIELDS = {"schema_version", "job_id", "profile", "reference_sha256", "rights_id", "prompt", "seed"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def graph():
    data = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    if digest(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()) != GRAPH_SHA:
        raise ValueError("Pinned workflow changed; review and repin before use")
    return data


def validate_request(data):
    if not isinstance(data, dict) or set(data) != FIELDS or type(data["schema_version"]) is not int or data["schema_version"] != 1 or data["profile"] != PROFILE:
        raise ValueError("Invalid request schema/profile")
    for field in ("job_id", "rights_id"):
        if not isinstance(data[field], str) or not ID.fullmatch(data[field]):
            raise ValueError("Invalid " + field)
    if not isinstance(data["reference_sha256"], str) or not HEX.fullmatch(data["reference_sha256"]):
        raise ValueError("Invalid reference digest")
    if not isinstance(data["prompt"], str) or not 1 <= len(data["prompt"].strip()) <= 2000:
        raise ValueError("Prompt must contain 1-2000 characters")
    if type(data["seed"]) is not int or not 0 <= data["seed"] <= 9007199254740991:
        raise ValueError("Seed must be a nonnegative JS-safe integer")
    return data


def reference(path, expected):
    if not path.is_file() or path.stat().st_size > MAX_IMAGE:
        raise ValueError("Reference must be a local image <=16 MiB")
    b = path.read_bytes()
    if len(b) > MAX_IMAGE or digest(b) != expected:
        raise ValueError("Reference digest mismatch")
    if b.startswith(b"\x89PNG\r\n\x1a\n"):
        return b, ".png", "image/png"
    if b.startswith(b"\xff\xd8\xff"):
        return b, ".jpg", "image/jpeg"
    raise ValueError("Only PNG/JPEG references are accepted")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Redirects are not allowed")


class Comfy:
    def __init__(self, base="http://127.0.0.1:8188"):
        u = urllib.parse.urlsplit(base)
        if u.scheme != "http" or u.hostname != "127.0.0.1" or u.username or u.password or u.path not in ("", "/") or u.query or u.fragment or u.port is None:
            raise ValueError("ComfyUI must use an explicit loopback HTTP port")
        self.base = f"http://127.0.0.1:{u.port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def call(self, route, body=None, content_type="application/json", max_bytes=16 * 1024 * 1024):
        req = urllib.request.Request(self.base + route, data=body, headers={"Content-Type": content_type})
        with self.opener.open(req, timeout=30) as res:
            raw = res.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError("Response exceeds size limit")
        return raw

    def json(self, route, data=None):
        return json.loads(self.call(route, None if data is None else json.dumps(data).encode()))

    def upload(self, job, b, ext, mime):
        boundary = uuid.uuid4().hex
        name = job + ext
        pre = f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: {mime}\r\n\r\n'.encode()
        post = f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\nfalse\r\n--{boundary}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\nblueops\r\n--{boundary}--\r\n'.encode()
        result = json.loads(self.call("/upload/image", pre + b + post, "multipart/form-data; boundary=" + boundary))
        if result.get("type") != "input" or result.get("subfolder") != "blueops" or result.get("name") != name:
            raise ValueError("Unexpected upload response; no prompt submitted")
        return "blueops/" + name


def preflight(api, template):
    stats = api.json("/system_stats")
    devices = stats.get("devices", [])
    # 24 GB marketed cards may report slightly less in bytes; require >=22 GiB total.
    cuda = [d for d in devices if d.get("type") == "cuda" and d.get("vram_total", 0) >= 22 * 1024**3 and d.get("vram_free", 0) >= 15 * 1024**3]
    if not cuda:
        raise ValueError("Dedicated CUDA GPU with >=22 GiB total and >=15 GiB free required")
    queue = api.json("/queue")
    if queue.get("queue_running") != [] or queue.get("queue_pending") != []:
        raise ValueError("ComfyUI queue is not idle")
    classes = sorted({n["class_type"] for n in template.values()})
    info = api.json("/object_info")
    missing = [n for n in classes if n not in info]
    if missing:
        raise ValueError("Required nodes missing: " + ", ".join(missing))
    for n in template.values():
        for field in ("unet_name", "clip_name", "vae_name", "lora_name", "gate_file"):
            if field not in n["inputs"]:
                continue
            config = info[n["class_type"]].get("input", {})
            entry = config.get("required", {}).get(field) or config.get("optional", {}).get(field)
            choices = entry[0] if isinstance(entry, list) and entry else None
            if not isinstance(choices, list) or n["inputs"][field] not in choices:
                raise ValueError("Checkpoint not advertised: " + field)
    return {"gpu": str(cuda[0].get("name", "CUDA")), "profile": PROFILE, "nodes": len(classes)}


def build_prompt(template, request, image):
    template["6"]["inputs"]["prompt"] = request["prompt"].strip()
    template["8"]["inputs"]["noise_seed"] = request["seed"]
    template["50"]["inputs"]["image"] = image
    out = template["16"]["inputs"]
    out.update({"filename_prefix": "video/blueops/" + request["job_id"], "format": "mp4", "format.codec": "h264", "codec": "h264"})
    return template


def output_record(history, prompt_id, job):
    row = history.get(prompt_id)
    if row is None:
        return None
    status = row.get("status", {})
    if status.get("status_str") != "success" or status.get("completed") is not True:
        raise ValueError("ComfyUI execution failed or incomplete")
    node = row.get("outputs", {}).get("16", {})
    records = []
    for k in ("videos", "gifs", "images"):
        records.extend(node.get(k, []))
    records = [r for r in records if isinstance(r, dict) and r.get("type") == "output" and r.get("subfolder") == "video/blueops" and re.fullmatch(re.escape(job) + r"_\d+_?\.mp4", str(r.get("filename", "")))]
    if len(records) != 1:
        raise ValueError("Expected one job-scoped MP4 from SaveVideo")
    return records[0]


def probe(path):
    obj = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], timeout=30))
    videos = [s for s in obj.get("streams", []) if s.get("codec_type") == "video"]
    audios = [s for s in obj.get("streams", []) if s.get("codec_type") == "audio"]
    if len(videos) != 1 or not audios:
        raise ValueError("Output lacks video/audio")
    v = videos[0]
    n, d = map(int, v["avg_frame_rate"].split("/"))
    duration = float(obj["format"]["duration"])
    if v["width"] != 1344 or v["height"] != 768 or not d or abs(n/d - 24) > .1 or not 5 <= duration <= 5.5:
        raise ValueError("Output does not match benchmark profile")
    return {"width": v["width"], "height": v["height"], "fps": n/d, "duration_s": duration, "audio": True}


def _run_locked(request, image, root, api, timeout=600, clock=time.monotonic, sleep=time.sleep):
    template = graph()
    request = validate_request(request)
    b, ext, mime = reference(image, request["reference_sha256"])
    if not shutil.which("ffprobe"):
        raise ValueError("ffprobe required")
    if not root.is_dir() or shutil.disk_usage(root).free < 2 * 1024**3:
        raise ValueError("Private output root must exist with >=2 GiB free")
    if os.name == "posix" and root.stat().st_mode & 0o077:
        raise ValueError("Output root must be private (chmod 700)")
    job = request["job_id"]
    folder = root / job
    folder.mkdir(mode=0o700)  # atomic duplicate guard; never automatically retry
    manifest = {"schema_version": 1, "job_id": job, "profile": PROFILE, "reference_sha256": request["reference_sha256"], "rights_id": request["rights_id"], "seed": request["seed"], "graph_sha256": GRAPH_SHA, "status": "preflight", "publication": "disabled"}
    def save():
        temp = folder / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temp.replace(folder / "manifest.json")
    save()
    start = clock()
    try:
        manifest["worker"] = preflight(api, template)
        uploaded = api.upload(job, b, ext, mime)
        manifest["status"] = "submitting"
        manifest["submission_attempted"] = True
        save()
        response = api.json("/prompt", {"prompt": build_prompt(template, request, uploaded), "client_id": str(uuid.uuid4())})
        prompt_id = response.get("prompt_id")
        if not isinstance(prompt_id, str) or not re.fullmatch(r"[0-9a-fA-F-]{36}", prompt_id) or response.get("node_errors"):
            raise ValueError("Prompt rejected or unexpected ID")
        manifest.update(status="queued", prompt_id=prompt_id)
        save()
        while clock() - start < timeout:
            record = output_record(api.json("/history/" + prompt_id), prompt_id, job)
            if record:
                break
            sleep(2)
        else:
            raise TimeoutError("Timed out; inspect ComfyUI history before any new job")
        q = urllib.parse.urlencode({k: record[k] for k in ("filename", "subfolder", "type")})
        video = api.call("/view?" + q, max_bytes=MAX_VIDEO)
        if len(video) < 12 or video[4:8] != b"ftyp":
            raise ValueError("Invalid MP4 container")
        path = folder / "candidate.mp4"
        path.write_bytes(video)
        metadata = probe(path)
        manifest.update(status="review_required", wall_seconds=round(clock()-start, 2), artifact="candidate.mp4", artifact_sha256=digest(video), media=metadata)
        save()
    except BaseException as exc:
        manifest.update(status="blocked_or_unknown", failure_type=type(exc).__name__, wall_seconds=round(clock()-start, 2))
        save()
        raise
    return manifest


def run(request, image, root, api, timeout=600, clock=time.monotonic, sleep=time.sleep):
    validate_request(request)
    if not root.is_dir() or (os.name == "posix" and root.stat().st_mode & 0o077):
        raise ValueError("Private output root required")
    lock = root / ".worker.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(request["job_id"] + "\n")
    try:
        return _run_locked(request, image, root, api, timeout, clock, sleep)
    finally:
        # An ambiguous submission requires a human to reconcile server history.
        manifest_path = root / request["job_id"] / "manifest.json"
        state = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if not (state.get("submission_attempted") and state.get("status") != "review_required"):
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "doctor", "run"])
    parser.add_argument("--request", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--comfy", default="http://127.0.0.1:8188")
    parser.add_argument("--rights-reviewed", action="store_true")
    parser.add_argument("--weights-reviewed", action="store_true")
    args = parser.parse_args()
    graph()
    if args.action == "doctor":
        result = preflight(Comfy(args.comfy), graph())
    else:
        if not args.request or not args.reference:
            parser.error("--request and --reference required")
        data = validate_request(json.loads(args.request.read_text(encoding="utf-8")))
        reference(args.reference, data["reference_sha256"])
        if args.action == "validate":
            result = {"status": "validated_offline", "job_id": data["job_id"], "profile": PROFILE, "publication": "disabled"}
        else:
            if not args.rights_reviewed or not args.weights_reviewed or not args.output_root:
                parser.error("run requires private --output-root, --rights-reviewed and --weights-reviewed")
            result = run(data, args.reference, args.output_root, Comfy(args.comfy))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        print("BLOCKED:", type(ex).__name__, str(ex)[:200], file=sys.stderr)
        sys.exit(1)
