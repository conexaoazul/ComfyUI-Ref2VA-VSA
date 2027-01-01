# Ref2VA private worker — integration candidate

A minimal integration for a dedicated GPU lab. The upstream workflow and
custom nodes are unchanged. The worker uses the checked-in API-format graph,
Python standard library and ffprobe. It does not install models, start
ComfyUI, serve an internet endpoint, publish media, or call paid APIs.

## Capacity and review gates

* Use a dedicated NVIDIA 24 GB-class GPU host with current compatible
  ComfyUI, CUDA/PyTorch and comfy-kitchen. Verify actual CUDA kernel support
  and pin ComfyUI and every model SHA before installation. Consult upstream
  README for the six checkpoints. Review each model's separate usage terms;
  the code's Apache-2.0 license does not establish weight usage rights.
* Operator must verify free disk (weights + runtime + workspace), available
  RAM, and isolated private input/output folders, including Windows ACLs.
  This runner checks runtime GPU memory, queue, nodes, advertised checkpoints
  and output-root free space; it cannot certify installation capacity or licenses.
* Use only authorized images, with documented rights/consent and storage
  retention. Do not serve the ComfyUI port publicly: start on loopback with
  metadata disabled and use an isolated account; restrict OS network access
  and keep only the dedicated worker's ComfyUI queue.
* The runtime profile is 1344x768, 124 frames, 24 fps, four steps as in the
  upstream benchmark. Portrait and alternate hardware profiles require
  separate measured QA; there is no claim of production latency.
* Run the offline tests, then doctor, then exactly one synthetic canary.
  Human review is required for identity, quality, dialogue, and audio.
  No auto-approval, posting or delivery. No production status is inferred
  from the mock tests or upstream benchmarks.

## Contract

The n8n manual-only import JSON constructs a request envelope; its output
contains `request` (copy only this object to the private worker) and
`dispatch: disabled`. It is deliberately not a live webhook or a remote
execution connector. The asset is transferred separately by a trusted operator;
the runner checks its SHA-256. The approval/rights ID is a reference to
operator-verified records, not an automatic rights check.

1. Save a request JSON with these exact fields:
   `schema_version: 1`, `job_id` and `rights_id` (1–64 alphanumeric,
   hyphen/underscore), `profile: ref2va-vsa-4090-5s`,
   `reference_sha256` (lowercase hex), `prompt` (1–2000 characters),
   `seed` (nonnegative JS-safe integer).
2. Run from repo root:
   ```sh
   python3 integrations/blueops/ref2va.py validate --request job.json --reference ref.png
   python3 integrations/blueops/ref2va.py doctor
   mkdir -m 700 -p ./private-results
   python3 integrations/blueops/ref2va.py run --request job.json --reference ref.png \
     --output-root ./private-results --rights-reviewed --weights-reviewed
   ```
3. A unique job directory is created atomically. A worker lock serializes
   submissions for that root. Watch `manifest.json`: preflight, submitting,
   queued, review_required, blocked_or_unknown. One submission maximum per
   job ID. A timeout or ambiguous response is never retried automatically.
   On ambiguity the lock is retained: reconcile the queue and job history in
   ComfyUI, then remove the lock only after verifying no job is running.
   Do not delete job dirs to retry blindly. Use a new job ID for an approved run.
4. Only one job-scoped output MP4 is accepted. ffprobe verifies resolution,
   fps, duration and audio stream. The resulting private candidate and
   manifest (including hash, elapsed time and IDs) are for human QA.
   No automatic transfer to a media library or Gateway is implemented;
   an authenticated private queue or adapter and immutable media ACL
   are required before connecting an orchestrator to a live GPU worker.

## Test

```sh
cd integrations/blueops
python3 -m unittest -v
```

Tests use synthetic mock ComfyUI responses; no GPU or paid inference.
A separately generated synthetic color video with silent audio may be used to
exercise ffprobe. Production requires the actual CUDA/ComfyUI end-to-end smoke.

## Rollback

Do not merge/activate until QA. Stop the dedicated worker after reconciling any
running prompt; revert the integration commit/branch and retain evidence
privately according to policy. Do not cancel other queue jobs, change shared
ComfyUI, or delete models as part of rollback.
