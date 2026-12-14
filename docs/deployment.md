# Deployment and checkpoint cache

## Deployment

Runpod can build from a connected GitHub repository automatically after a push. Images target `linux/amd64`, because the pinned Triton version does not provide a compatible arm64 wheel.

**Manual action after each push:** Open the endpoint's build history in Runpod. Confirm that the build for the pushed commit is marked `Completed` and the endpoint uses that image before running jobs.

## Model output storage

The worker uploads each trained LoRA to the exact bucket and key the app reads, then confirms the stored object's size before reporting success. A missing or wrong-size object fails the job. If the credentials cannot read the object, the worker logs that verification was unavailable and keeps the result.

The storage endpoint (`endpointUrl` in the job's bucket settings, or `BUCKET_ENDPOINT_URL`) is the account URL, optionally followed by one path segment naming the public bucket. The worker always connects to the account URL with path-style addressing and names the bucket explicitly:

| Output | Bucket | Key |
| --- | --- | --- |
| Public, endpoint names a bucket | That bucket | `lora/<id>.safetensors` |
| Public, endpoint names no bucket | `lora` | `<id>.safetensors` |
| Private (`private_output`) | `R2_PRIVATE_BUCKET` | `private-v1/lora/<id>.safetensors` |

Without storage credentials the job fails, so the caller sees a failure instead of a model path nothing can read. `ALLOW_LOCAL_LORA_UPLOAD=1` restores the local copy for local development only.

## Checkpoint format and cache

Base checkpoints must use safetensors. Pickle/ZIP checkpoints and model URLs with `.ckpt`, `.pt`, `.pth`, or `.bin` suffixes are rejected before dataset preparation or training. Header inspection never invokes a pickle loader. Full tensor validation remains the safetensors reader's responsibility. A recognized header is not a trusted publisher signature or a full-file integrity check.

Model and dataset downloads use a bounded public-network transport with generated local filenames. Failed streams are removed. HTTP failures stop preparation. Every redirect is independently validated, and connections use vetted numeric addresses while HTTPS verifies the original hostname. Ambient proxies, netrc credentials, cookies and authorization headers are not used. See the download and dataset policy for limits and compatibility.

Every path passed to the training loader ends in the exact lowercase suffix `.safetensors`. Valid extensionless, uppercase-suffix and `.sft` downloads are renamed locally before cache publication. This also applies when no network volume exists or a volume write fails, so the fallback cannot select a pickle loader merely because the download lacks a suffix.

Each job deletes its local files when it ends, whether it succeeds or fails. This covers the model download (including one rejected by the format check, or used directly because the network volume was missing, full or failed to publish the cache), the downloaded training archive and its extracted folder, and the `./training` workspace with the copied images and outputs. Checkpoints are several gigabytes and warm workers run many jobs, so a retained copy would eventually fill the container disk. The archive, its extracted folder and the workspace hold the user's private images, so they must not outlive the job. Cleanup only removes entries directly inside the job's local download folder and the workspace, never the shared volume cache. A cleanup error is logged with stage `job_files_cleanup` or `training_cleanup` and does not change the job result.

Cache filenames use `checkpoint-v2-<SHA-256 of the full source URL>.safetensors`. The original hostname, path and query are not written into the filename or logged. Different hosts, paths and query variants do not share a basename cache. Stable source URLs retain stable cache keys. Changing signed URL parameters creates a different key. URL identity does not authenticate the downloaded bytes or detect a changed model at the same URL.

Legacy basename and extensionless caches are ignored and left intact. They are not copied into the `checkpoint-v2-` namespace because their provenance cannot be established. Cache reads reject symlinks and validate size, header and loader suffix. Publication stages and validates a copy before atomic replacement. A failed write preserves the previous cache and uses the validated local download. These controls do not defend against a party with arbitrary concurrent write access to the volume. Keep volume writers restricted.

## Python and GPU runtime

The worker uses Python 3.11 in `/opt/venv`, PyTorch 2.15.0, torchvision 0.29.2, Pillow 13.0.0, Triton 3.9.0, bitsandbytes 0.50.2, filelock 4.2.10, SymPy 1.14.0 and NumPy 1.25.2. `builder/requirements.txt` is authoritative for the full pin set.

The NVIDIA base is CUDA 13.2.1 on Ubuntu 22.04, pinned by manifest digest. PyTorch's wheels supply CUDA 13.2.2 libraries. xformers 0.0.35 uses the explicit SHA-256-pinned CUDA 13.0 wheel from the official PyTorch index, not PyPI's CUDA 12.8 wheel. Its stable PyTorch ABI supports 2.10 and later. bitsandbytes includes its CUDA 13.2 backend. Do not mix the default CUDA 12 xformers binary into this image.

Workers need hosts with a CUDA 13.2-capable NVIDIA driver and GPU compute capability 7.5 or later. Set the endpoint's minimum CUDA version accordingly. Workers placed on hosts with older drivers cannot start the image, and jobs wait in the queue.

The headless training path does not require Tk. The venv PATH applies to pip, python3, accelerate, tokenizer caching and training subprocesses.

### Build-time checks

The build checks the interpreter, runs `pip check`, and executes CPU compatibility checks against the actual pinned training code. These cover the SDXL entry point, CLI contract, supported image formats and modes, resizing and cropping, gradient checkpointing, attention, tiny CLIP/VAE forward and backward passes, SDXL checkpoint conversion, conditioning gradients, the learning-rate scheduler, LoRA optimization and safetensors output. The build also runs `python3 /checks/worker_compatibility.py` after copying the handler. This checks offline tokenizer IDs, the real SDK's synthetic request and validation path, and handler registration and input refusal without provider connections. A failure in any of these stops the build before a worker uses the image.

These are synthetic component checks, not a full SDXL training run or an output-quality guarantee. GPU checks are skipped on CPU. After deploying a change to the runtime, framework or training pins, run one small training job and confirm that it ran on the GPU with finite loss, completed and uploaded its LoRA.

### Native GPU check

The image contains a native GPU check that can run on any machine with a CUDA 13.2-capable NVIDIA driver, for example to diagnose a failed training job:

```bash
docker run --rm --gpus all <image> \
  python3 /checks/runtime_compatibility.py --sd-scripts-root /sd-scripts --require-cuda
```

It checks the torch CUDA version and compute capability, and runs xformers attention and backpropagation plus a two-step AdamW8bit update. A run that reports the GPU test as skipped did not test the GPU.

Sources: [PyTorch package metadata](https://pypi.org/pypi/torch/2.15.0/json), [xformers stable ABI](https://github.com/facebookresearch/xformers/releases/tag/v0.0.34), [bitsandbytes installation](https://huggingface.co/docs/bitsandbytes/v0.50.2/en/installation), [Pillow 13 changes](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html).

## Training framework

The worker pairs Transformers 5.17.0 with Diffusers 0.38.0, huggingface-hub 1.5.0, tokenizers 0.23.1, safetensors 0.8.0 and regex 2025.10.22. Both training-source pins select `6afdac3dc5ddc37f684af8a5c1c79d39995e61bb`. This fork preserves the CLIP checkpoint hierarchy and supports explicit text-encoder target selection. The handler supplies `--network_args text_encoder_mlp_only=true` to preserve the MLP-only targets selected by the older Transformers 4.44 SDPA classes. Changing the packages without both pins or removing that argument is not a compatible upgrade.

The build checks the explicit adapter inventory (88 MLP adapters across both full-size SDXL text encoders). Synthetic regression tests check the actual handler command and pin agreement. A CPU test cannot validate GPU kernels or full-model quality, so verify both supported precision modes with real training jobs after changing these packages or pins.

## Download and dataset policy

HTTP and HTTPS URLs on ports 80 and 443 are supported. URL credentials, fragments, scoped IPs, overlong hostnames, nonpublic DNS answers and IPv6 transition addresses are rejected. Every DNS answer must be public. Connections use a vetted numeric address without a second lookup. HTTPS keeps certificate validation, SNI and the original Host header, including signed storage URLs. Redirects are capped at five, and HTTPS cannot redirect to HTTP. No provider authorization or cookies are forwarded. This policy restricts network destinations, not publisher trust or model provenance.

Model downloads are capped at 16 GiB. Dataset ZIP downloads are capped at 1 GiB. Both have a 30-minute deadline spanning redirects and body transfer, with bounded name resolution, connection and read waits. Encoded HTTP bodies, partial HTTP responses, oversized declared or streamed bodies and truncated Content-Length responses are rejected. Failure diagnostics retain a fixed error type and available HTTP status, without URLs or signed queries. Name-resolution failures use a different error type from destination-policy rejections.

ZIP extraction accepts stored/deflated archives, at most 1,000 entries, a 4 MiB central directory, 32 MiB per member and 1 GiB total declared expansion. Actual copied bytes are bounded too. Extraction checks a two-minute deadline between bounded reads. Multipart/ZIP64, encrypted entries, traversal paths, absolute paths, backslashes, drive/alternate-stream syntax, links and special files are rejected. Supported raster files and `.txt` captions are flattened into a fresh private directory. Duplicate flattened names, including case-only differences, fail instead of overwriting another image or caption. `__MACOSX` metadata is skipped. Unsupported file extensions are not extracted. Partial extraction is removed on failure, and successful archive/extraction paths retain the handler's end-of-job cleanup.

These limits support ordinary image/caption datasets, including 50 images of 10 MiB each with their captions. Callers using larger datasets or nonstandard archives must establish compatibility before adopting the worker.

## Testing

Run synthetic worker regression checks with Python 3.11 or later: `python3 -B -m unittest discover -s tests`. These tests do not download models or run GPU training. No lint or formatter command is declared by this repository. Also run `bash -n builder/setup.sh` and `git diff --check`.

The checkpoint decoder failure test injects `RecursionError` rather than relying on an interpreter-specific JSON nesting threshold, so the suite behaves the same across Python versions.
