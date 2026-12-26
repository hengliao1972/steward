# Point-guided segmentation on Ascend

Steward can locate one visible object in a camera frame using a short English description. A local Qwen model supplies a point and box, SAM 3 segments the original RGB image, and Qwen reviews the foreground and its surrounding crop. Rejected regions can guide a new search on the same frame. The service has no robot control interface.

## Launch on the inference host

Prepare the [Ascend environment](README.md#dependencies-and-installation), a [compatible SAM 3 installation](dependencies/README.md) with the interactive decoder and a local checkpoint. Start a separate `Qwen2.5-VL-7B-Instruct` service on loopback. Its `GET /health` must return `ready: true` and the model name in `model`. Its `POST /identify` takes JSON fields `image` (base64 PNG) and `question` and returns `model`, `answer` and numeric `seconds`.

Set `CARD` to a physical NPU index and `SAM3_CKPT` to the checkpoint filename. Use an installed `steward_npu` or put this directory's `src` on `PYTHONPATH`.

```sh
ASCEND_RT_VISIBLE_DEVICES="$CARD" python -m steward_npu.perception.point_service \
  --device "$CARD" --ckpt "$SAM3_CKPT" --port 36998 --vlm-port 36997
```

The process requires exactly one visible device and uses logical device 0. The default SAM memory fraction is 0.48. Set `--memory-fraction` in (0, 1] to change it. Each process owns a predictor and caches the latest frame's features. Bindings and VLM requests use only `127.0.0.1`. Keep both services on a trusted host.

## Request and result

For a [Steward Ego tool call](../experiments/agentic/TOOLS.md), start the robot server with `STEWARD_POINT_SAM_PORT` set to this service's port. A new harness sees `ego_locate` through `GET /ego/control`. The robot sends only the target and the current camera's color image to this service. It checks the returned image hash and uses its local depth and calibration to measure the selected foreground.

`GET /health` checks Qwen readiness and reports `ok`, `ready`, `model`, `device` and `busy`. Send `POST /locate` with `Content-Type: application/json`, a single `Content-Length` of at most 18 MiB and exactly two fields.

| Field | Value |
| --- | --- |
| `target` | English description matching `[A-Za-z0-9][A-Za-z0-9 '-]{0,94}`, such as `left yogurt container` |
| `image` | Base64-encoded single RGB PNG with each side at most 2048 pixels |

On success, HTTP 200 includes `ok: true`, `target`, `model`, `width`, `height`, `rgb_sha256` over the original RGB bytes in row order and `mask` as a base64 grayscale PNG. Pixel value 1 denotes the candidate and 0 denotes background. Match the dimensions and hash against the captured frame before using the mask.

| `review` | Interpretation |
| --- | --- |
| `confirmed` | Both reviews answered yes. |
| `mixed` | Only one review answered yes. The candidate passed stricter geometric and score checks. |
| `relative` | Two negative reviews led to a comparison. The same candidate won in both left/right orders and passed the stricter checks. |
| `abstain` | The mask is empty. Read `reason` for the cause. |

`point_xy` is the positive seed on the source grid. `box_xyxy` is the VLM box with exclusive right and bottom edges. `quality` is a SAM mask score. These three fields and the one-based `accepted_round` are null on abstention. Treat `mixed` and `relative` as tentative and verify the object before acting. Even `confirmed` can identify the wrong object.

`rounds` counts search attempts, including a search stopped before decoding. `vlm_calls`, `sam_calls` and `seconds` describe the work performed. The service starts at most 13 VLM requests and three SAM decodes and checks an 18-second budget before each step. A failed initial decode counts toward the limit. Qwen inference has an eight-second socket timeout.

## Busy responses and traces

A concurrent request gets HTTP 429. A 32-second wait for the inference worker returns HTTP 504 on timeout. An outstanding job keeps the device busy until it finishes. Check `/health` before retrying. Correct invalid requests on HTTP 400 or 413. Check the Qwen process on HTTP 502 or 503 and inspect local logs for HTTP 500. Service errors carry `ok: false` and `error`.

By default the service does not write images. With `--trace-dir`, each request has a generated `trace_id` subdirectory containing the source image, candidate masks, feedback images, final mask and `evidence.json` with model replies and decisions. A failed job may leave partial files. Restrict access and arrange retention before enabling tracing. Responses omit raw model replies and server paths.

Run the CPU checks from the repository root with `steward/npu/src` on `PYTHONPATH`.

```sh
python -m unittest discover -s steward/npu/tests -p test_point_service.py -v
```
