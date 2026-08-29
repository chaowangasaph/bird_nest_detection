# Bird Nest Detection

A web application built on NVIDIA's [LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) vision-language model that detects bird nests built from twigs in transmission tower images.

It loads the model once, then serves two interfaces:

- A **Flask web UI** (`/`) for uploading an image and viewing bounding-box results.
- A **REST API** (`/detect`) that returns detection coordinates as JSON, for programmatic use.

![Bird nest detection result](examples/1.jpg)

## Features

- Detect "铁塔中用树枝搭成的鸟巢" (bird nests made of twigs in towers) via a fixed grounding prompt.
- Automatic image downscaling to limit visual tokens (`~896x896`, ~1024 tokens).
- Confidence scores drawn on each bounding box.
- Box coordinates normalized back to original image resolution.
- Runs on GPU (CUDA) or CPU.

## Requirements

- Python >= 3.8
- CUDA & cuDNN recommended for GPU inference (CPU works but is slow)
- The `nvidia/LocateAnything-3B` model is downloaded from Hugging Face on first run (~3 GB)

Install dependencies:

```bash
pip install -r requirements.txt
```

> If you are in mainland China, the app already sets `HF_ENDPOINT=https://hf-mirror.com` to accelerate model downloads.

## Quick Start

```bash
python app.py
```

Then open http://localhost:52772 (or the `PORT` environment variable if set) in your browser.

### Model Status

- `GET /model_status` — returns `{"loaded": bool, "device": str, "device_name": str}`.

### Upload detection

- `GET/POST /process_image` — multipart form with an `image` field. Returns the annotated image (base64 JPEG), detected boxes, and the model's textual output.

### API detection

- `GET /detect?local_path=/path/to/image.jpg` or `GET /detect?image_url=https://.../image.jpg` — returns:

```json
{
  "detections": [
    {"x": 0, "y": 0, "w": 100, "h": 80, "score": 0.95}
  ]
}
```

Coordinates are in the original image's pixel space.

## Project Structure

```
.
├── app.py                     # Flask application
├── locateanything_worker.py   # LocateAnything inference worker
├── requirements.txt
├── templates/
│   └── index.html             # Web UI
├── examples/                  # Sample test images
├── LICENSE                    # Apache 2.0 (code)
└── LICENSE_MODEL              # NVIDIA model license
```

## Notes

- The detection prompt is fixed to the bird-nest task. To detect other objects, edit the `prompt` variable in `app.py` and re-run.
- The model output is parsed from `<box><x1><y1><x2><y2></box>` tokens, normalized to `[0, 1000]` and scaled back to pixels.

## License

- Code is released under the [Apache 2.0 license](LICENSE).
- The pretrained model weights are subject to the [NVIDIA license](LICENSE_MODEL) (research preview, non-commercial use only).

## Acknowledgements

Built on top of NVIDIA's [EAGLE](https://github.com/NVlabs/EAGLE) / [LocateAnything](https://huggingface.co/nvidia/LocateAnything-3B) project.
