"""
Snooker Eye - Inference Script
Run trained YOLO model on images, videos, or live webcam.

Usage:
    # Single image (opens in browser)
    python predict.py images.jpeg

    # Folder of images
    python predict.py path/to/images/

    # Video file (opens live preview in browser)
    python predict.py video.mp4

    # Live webcam (opens live preview in browser)
    python predict.py webcam

    # Live webcam with custom index
    python predict.py webcam --cam 1

    # Custom model, confidence, output dir
    python predict.py images.jpeg --model best.pt --conf 0.5 --save results/

    # No preview, just save
    python predict.py video.mp4 --no-show --save results/
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Ball class names (must match training order)
CLASS_NAMES = [
    "black", "blue", "brown", "green", "pink", "red", "white", "yellow",
]

# Colors per class for consistent visualization
COLORS = [
    (0, 0, 0),       # black
    (255, 128, 0),   # blue
    (0, 128, 255),   # brown
    (0, 200, 0),     # green
    (180, 0, 255),   # pink
    (0, 0, 255),     # red
    (255, 255, 255), # white
    (0, 255, 255),   # yellow
]


def load_model(model_path: str, conf: float, device: str) -> YOLO:
    """Load YOLO model."""
    model = YOLO(model_path)
    print(f"Loaded model: {model_path}")
    print(f"Confidence: {conf} | Device: {device}")
    return model


# --- Web Preview Server ---

class PreviewServer:
    """Lightweight MJPEG server for live preview in browser."""

    def __init__(self, port=8000):
        self.port = port
        self._frame = None
        self._lock = threading.Lock()
        self._running = False

    def start(self):
        from http.server import HTTPServer, BaseHTTPRequestHandler

        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(HTML_PAGE.encode())
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    while server_ref._running:
                        frame = server_ref._get_frame()
                        if frame is not None:
                            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(jpg.tobytes())
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.03)
                else:
                    self.send_error(404)

            def log_message(self, *args):
                pass  # suppress logs

        self._running = True
        server = HTTPServer(("0.0.0.0", self.port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

    def push(self, frame: np.ndarray):
        """Push a new frame for display."""
        with self._lock:
            self._frame = frame

    def _get_frame(self):
        with self._lock:
            return self._frame

    def open_browser(self):
        """Open the preview in the default browser."""
        url = f"http://localhost:{self.port}"
        print(f"  Opening preview: {url}")
        webbrowser.open(url)


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>Snooker Eye - Live Preview</title>
    <style>
        body { margin: 0; background: #1a1a2e; color: #e0e0e0; font-family: monospace; text-align: center; }
        h1 { padding: 10px; margin: 0; background: #16213e; font-size: 18px; }
        img { max-width: 95vw; max-height: 85vh; border: 2px solid #0f3460; margin-top: 10px; }
        .info { color: #aaa; font-size: 13px; padding: 5px; }
    </style>
</head>
<body>
    <h1>Snooker Eye - Live Detections</h1>
    <div class="info">Auto-refreshing stream &bull; Press q in terminal to stop</div>
    <img src="/stream" />
</body>
</html>
"""


# --- Drawing ---

def draw_detections(frame: np.ndarray, results, conf_thresh: float) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    annotated = frame.copy()

    for result in results:
        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes, confs, clss):
            if conf < conf_thresh:
                continue

            x1, y1, x2, y2 = box
            label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls{cls_id}"
            color = COLORS[cls_id % len(COLORS)]

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


def info_bar(annotated, frame_idx, total, fps, n_dets) -> np.ndarray:
    """Add info bar at the top."""
    bar = np.zeros((40, annotated.shape[1], 3), dtype=np.uint8)
    text = f"Frame {frame_idx}/{total} | FPS: {fps:.1f} | Balls: {n_dets}"
    cv2.putText(bar, text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return np.vstack([bar, annotated])


# --- Processors ---

def process_image(model, image_path: str, conf: float, save_dir: Path | None, preview: PreviewServer | None) -> None:
    """Run inference on a single image."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"  [ERROR] Cannot read: {image_path}")
        return

    results = model(img, conf=conf, verbose=False)
    annotated = draw_detections(img, results, conf)

    n_dets = sum(len(r.boxes) for r in results if r.boxes is not None)
    name = Path(image_path).name
    print(f"  {name}: {n_dets} detection(s)")

    if save_dir:
        out_path = save_dir / f"pred_{name}"
        cv2.imwrite(str(out_path), annotated)
        print(f"  Saved: {out_path}")

    if preview:
        preview.push(annotated)
        preview.open_browser()
        input("  Press Enter to continue...")


def process_video(model, video_path: str, conf: float, save_dir: Path | None,
                  preview: PreviewServer | None) -> None:
    """Run inference on a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = Path(video_path).stem
    print(f"  Video: {video_path} ({w}x{h}, {fps:.1f} FPS, {total} frames)")

    out_path = None
    raw_path = None
    writer = None
    if save_dir:
        out_path = save_dir / f"pred_{name}.mp4"
        raw_path = save_dir / f"pred_{name}_raw.mp4"
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"  Saving output to: {out_path}")

    if preview:
        preview.open_browser()

    frame_idx = 0
    total_dets = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf, verbose=False)
        annotated = draw_detections(frame, results, conf)

        n_dets = sum(len(r.boxes) for r in results if r.boxes is not None)
        total_dets += n_dets

        if writer:
            writer.write(annotated)

        elapsed = time.time() - t0
        current_fps = frame_idx / elapsed if elapsed > 0 else 0

        if preview:
            display = info_bar(annotated, frame_idx, total, current_fps, n_dets)
            preview.push(display)

        frame_idx += 1
        if frame_idx % 50 == 0:
            elapsed = time.time() - t0
            print(f"  Processed {frame_idx}/{total} frames ({frame_idx/elapsed:.1f} FPS)")

    cap.release()
    if writer:
        writer.release()

    # Re-encode with ffmpeg for WhatsApp/social media compatibility (H.264 + AAC)
    if raw_path and out_path and raw_path.exists():
        if shutil.which("ffmpeg"):
            print("  Re-encoding to H.264 for compatibility...")
            cmd = [
                "ffmpeg", "-y", "-i", str(raw_path),
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_path),
            ]
            subprocess.run(cmd, capture_output=True)
            raw_path.unlink()  # remove raw mp4v file
        else:
            raw_path.rename(out_path)
            print("  [WARN] ffmpeg not found, video uses mp4v codec (may not play everywhere)")

    elapsed = time.time() - t0
    print(f"  Done: {frame_idx} frames, {total_dets} total detections, {elapsed:.1f}s")


def process_webcam(model, cam_index: int, conf: float, save_dir: Path | None,
                   preview: PreviewServer | None) -> None:
    """Run inference on live webcam."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open webcam {cam_index}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Webcam {cam_index}: {w}x{h} | Press Ctrl+C to quit")

    writer = None
    if save_dir:
        out_path = save_dir / "pred_webcam.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        print(f"  Saving output to: {out_path}")

    if preview:
        preview.open_browser()

    frame_idx = 0
    t0 = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("  [ERROR] Failed to read frame from webcam.")
                break

            results = model(frame, conf=conf, verbose=False)
            annotated = draw_detections(frame, results, conf)

            n_dets = sum(len(r.boxes) for r in results if r.boxes is not None)

            if writer:
                writer.write(annotated)

            elapsed = time.time() - t0
            current_fps = frame_idx / elapsed if elapsed > 0 else 0

            if preview:
                display = info_bar(annotated, frame_idx, "live", current_fps, n_dets)
                preview.push(display)

            frame_idx += 1
    except KeyboardInterrupt:
        print("\n  Stopped by user.")

    cap.release()
    if writer:
        writer.release()
    print(f"  Done: {frame_idx} frames captured.")


def find_images_in_dir(dir_path: Path) -> list[str]:
    """Find all image files in a directory."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".tif"}
    return sorted(
        str(f) for f in dir_path.iterdir()
        if f.suffix.lower() in exts and f.is_file()
    )


def main():
    parser = argparse.ArgumentParser(
        description="Snooker Eye - Run YOLO inference on any input",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py images.jpeg                    # single image
  python predict.py data/test/                     # folder of images
  python predict.py video.mp4                      # video file
  python predict.py webcam                         # live webcam
  python predict.py webcam --cam 1                 # second camera
  python predict.py images.jpeg --conf 0.3         # lower threshold
  python predict.py video.mp4 --save results/      # save output
  python predict.py video.mp4 --no-show            # save only, no browser
        """,
    )
    parser.add_argument("input", help="Image, image folder, video, or 'webcam'")
    parser.add_argument("--model", default="best.pt", help="Path to YOLO weights (default: best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda (default: auto)")
    parser.add_argument("--save", default=None, nargs="?", const="results",
                        help="Save predictions to dir (default: results/)")
    parser.add_argument("--no-show", action="store_true",
                        help="Don't open browser preview (just save)")
    parser.add_argument("--cam", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--port", type=int, default=8000, help="Preview server port (default: 8000)")

    args = parser.parse_args()

    # Save directory
    save_dir = None
    if args.save is not None:
        save_dir = Path(args.save)
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving predictions to: {save_dir}")

    # Preview server (unless --no-show)
    preview = None
    if not args.no_show:
        preview = PreviewServer(port=args.port)
        preview.start()

    # Load model
    print("Loading model...")
    model = load_model(args.model, args.conf, args.device)

    input_path = args.input

    # Route to correct handler
    if input_path.lower() == "webcam":
        print("\n--- Webcam Mode ---")
        process_webcam(model, args.cam, args.conf, save_dir, preview)

    elif Path(input_path).is_dir():
        print(f"\n--- Folder Mode: {input_path} ---")
        images = find_images_in_dir(Path(input_path))
        if not images:
            print(f"  No images found in {input_path}")
            sys.exit(1)
        print(f"  Found {len(images)} images")
        for img_path in images:
            process_image(model, img_path, args.conf, save_dir, preview)

    elif Path(input_path).is_file():
        ext = Path(input_path).suffix.lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            print("\n--- Video Mode ---")
            process_video(model, input_path, args.conf, save_dir, preview)
        elif ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".tif"}:
            print("\n--- Image Mode ---")
            process_image(model, input_path, args.conf, save_dir, preview)
        else:
            print(f"  [ERROR] Unsupported file type: {ext}")
            sys.exit(1)
    else:
        print(f"  [ERROR] Input not found: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
