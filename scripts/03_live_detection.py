import argparse
import time
import csv
import cv2
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=float, default=60)
parser.add_argument("--hz", type=float, default=15)
parser.add_argument("--preview", action="store_true")
args = parser.parse_args()

if not 0 < args.hz <= 30 or args.duration <= 0:
    parser.error("Invalid detection frequency or duration")

model = YOLO("models/yolo26n.engine", task="detect")

def predict(image):
    return model.predict(
        source=image,
        imgsz=416,
        device=0,
        rect=False,
        classes=[0],
        conf=0.25,
        verbose=False,
        save=False
    )[0]

Path("logs").mkdir(exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = f"logs/live_detection_{stamp}.csv"

latencies = []
count = 0
start = None

print("TensorRT warm-up before camera startup...")

warmup_image = cv2.imread("data/images/person_01.jpg")

if warmup_image is None:
    raise FileNotFoundError("Warm-up image unavailable")

for _ in range(20):
    predict(warmup_image)

torch.cuda.synchronize()
del warmup_image

print("TensorRT warm-up successful.")

import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color, 640, 480, rs.format.bgr8, 30
)

print("Starting RealSense D435i...")
pipeline.start(config)

try:
    print("Warming up camera...")

    for _ in range(60):
        pipeline.wait_for_frames(5000)

    print("Starting live detection...")
    start = time.monotonic()
    next_detection = start
    period = 1.0 / args.hz

    with open(log_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "iteration", "elapsed_s",
            "latency_ms", "persons"
        ])

        while time.monotonic() - start < args.duration:
            frames = pipeline.wait_for_frames(5000)
            color = frames.get_color_frame()

            if not color:
                continue

            now = time.monotonic()

            if now < next_detection:
                continue

            next_detection += period

            if next_detection < now:
                next_detection = now + period

            image = np.asanyarray(color.get_data())

            t0 = time.perf_counter()
            result = predict(image)
            torch.cuda.synchronize()

            latency = (time.perf_counter() - t0) * 1000
            persons = len(result.boxes)

            count += 1
            latencies.append(latency)

            elapsed = time.monotonic() - start

            writer.writerow([
                count, elapsed, latency, persons
            ])

            if count % 30 == 0:
                print(
                    f"Time: {elapsed:.1f}s | "
                    f"Persons: {persons} | "
                    f"Detection rate: {count / elapsed:.1f} Hz"
                )

            if args.preview:
                annotated = result.plot()

                cv2.putText(
                    annotated,
                    f"Prediction: {latency:.1f} ms",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

                cv2.imshow("AirMouse - Survivor Detection", annotated)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

except KeyboardInterrupt:
    print("\nDetection stopped by user.")

finally:
    pipeline.stop()

    if args.preview:
        cv2.destroyAllWindows()

if latencies:
    elapsed = time.monotonic() - start
    times = np.array(latencies)

    print("\n========== LIVE DETECTION RESULTS ==========")
    print(f"Total predictions: {count}")
    print(f"Duration: {elapsed:.2f} s")
    print(f"Detection frequency: {count / elapsed:.2f} Hz")
    print(f"Average latency: {times.mean():.2f} ms")
    print(f"P95 latency: {np.percentile(times, 95):.2f} ms")
    print(f"P99 latency: {np.percentile(times, 99):.2f} ms")
    print(f"Log saved: {log_path}")
