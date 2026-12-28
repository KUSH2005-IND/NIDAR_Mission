import time
import csv
import cv2
import torch
import numpy as np
from ultralytics import YOLO

model = YOLO("models/yolo26n.engine", task="detect")
image = cv2.imread("data/images/person_01.jpg")

if image is None:
    raise FileNotFoundError("Test image unavailable")

def predict():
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

print("Warming up with 30 predictions...")

for _ in range(30):
    predict()

torch.cuda.synchronize()

latencies = []
print("Starting 300 benchmark iterations...")

with open("logs/inference.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["iteration", "latency_ms", "detections"])

    for i in range(300):
        start = time.perf_counter()

        result = predict()
        torch.cuda.synchronize()

        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

        writer.writerow([i + 1, elapsed, len(result.boxes)])

        if (i + 1) % 50 == 0:
            print(f"Completed {i + 1}/300")

times = np.array(latencies)

print("\n========== BENCHMARK RESULTS ==========")
print(f"Average latency : {times.mean():.2f} ms")
print(f"Median latency  : {np.median(times):.2f} ms")
print(f"P95 latency     : {np.percentile(times, 95):.2f} ms")
print(f"P99 latency     : {np.percentile(times, 99):.2f} ms")
print(f"Maximum latency : {times.max():.2f} ms")
print(f"Effective FPS   : {1000 / times.mean():.2f}")
print("=======================================")
