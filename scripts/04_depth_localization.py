import time
import cv2
import torch
import numpy as np
from ultralytics import YOLO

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

print("Warming up TensorRT before camera startup...")

image = cv2.imread("data/images/person_01.jpg")

if image is None:
    raise FileNotFoundError("Warm-up image missing")

for _ in range(20):
    predict(image)

torch.cuda.synchronize()

import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color, 640, 480, rs.format.bgr8, 30
)

config.enable_stream(
    rs.stream.depth, 640, 480, rs.format.z16, 30
)

align = rs.align(rs.stream.color)

print("Starting RGB-D camera...")
pipeline.start(config)

next_detection = 0

try:
    for _ in range(60):
        pipeline.wait_for_frames(5000)

    print("Starting survivor localization...")

    while True:
        frames = pipeline.wait_for_frames(5000)

        now = time.monotonic()
        if now < next_detection:
            continue

        next_detection = now + 1 / 15

        aligned = align.process(frames)

        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()

        if not color or not depth:
            continue

        image = np.asanyarray(color.get_data())
        depth_image = np.asanyarray(depth.get_data())
        depth_scale = depth.get_units()

        intrinsics = (
            depth.profile.as_video_stream_profile()
            .get_intrinsics()
        )

        result = predict(image)
        annotated = result.plot()

        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = box.astype(int)

            w = x2 - x1
            h = y2 - y1

            # Central region of the detected person.
            left = max(0, x1 + int(0.3 * w))
            right = min(640, x2 - int(0.3 * w))
            top = max(0, y1 + int(0.25 * h))
            bottom = min(480, y1 + int(0.65 * h))

            roi = depth_image[top:bottom, left:right]
            roi = roi.astype(np.float32) * depth_scale

            if roi.size == 0:
                continue

            valid = (roi >= 0.25) & (roi <= 6.0)

            if np.mean(valid) < 0.25:
                continue

            q25, median, q75 = np.percentile(
                roi[valid], [25, 50, 75]
            )

            if q75 - q25 > 0.35:
                continue

            near = valid & (
                np.abs(roi - median) <= max(0.04, 0.03 * median)
            )

            ys, xs = np.nonzero(near)

            if len(xs) == 0:
                continue

            i = np.argmin(
                (xs - roi.shape[1] / 2) ** 2 +
                (ys - roi.shape[0] / 2) ** 2
            )

            u = int(left + xs[i])
            v = int(top + ys[i])

            z = depth.get_distance(u, v)

            X, Y, Z = rs.rs2_deproject_pixel_to_point(
                intrinsics, [u, v], z
            )

            distance = np.sqrt(X**2 + Y**2 + Z**2)

            label = (
                f"X:{X:.2f} Y:{Y:.2f} Z:{Z:.2f} m"
            )

            print(label, f"Range:{distance:.2f}m")

            cv2.circle(annotated, (u, v), 5, (0, 255, 255), -1)

            cv2.putText(
                annotated,
                label,
                (max(0, x1), max(30, y1 + 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 2
            )

        cv2.imshow("AirMouse - Survivor Localization", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
