import cv2
import numpy as np
import pyrealsense2 as rs
from pathlib import Path

def main():
    output = Path(__file__).resolve().parents[1] / "data/images/person_01.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color,
        640, 480,
        rs.format.bgr8,
        30
    )

    print("Starting RealSense D435i...")
    pipeline.start(config)

    try:
        print("Camera warming up...")

        for _ in range(60):
            pipeline.wait_for_frames(5000)

        print("Position a person in front of the camera.")

        for seconds in range(5, 0, -1):
            print(f"Capturing in {seconds} seconds...", flush=True)

            for _ in range(30):
                frames = pipeline.wait_for_frames(5000)

        color_frame = frames.get_color_frame()

        if not color_frame:
            raise RuntimeError("RGB frame unavailable")

        image = np.asanyarray(color_frame.get_data())

        if image.shape != (480, 640, 3):
            raise RuntimeError(f"Unexpected image shape: {image.shape}")

        if not cv2.imwrite(
            str(output), image,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise RuntimeError("Failed to save image")

        print("\nImage captured successfully!")
        print("Saved to:", output)
        print("Image shape:", image.shape)

    finally:
        pipeline.stop()
        print("Camera stopped successfully.")

if __name__ == "__main__":
    main()
