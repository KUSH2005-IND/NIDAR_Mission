import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


def next_index(out_dir: Path, prefix: str) -> int:
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)\.jpg$")
    nums = [int(m.group(1)) for p in out_dir.glob(f"{prefix}_*.jpg") if (m := pat.match(p.name))]
    return max(nums, default=0) + 1


def drain_until(pipeline: rs.pipeline, deadline: float):
    while time.perf_counter() < deadline:
        try:
            pipeline.wait_for_frames(500)
        except RuntimeError:
            pass


def main():
    ap = argparse.ArgumentParser(description="Headless D435i RGB snapshot tool for mission eval slices")
    ap.add_argument("--slice", required=True, help="Subfolder name under data/eval/images/")
    ap.add_argument("--count", type=int, default=40, help="Number of frames to capture")
    ap.add_argument("--interval", type=float, default=1.5, help="Seconds between shots (0 = press Enter per shot)")
    ap.add_argument("--countdown", type=float, default=3.0, help="Delay before auto capture starts")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--empty-labels", action="store_true", help="Write 0-byte .txt labels (use for hard_neg)")
    args = ap.parse_args()

    img_dir = Path("data/eval/images") / args.slice
    lbl_dir = Path("data/eval/labels") / args.slice
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    idx = next_index(img_dir, args.slice)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, args.fps)

    profile = pipeline.start(config)
    device = profile.get_device()
    try:
        cs = device.first_color_sensor()
        if cs.supports(rs.option.auto_exposure_priority):
            cs.set_option(rs.option.auto_exposure_priority, 0.0)
    except RuntimeError as e:
        print(f"Note: auto_exposure_priority unchanged: {e}")

    saved = 0
    try:
        # Let auto-exposure settle
        for _ in range(15):
            pipeline.wait_for_frames(3000)

        if args.interval > 0:
            print(f"Starting '{args.slice}' ({args.count} shots, every {args.interval}s) in {args.countdown:.0f}s...")
            drain_until(pipeline, time.perf_counter() + args.countdown)
        else:
            print(f"Manual mode for '{args.slice}': press Enter to capture, Ctrl+C to stop.")

        for i in range(args.count):
            if args.interval == 0:
                input(f"[{i+1}/{args.count}] Press Enter to snap...")
                for _ in range(4):
                    try:
                        pipeline.wait_for_frames(1000)
                    except RuntimeError:
                        pass

            frames = pipeline.wait_for_frames(3000)
            color = frames.get_color_frame()
            if not color:
                print("Skipped empty frame")
                continue

            img = np.asanyarray(color.get_data()).copy()
            del color, frames

            stem = f"{args.slice}_{idx:04d}"
            img_path = img_dir / f"{stem}.jpg"
            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if args.empty_labels:
                (lbl_dir / f"{stem}.txt").write_text("")

            idx += 1
            saved += 1
            print(f"Saved {img_path} ({saved}/{args.count})")

            if args.interval > 0 and i < args.count - 1:
                drain_until(pipeline, time.perf_counter() + args.interval)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        pipeline.stop()

    print(f"Done. Saved {saved} image(s) to {img_dir}")


if __name__ == "__main__":
    main()
