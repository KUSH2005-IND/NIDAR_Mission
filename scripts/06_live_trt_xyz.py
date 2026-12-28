import argparse
import csv
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trt_yolo26 import YOLO26TRT

running = True


def _stop_handler(signum, frame):
    global running
    running = False


def get_rss_mb() -> float:
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def get_mem_available_mb() -> float:
    with open("/proc/meminfo", "r") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def sample_torso_depth(depth_buf, xyxy, depth_scale, min_z, max_z, min_valid_ratio):
    h, w = depth_buf.shape
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    rx1 = int(np.clip(round(x1 + 0.30 * bw), 0, w - 1))
    rx2 = int(np.clip(round(x1 + 0.70 * bw), rx1 + 1, w))
    ry1 = int(np.clip(round(y1 + 0.25 * bh), 0, h - 1))
    ry2 = int(np.clip(round(y1 + 0.65 * bh), ry1 + 1, h))

    cx = 0.5 * (rx1 + rx2)
    cy = 0.5 * (ry1 + ry2)

    roi = depth_buf[ry1:ry2, rx1:rx2]
    depth_m = roi.astype(np.float32) * depth_scale
    valid = depth_m[(depth_m >= min_z) & (depth_m <= max_z)]
    valid_ratio = valid.size / max(1, roi.size)

    if valid_ratio < min_valid_ratio:
        return None, 0.0, valid_ratio, (cx, cy), (rx1, ry1, rx2, ry2)

    z_m = float(np.median(valid))
    iqr_m = float(np.percentile(valid, 75) - np.percentile(valid, 25))
    return z_m, iqr_m, valid_ratio, (cx, cy), (rx1, ry1, rx2, ry2)


class LatestFrameGrabber:
    """1-deep latest-frame overwrite slot fed by a background capture thread."""

    def __init__(self, pipeline: rs.pipeline):
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._drops = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        while not self._stop:
            try:
                frames = self.pipeline.wait_for_frames(2000)
            except RuntimeError:
                with self._lock:
                    self._drops += 1
                continue

            color_f = frames.get_color_frame()
            depth_f = frames.get_depth_frame()
            if not color_f or not depth_f:
                del depth_f, color_f, frames
                with self._lock:
                    self._drops += 1
                continue
            del depth_f, color_f

            ts = time.perf_counter()
            with self._lock:
                old = self._frame
                self._frame = frames
                self._ts = ts
                self._seq += 1
                self._event.set()
            del old

    def take_new(self, last_seq: int, timeout: float = 0.5):
        deadline = time.perf_counter() + timeout
        while not self._stop:
            with self._lock:
                if self._frame is not None and self._seq != last_seq:
                    f, ts, seq = self._frame, self._ts, self._seq
                    self._frame = None
                    self._event.clear()
                    return f, ts, seq
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return None, 0.0, last_seq
            self._event.wait(timeout=rem)
            self._event.clear()
        return None, 0.0, last_seq

    @property
    def drops(self) -> int:
        with self._lock:
            return self._drops

    def stop(self):
        self._stop = True
        self._event.set()
        self._thread.join(timeout=2.0)
        with self._lock:
            old = self._frame
            self._frame = None
        del old


def main():
    parser = argparse.ArgumentParser(description="Live D435i YOLO26n raw TensorRT 10.3 + 3D XYZ")
    parser.add_argument("--engine", default="models/yolo26n_pure.engine")
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--fps", type=int, default=15, help="D435i stream FPS (15 or 30)")
    parser.add_argument("--target-hz", type=float, default=15.0, help="Inference pacing rate when fps > target-hz")
    parser.add_argument("--depth-res", choices=["640x480", "848x480"], default="640x480")
    parser.add_argument("--queue-size", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--min-z", type=float, default=0.28)
    parser.add_argument("--max-z", type=float, default=6.0)
    parser.add_argument("--min-valid-ratio", type=float, default=0.15)
    parser.add_argument("--always-align", action="store_true", help="Align depth every frame (worst-case load)")
    parser.add_argument("--save-sample", action="store_true")
    parser.add_argument("--csv", default="logs/m3_trt_live.csv")
    parser.add_argument("--print-every", type=int, default=15)
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    if args.save_sample:
        Path("results/m3_trt").mkdir(parents=True, exist_ok=True)

    cw, ch = 640, 480
    dw, dh = map(int, args.depth_res.split("x"))

    # CRITICAL M2 FIX: deserialize and warm up TensorRT BEFORE starting RealSense
    print(f"Loading raw TensorRT engine: {args.engine}")
    det = YOLO26TRT(args.engine, conf=args.conf, target_class=0)
    det.warmup(15)
    print(
        f"Warm-up done | torch={'torch' in sys.modules} ultralytics={'ultralytics' in sys.modules} "
        f"| VmRSS={get_rss_mb():.1f} MB"
    )

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, args.fps)

    profile = pipeline.start(config)
    device = profile.get_device()
    depth_scale = device.first_depth_sensor().get_depth_scale()

    for sensor in device.query_sensors():
        if sensor.supports(rs.option.frames_queue_size):
            try:
                sensor.set_option(rs.option.frames_queue_size, float(args.queue_size))
            except RuntimeError as e:
                print(f"Note: frames_queue_size unchanged on {sensor.get_info(rs.camera_info.name)}: {e}")

    try:
        color_sensor = device.first_color_sensor()
        if color_sensor.supports(rs.option.auto_exposure_priority):
            color_sensor.set_option(rs.option.auto_exposure_priority, 0.0)
            print("auto_exposure_priority set to 0 (locked FPS in low light)")
    except RuntimeError as e:
        print(f"Note: auto_exposure_priority unchanged: {e}")

    color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)

    color_buf = np.empty((ch, cw, 3), dtype=np.uint8)
    depth_buf = np.empty((ch, cw), dtype=np.uint16)

    grabber = LatestFrameGrabber(pipeline)
    inf_times, align_times, xyz_times, age_times = [], [], [], []
    rss_samples, avail_samples = [], []
    frames_seen = 0
    valid_xyz = 0
    invalid_xyz = 0
    last_seq = 0
    period = 1.0 / args.target_hz
    pace = args.fps > args.target_hz

    try:
        for _ in range(15):
            if not running:
                return
            try:
                f_init = pipeline.wait_for_frames(3000)
                del f_init
            except RuntimeError:
                pass

        grabber.start()
        print(
            f"Running live TRT for {args.duration}s | D435i={args.depth_res}@{args.fps}Hz | "
            f"pace={'timer ' + str(args.target_hz) + 'Hz' if pace else 'native'} | always_align={args.always_align}"
        )

        t_start = time.perf_counter()
        next_tick = t_start
        last_sample_ts = 0.0

        with open(args.csv, "w", newline="") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow([
                "elapsed_s", "frame_idx", "det_idx", "conf", "status", "valid_ratio", "iqr_m",
                "x_opt_m", "y_opt_m", "z_opt_m", "x_flu_m", "y_flu_m", "z_flu_m",
                "age_ms", "inf_ms", "align_ms", "xyz_ms", "rss_mb", "mem_avail_mb"
            ])

            while running and (time.perf_counter() - t_start) < args.duration:
                if pace:
                    now = time.perf_counter()
                    if next_tick > now:
                        time.sleep(next_tick - now)
                    next_tick += period
                    if next_tick < time.perf_counter():
                        next_tick = time.perf_counter()

                frames, cap_ts, seq = grabber.take_new(last_seq, timeout=0.5)
                if frames is None:
                    continue
                last_seq = seq
                t0 = time.perf_counter()
                age_ms = (t0 - cap_ts) * 1000.0

                color_frame = frames.get_color_frame()
                np.copyto(color_buf, np.asanyarray(color_frame.get_data()))
                del color_frame

                boxes = det.detect(color_buf)
                t1 = time.perf_counter()

                n_det = len(boxes)
                align_ms = 0.0
                depth_ready = False
                if args.always_align or n_det > 0:
                    ta0 = time.perf_counter()
                    aligned = align.process(frames)
                    aligned_depth = aligned.get_depth_frame()
                    if aligned_depth:
                        np.copyto(depth_buf, np.asanyarray(aligned_depth.get_data()))
                        depth_ready = True
                    del aligned_depth, aligned
                    align_ms = (time.perf_counter() - ta0) * 1000.0

                del frames

                tx0 = time.perf_counter()
                det_records = []
                if n_det > 0 and depth_ready:
                    for idx, row in enumerate(boxes):
                        xyxy = row[:4]
                        c = float(row[4])
                        z_m, iqr_m, vratio, (cx, cy), roi_box = sample_torso_depth(
                            depth_buf, xyxy, depth_scale,
                            args.min_z, args.max_z, args.min_valid_ratio
                        )
                        if z_m is not None:
                            xo, yo, zo = rs.rs2_deproject_pixel_to_point(
                                color_intr, [float(cx), float(cy)], z_m
                            )
                            xf, yf, zf = zo, -xo, -yo
                            valid_xyz += 1
                            det_records.append((idx, c, "OK", vratio, iqr_m, xo, yo, zo, xf, yf, zf, xyxy, roi_box))
                        else:
                            invalid_xyz += 1
                            nan = float("nan")
                            det_records.append((idx, c, "INVALID_DEPTH", vratio, 0.0, nan, nan, nan, nan, nan, nan, xyxy, roi_box))
                xyz_ms = (time.perf_counter() - tx0) * 1000.0

                inf_ms = (t1 - t0) * 1000.0
                rss_mb = get_rss_mb()
                avail_mb = get_mem_available_mb()
                elapsed = time.perf_counter() - t_start

                frames_seen += 1
                inf_times.append(inf_ms)
                align_times.append(align_ms)
                xyz_times.append(xyz_ms)
                age_times.append(age_ms)
                rss_samples.append(rss_mb)
                avail_samples.append(avail_mb)

                if det_records:
                    for rec in det_records:
                        idx, c, status, vratio, iqr_m, xo, yo, zo, xf, yf, zf, _, _ = rec
                        writer.writerow([
                            f"{elapsed:.2f}", frames_seen, idx, f"{c:.4f}", status,
                            f"{vratio:.3f}", f"{iqr_m:.4f}",
                            f"{xo:.4f}", f"{yo:.4f}", f"{zo:.4f}",
                            f"{xf:.4f}", f"{yf:.4f}", f"{zf:.4f}",
                            f"{age_ms:.2f}", f"{inf_ms:.2f}", f"{align_ms:.2f}",
                            f"{xyz_ms:.2f}", f"{rss_mb:.1f}", f"{avail_mb:.1f}"
                        ])
                else:
                    writer.writerow([
                        f"{elapsed:.2f}", frames_seen, -1, "", "NO_DET", "", "",
                        "", "", "", "", "", "",
                        f"{age_ms:.2f}", f"{inf_ms:.2f}", f"{align_ms:.2f}",
                        f"{xyz_ms:.2f}", f"{rss_mb:.1f}", f"{avail_mb:.1f}"
                    ])

                if args.save_sample and det_records and (time.perf_counter() - last_sample_ts) >= 5.0:
                    vis = color_buf.copy()
                    for rec in det_records:
                        idx, c, status, vratio, _, xo, yo, zo, _, _, _, xyxy, roi_box = rec
                        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                        rx1, ry1, rx2, ry2 = roi_box
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (255, 200, 0), 1)
                        label = (
                            f"p{idx} {c:.2f} opt({xo:+.2f},{yo:+.2f},{zo:.2f})m"
                            if status == "OK" else f"p{idx} {c:.2f} NO DEPTH"
                        )
                        cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                    cv2.imwrite("results/m3_trt/latest.jpg", vis)
                    del vis
                    last_sample_ts = time.perf_counter()

                if frames_seen % args.print_every == 0:
                    if det_records and det_records[0][2] == "OK":
                        r0 = det_records[0]
                        xyz_str = f"OPT=({r0[5]:+.2f},{r0[6]:+.2f},{r0[7]:.2f})m FLU=({r0[8]:.2f},{r0[9]:+.2f},{r0[10]:+.2f})m"
                    elif det_records:
                        xyz_str = f"INVALID_DEPTH v={det_records[0][3]*100:.0f}%"
                    else:
                        xyz_str = "no person"
                    print(
                        f"[{elapsed:5.1f}s] f={frames_seen:4d} | age={age_ms:4.1f} inf={inf_ms:4.1f} "
                        f"align={align_ms:4.1f} xyz={xyz_ms:4.1f}ms | RSS={rss_mb:.0f}MB avail={avail_mb:.0f}MB | {xyz_str}"
                    )

        total_elapsed = time.perf_counter() - t_start
    finally:
        grabber.stop()
        pipeline.stop()
        det.close()

    if frames_seen == 0:
        print("No frames processed.")
        return

    inf = np.array(inf_times)
    aln = np.array(align_times)
    xyz = np.array(xyz_times)
    age = np.array(age_times)
    proc = inf + aln + xyz
    rss = np.array(rss_samples)
    avail = np.array(avail_samples)
    win = max(1, len(rss) // 10)

    print("\n=== Raw TensorRT 10.3 Live Summary ===")
    print(f"Frames: {frames_seen} in {total_elapsed:.2f}s ({frames_seen / total_elapsed:.2f} Hz) | Capture drops: {grabber.drops}")
    print(f"XYZ valid/invalid: {valid_xyz} / {invalid_xyz}")
    print(f"Frame age:         avg {age.mean():.2f} ms | P95 {np.percentile(age, 95):.2f} ms")
    print(f"Inference only:    avg {inf.mean():.2f} ms | P95 {np.percentile(inf, 95):.2f} ms | P99 {np.percentile(inf, 99):.2f} ms")
    print(f"Depth align:       avg {aln.mean():.2f} ms | P95 {np.percentile(aln, 95):.2f} ms")
    print(f"ROI + deproject:   avg {xyz.mean():.2f} ms | P95 {np.percentile(xyz, 95):.2f} ms")
    print(f"Compute total:     avg {proc.mean():.2f} ms | P95 {np.percentile(proc, 95):.2f} ms | P99 {np.percentile(proc, 99):.2f} ms")
    print(f"Process VmRSS:     start {rss[:win].mean():.1f} MB -> end {rss[-win:].mean():.1f} MB (drift {rss[-win:].mean() - rss[:win].mean():+.1f} MB)")
    print(f"System MemAvail:   min {avail.min():.1f} MB | mean {avail.mean():.1f} MB")


if __name__ == "__main__":
    main()
