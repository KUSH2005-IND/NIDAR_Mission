# NIDAR_Mission — Vision Baseline (`v0.1`, NOT flight-cleared)

PyTorch-free YOLO26n + RealSense D435i aligned depth and 3D torso localization (15 Hz target, Jetson Orin CC 8.7, TensorRT 10.3.0).

## Quick Start
1. Build engine on Jetson Orin (~5.6 min): `sudo jetson_clocks && ./build_engine.sh`
2. Run live 640 baseline: `python3 scripts/06_live_trt_xyz.py --engine models/yolo26n_640_pure.engine --duration 60 --always-align --save-sample --csv logs/m3_trt_640_live.csv`

See `models/README.md` for model files, shapes, and checksums.

## Baseline Results (`06_live_trt_xyz.py`, `--always-align`, 640x480 @ 15 Hz)
- `640` (`logs/m3_trt_640_live.csv`): **14.99 Hz** (900 f / 60.05 s, 0 drops), inf 8.82 ms avg / 9.94 ms P99, total compute **11.40 ms avg / 13.09 ms P95 / 13.68 ms P99**, `VmRSS` **455.5 to 455.4 MB** (-0.1 MB), `XYZ valid/invalid` 1607 / 267.
- `416` (`logs/m3_trt_live.csv`): **14.99 Hz** (622 f / 41.51 s, 0 drops), inf 6.41 ms avg / 9.73 ms P99, total compute 9.03 ms avg / 12.67 ms P99, `VmRSS` 446.2 to 445.7 MB (-0.4 MB), `XYZ valid/invalid` 625 / 0.

## Open Issues Before Flight
1. Silent depth contamination: `OK` IQR p50/p90/p95 = `[0.134, 1.079, 3.657] m` (background bleed). Needs guarded ROI (`OK_HIGH` / `OK_COARSE` / `AMBIGUOUS_DEPTH` / `INVALID_DEPTH` + bearing ray).
2. Burst `INVALID_DEPTH` (267/1874, 14.2%, `valid_ratio` p50 `0.0`, clustered ~25.3-29.5 s) and 53.3% of OK hits at 3-6 m.
3. Unverified indoor D435i slices (`standing`, `sitting_lying`, `hard_neg`) and 640 multi-box frames (446/900 had 2-7 boxes).
4. Pending `3-of-8` temporal confirmation gate, 640 tape-measure XYZ check, headless soak, and `systemd` vs. ROS 2 wrapper.
