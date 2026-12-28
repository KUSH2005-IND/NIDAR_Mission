# Models

## Tracked in Git
- `yolo26n.pt` (5.3 MB): Stock COCO weights (source model for exports).
- `yolo26n_640.onnx` (9.5 MB): Default portable export (`imgsz=640`, opset 17, `simplify=True`, `dynamic=False`, `nms=False`).
  - Input: `images` `[1, 3, 640, 640]` FP32
  - Output: `output0` `[1, 300, 6]` FP32

## Not Tracked in Git (Build Locally or Download from Release `v0.1-baseline`)
- `yolo26n_640_pure.engine` (7.94 MiB): Raw TensorRT 10.3.0 FP16 plan built on Jetson Orin (CC 8.7) in 338.5 s via `../build_engine.sh`. Not portable across different GPU architectures or TensorRT versions.
- `yolo26n.onnx` / `yolo26n_pure.engine` (416x416): Superseded fallback builds kept locally.

Verify downloaded/pulled files with: `sha256sum -c SHA256SUMS.txt`
