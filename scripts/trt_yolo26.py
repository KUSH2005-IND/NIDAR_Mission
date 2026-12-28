import ctypes
import ctypes.util
import cv2
import numpy as np
import tensorrt as trt

_MEMCPY_H2D = 1  # cudaMemcpyHostToDevice
_MEMCPY_D2H = 2  # cudaMemcpyDeviceToHost


def _load_cudart():
    candidates = [
        "libcudart.so.12",
        ctypes.util.find_library("cudart"),
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda-12.6/lib64/libcudart.so.12",
        "libcudart.so",
    ]
    last_err = None
    for name in candidates:
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as e:
            last_err = e
    else:
        raise RuntimeError(f"Could not load libcudart: {last_err}")

    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p
    return lib


def _check(lib, code: int, op: str):
    if code != 0:
        msg = lib.cudaGetErrorString(code)
        detail = msg.decode("utf-8", errors="replace") if msg else str(code)
        raise RuntimeError(f"CUDA error in {op}: {code} ({detail})")


def letterbox(bgr: np.ndarray, size: int = 416):
    h0, w0 = bgr.shape[:2]
    r = min(size / h0, size / w0)
    new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (size - new_w) / 2.0, (size - new_h) / 2.0

    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(chw[None, ...]), r, left, top


class YOLO26TRT:
    def __init__(self, engine_path: str, conf: float = 0.25, target_class: int = 0):
        self.conf = conf
        self.target_class = target_class
        self.cudart = _load_cudart()
        self.d_in = ctypes.c_void_p()
        self.d_out = ctypes.c_void_p()
        self.stream = ctypes.c_void_p()

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize {engine_path}")

        self.context = self.engine.create_execution_context()
        self.in_name = self.out_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.in_name = name
            elif mode == trt.TensorIOMode.OUTPUT:
                self.out_name = name

        self.in_shape = tuple(self.context.get_tensor_shape(self.in_name))
        self.out_shape = tuple(self.context.get_tensor_shape(self.out_name))
        self.in_dtype = trt.nptype(self.engine.get_tensor_dtype(self.in_name))
        self.out_dtype = trt.nptype(self.engine.get_tensor_dtype(self.out_name))
        self.imgsz = int(self.in_shape[2])

        self.h_in = np.ascontiguousarray(np.zeros(self.in_shape, dtype=self.in_dtype))
        self.h_out = np.ascontiguousarray(np.zeros(self.out_shape, dtype=self.out_dtype))

        _check(self.cudart, self.cudart.cudaMalloc(ctypes.byref(self.d_in), self.h_in.nbytes), "cudaMalloc(in)")
        _check(self.cudart, self.cudart.cudaMalloc(ctypes.byref(self.d_out), self.h_out.nbytes), "cudaMalloc(out)")
        _check(self.cudart, self.cudart.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")

        self.context.set_tensor_address(self.in_name, int(self.d_in.value))
        self.context.set_tensor_address(self.out_name, int(self.d_out.value))

    def warmup(self, runs: int = 10):
        dummy = np.zeros(self.in_shape, dtype=self.in_dtype)
        for _ in range(runs):
            self.infer_raw(dummy)

    def infer_raw(self, nchw: np.ndarray) -> np.ndarray:
        np.copyto(self.h_in, nchw)
        _check(
            self.cudart,
            self.cudart.cudaMemcpyAsync(
                self.d_in, ctypes.c_void_p(self.h_in.ctypes.data),
                self.h_in.nbytes, _MEMCPY_H2D, self.stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )
        if not self.context.execute_async_v3(int(self.stream.value)):
            raise RuntimeError("execute_async_v3 failed")
        _check(
            self.cudart,
            self.cudart.cudaMemcpyAsync(
                ctypes.c_void_p(self.h_out.ctypes.data), self.d_out,
                self.h_out.nbytes, _MEMCPY_D2H, self.stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )
        _check(self.cudart, self.cudart.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")
        return self.h_out[0]

    def detect(self, bgr: np.ndarray) -> np.ndarray:
        h0, w0 = bgr.shape[:2]
        nchw, r, left, top = letterbox(bgr, self.imgsz)
        raw = self.infer_raw(nchw)
        mask = (raw[:, 4] >= self.conf) & (raw[:, 5].astype(np.int32) == self.target_class)
        dets = raw[mask].copy()
        if len(dets) > 0:
            dets[:, [0, 2]] = np.clip((dets[:, [0, 2]] - left) / r, 0, w0)
            dets[:, [1, 3]] = np.clip((dets[:, [1, 3]] - top) / r, 0, h0)
        return dets  # (N, 6): [x1, y1, x2, y2, conf, cls]

    def close(self):
        if getattr(self, "d_in", None) and self.d_in.value:
            self.cudart.cudaFree(self.d_in)
            self.d_in = ctypes.c_void_p()
        if getattr(self, "d_out", None) and self.d_out.value:
            self.cudart.cudaFree(self.d_out)
            self.d_out = ctypes.c_void_p()
        if getattr(self, "stream", None) and self.stream.value:
            self.cudart.cudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p()
