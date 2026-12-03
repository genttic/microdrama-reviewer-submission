"""Make the pip-installed NVIDIA runtime DLLs visible on Windows (CTranslate2 uses CUDA 12, ONNX Runtime CUDA 13)."""
import os
import sys
from pathlib import Path

_done = False


def setup_cuda_dlls():
    global _done
    if _done or sys.platform != "win32":
        return
    site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    dirs = []
    if site.exists():
        for p in site.rglob("*.dll"):
            if p.parent not in dirs:
                dirs.append(p.parent)
    for d in dirs:
        try:
            os.add_dll_directory(str(d))
        except OSError:
            pass
    os.environ["PATH"] = os.pathsep.join([str(d) for d in dirs] + [os.environ.get("PATH", "")])
    _done = True


def ort_providers():
    setup_cuda_dlls()
    import onnxruntime as ort
    try:
        ort.preload_dlls(directory="")
    except Exception:
        pass
    avail = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
