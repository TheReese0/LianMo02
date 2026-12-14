"""Shared device detection and dependency setup. No ML packages needed for setup."""
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PINS = dict(
    line.split("==", 1)
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if "==" in line and not line.startswith("#")
)
BACKENDS = ("auto", "cu128", "cu126", "cu118", "cpu", "mps")


def check_python():
    if sys.version_info[:2] not in [(3, 11), (3, 12)] or sys.maxsize < 2**32:
        raise RuntimeError("请使用 64 位 Python 3.11 或 3.12。Windows 可使用 py -3.11 lianmo.py setup。")


def nvidia_info():
    program = shutil.which("nvidia-smi")
    if not program and os.name == "nt":
        for root, suffix in (("SystemRoot", "System32/nvidia-smi.exe"),
                             ("ProgramFiles", "NVIDIA Corporation/NVSMI/nvidia-smi.exe")):
            path = Path(os.environ.get(root, "")) / suffix
            if path.is_file():
                program = str(path)
                break
    if not program:
        return ""
    try:
        result = subprocess.run([program], capture_output=True, timeout=12, check=True)
        return result.stdout.decode("utf-8", errors="replace")
    except (subprocess.SubprocessError, OSError):
        return ""


def cuda_limit(info):
    match = re.search(r"CUDA Version\s*:\s*(\d+)\.(\d+)", info, flags=re.I)
    return tuple(map(int, match.groups())) if match else None


def choose_backend(requested, info, system=None):
    system = system or platform.system()
    if requested not in BACKENDS:
        raise ValueError("无效的后端")
    if system == "Darwin":
        if requested not in ("auto", "cpu", "mps"):
            raise ValueError("macOS 不使用 CUDA。")
        return "mps" if requested == "auto" else requested
    if requested == "mps":
        raise ValueError("MPS 仅支持 macOS。")
    if requested != "auto":
        return requested
    cap = cuda_limit(info)
    if cap is None:
        raise RuntimeError("未识别到 nvidia-smi 的 CUDA Version。请先检查 NVIDIA 驱动。"
                           " 如明确只需 CPU，可运行 python lianmo.py setup --backend cpu。")
    for version, backend in [((12, 8), "cu128"), ((12, 6), "cu126"), ((11, 8), "cu118")]:
        if cap >= version:
            return backend
    raise RuntimeError("当前驱动不支持本项目的 CUDA 运行包，请先更新显卡驱动。")


def installed_versions():
    result = {}
    for package in PINS:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def setup(backend):
    check_python()
    info = nvidia_info() if platform.system() != "Darwin" else ""
    backend = choose_backend(backend, info)
    print("检测结果", platform.system(), platform.machine(), "安装通道", backend, flush=True)
    if not PYTHON.exists():
        venv.EnvBuilder(with_pip=True).create(str(ENV))
    def run(*args):
        subprocess.run([str(PYTHON), "-X", "utf8", *args], check=True, cwd=ROOT)
    run("-c", "import sys; assert sys.version_info[:2] in [(3,11),(3,12)], '请重建 .venv'")
    command = ["-m", "pip", "install", "--disable-pip-version-check", "--retries", "3", "--timeout", "120"]
    run(*command, "pip>=24,<27")
    wheel = "torch==" + PINS["torch"]
    if platform.system() != "Darwin":
        # Pin the local version suffix too, so rerunning setup can switch CPU <-> CUDA.
        run(*command, "--index-url", "https://download.pytorch.org/whl/" + backend,
            wheel + "+" + backend)
    else:
        run(*command, wheel)
    run(*command, "-r", str(ROOT / "requirements.txt"))
    run("-m", "pip", "check")
    device = "cuda" if backend.startswith("cu") else backend
    run("check_environment.py", "--device", device)
    print("\n环境可用。下一步请运行菜单 3，使用真实 Qwen 做最小训练测试。")


def resolve_device(name="auto"):
    import torch
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求使用 CUDA，但 torch.cuda.is_available() 为 False。"
                           "请运行 nvidia-smi，检查驱动，并用菜单 1 安装 CUDA 版 PyTorch。")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("要求使用 MPS，但当前 PyTorch 未检测到可用 MPS 设备。")
    if name not in ("cuda", "cpu", "mps"):
        raise ValueError("设备只可填写 auto、cuda、mps 或 cpu。")
    return name


def preferred_device():
    # The Windows menu is GPU-first. CPU requires an explicit selection.
    return "cuda" if os.name == "nt" else "auto"


def summary(device):
    import torch
    detail = {"device": device, "pytorch": str(torch.__version__),
              "cuda_runtime": torch.version.cuda, "platform": platform.system()}
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        detail.update(gpu=torch.cuda.get_device_name(), free_GiB=round(free / 2**30, 2),
                      total_GiB=round(total / 2**30, 2),
                      capability=".".join(map(str, torch.cuda.get_device_capability())),
                      bf16=bool((torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported())))
    return detail
