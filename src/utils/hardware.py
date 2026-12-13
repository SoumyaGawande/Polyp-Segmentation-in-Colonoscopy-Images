"""Hardware set-up for the NVIDIA DGX B200 (Blackwell, bf16/TF32) - harmless on CPU / other GPUs."""
import platform

import torch


def configure_hardware(hw: dict = None) -> dict:
    """Apply TF32 / cuDNN flags from configs/training.yaml (`hardware:` block). Returns what was set."""
    hw = hw or {}
    out = {"tf32": bool(hw.get("tf32", True)), "cudnn_benchmark": bool(hw.get("cudnn_benchmark", False))}
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = out["tf32"]
        torch.backends.cudnn.allow_tf32 = out["tf32"]
        torch.set_float32_matmul_precision("high" if out["tf32"] else "highest")
        # benchmark=True is faster but not bit-reproducible; set_seed(deterministic=True) wins unless requested
        if out["cudnn_benchmark"]:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
    return out


def gpu_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(gpu=p.name, gpu_count=torch.cuda.device_count(), gpu_mem_GB=round(p.total_memory / 2**30, 1),
                    compute_capability=f"{p.major}.{p.minor}", cuda=torch.version.cuda,
                    bf16=torch.cuda.is_bf16_supported(), arch_list=torch.cuda.get_arch_list())
    return info
