"""Explicit deterministic numerical backend for the amended causal assay."""

import os


def configure_deterministic():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return {
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "weight_dtype": "bfloat16",
        "matmul_allow_tf32": False,
        "reduced_precision_reduction": False,
        "attention_implementation": "sdpa",
        "attention_backend": "math",
        "cudnn_benchmark": False,
        "scope": "Causal-assay numerical correction only. Main behavior, lenses and monitor inputs remain their original frozen datasets.",
    }
