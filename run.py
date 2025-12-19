#!/usr/bin/env python
"""
Chatterbox TTS API Server
SDPA Patch Version - Fixes attention compatibility issues
"""

# ============================================================
# 1. SDPA PATCH (MUST BE FIRST!)
# ============================================================
import os
import sys

# Environment variables
os.environ["TORCH_SDPA_ENABLED"] = "0"
os.environ["ATTN_BACKEND"] = "eager"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

# PyTorch SDPA disable
import torch
if torch.cuda.is_available():
    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, 'enable_math_sdp'):
        torch.backends.cuda.enable_math_sdp(True)

# Transformers SDPA patch (CRITICAL!)
try:
    import transformers
    from transformers import PretrainedConfig
    from transformers.modeling_utils import PreTrainedModel

    # Disable SDPA availability check
    transformers.utils.is_torch_sdpa_available = lambda: False
    if hasattr(transformers.utils, 'import_utils'):
        transformers.utils.import_utils.is_torch_sdpa_available = lambda: False

    # Patch PretrainedConfig.__init__
    _orig_config_init = PretrainedConfig.__init__
    def _patched_config_init(self, **kwargs):
        kwargs.pop('attn_implementation', None)
        kwargs['attn_implementation'] = 'eager'
        _orig_config_init(self, **kwargs)
    PretrainedConfig.__init__ = _patched_config_init

    # Patch PreTrainedModel._autoset_attn_implementation
    if hasattr(PreTrainedModel, '_autoset_attn_implementation'):
        def _patched_autoset(cls, config, *args, **kwargs):
            config._attn_implementation = 'eager'
            return config
        PreTrainedModel._autoset_attn_implementation = classmethod(_patched_autoset)

    # Patch PreTrainedModel.from_pretrained
    _orig_from_pretrained = PreTrainedModel.from_pretrained.__func__
    @classmethod
    def _patched_from_pretrained(cls, *args, **kwargs):
        kwargs['attn_implementation'] = 'eager'
        kwargs.pop('output_attentions', None)
        return _orig_from_pretrained(cls, *args, **kwargs)
    PreTrainedModel.from_pretrained = _patched_from_pretrained

    print("[PATCH] SDPA disabled, eager attention enabled")

except Exception as e:
    print(f"[PATCH] Warning: Could not patch transformers: {e}")

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# 2. DEPENDENCY CHECK
# ============================================================

def check_dependencies():
    """Check required dependencies"""
    print()
    print("=" * 50)
    print("  Dependency Check")
    print("=" * 50)

    errors = []

    # PyTorch
    print(f"[OK] PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"     CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}")
    else:
        print("     CUDA: Not available (CPU mode)")

    # NumPy
    try:
        import numpy
        print(f"[OK] NumPy {numpy.__version__}")
    except ImportError:
        print("[X] NumPy - NOT INSTALLED")
        errors.append("numpy")

    # Chatterbox
    try:
        from chatterbox.tts import ChatterboxTTS
        print("[OK] Chatterbox TTS")
    except ImportError as e:
        print(f"[X] Chatterbox TTS - {e}")
        errors.append("chatterbox-tts")

    # FastAPI
    try:
        import fastapi
        print(f"[OK] FastAPI {fastapi.__version__}")
    except ImportError:
        print("[X] FastAPI - NOT INSTALLED")
        errors.append("fastapi")

    # Uvicorn
    try:
        import uvicorn
        print("[OK] Uvicorn")
    except ImportError:
        print("[X] Uvicorn - NOT INSTALLED")
        errors.append("uvicorn")

    # SoundFile
    try:
        import soundfile
        print("[OK] SoundFile")
    except ImportError:
        print("[X] SoundFile - NOT INSTALLED")
        errors.append("soundfile")

    # SDPA Status
    print()
    print("[Config] Attention: eager (SDPA disabled)")
    if torch.cuda.is_available():
        if hasattr(torch.backends.cuda, 'flash_sdp_enabled'):
            print(f"         Flash SDP: {torch.backends.cuda.flash_sdp_enabled()}")
        if hasattr(torch.backends.cuda, 'mem_efficient_sdp_enabled'):
            print(f"         Mem Efficient SDP: {torch.backends.cuda.mem_efficient_sdp_enabled()}")
        if hasattr(torch.backends.cuda, 'math_sdp_enabled'):
            print(f"         Math SDP: {torch.backends.cuda.math_sdp_enabled()}")

    print()

    if errors:
        print("=" * 50)
        print("  ERROR: Missing dependencies!")
        print("=" * 50)
        print()
        print("  Missing:", ", ".join(errors))
        print()
        return False

    return True


# ============================================================
# 3. MAIN
# ============================================================

def main():
    """Start the server"""
    if not check_dependencies():
        input("Press Enter to exit...")
        sys.exit(1)

    from app.config import settings
    from app.gpu_optimizer import GPUOptimizer

    # GPU 최적화 적용 (서버 시작 전)
    GPUOptimizer.optimize_for_inference()

    # Show startup info
    mode = "GPU" if torch.cuda.is_available() else "CPU"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    gpu_info = GPUOptimizer.get_memory_info()

    print()
    print("=" * 50)
    print("  Chatterbox TTS API Server v2.0")
    print("  Optimized for Longform Generation")
    print("=" * 50)
    print()
    print(f"  Mode:   {mode}")
    if gpu_name:
        print(f"  GPU:    {gpu_name}")
        print(f"  CUDA:   {torch.version.cuda}")
        print(f"  VRAM:   {gpu_info.get('total_gb', 0):.1f}GB total, {gpu_info.get('free_gb', 0):.1f}GB free")
    print()
    print(f"  URL:    http://localhost:{settings.PORT}")
    print(f"  Docs:   http://localhost:{settings.PORT}/docs")
    print()
    print("  New endpoints:")
    print("    /generate/longform/v2  - Optimized longform generation")
    print("    /status/detailed       - Detailed server status")
    print("    /test/all              - Run all tests")
    print()
    print("  Press Ctrl+C to stop")
    print()

    # Start server with optimized settings
    import uvicorn

    config = uvicorn.Config(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
        log_level="info",
        workers=1,  # GPU 모델은 단일 워커 권장
        timeout_keep_alive=120,  # 긴 요청 대비 (2분)
        limit_concurrency=10,  # 동시 요청 제한
        access_log=True,
    )

    server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":
    main()
