"""
SDPA Patch - Chatterbox TTS
This file MUST be imported before any other modules.

Usage:
    import sdpa_patch  # First import!
    from chatterbox.tts import ChatterboxTTS
    ...
"""
import os
import sys

def apply_sdpa_patch():
    """
    Completely disable SDPA and force eager attention.
    This fixes the 'output_attentions attribute is not supported' error.
    """

    # Environment variables
    os.environ["TORCH_SDPA_ENABLED"] = "0"
    os.environ["ATTN_BACKEND"] = "eager"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # PyTorch SDPA settings
    try:
        import torch
        if torch.cuda.is_available():
            if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
                torch.backends.cuda.enable_flash_sdp(False)
            if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
                torch.backends.cuda.enable_mem_efficient_sdp(False)
            if hasattr(torch.backends.cuda, 'enable_math_sdp'):
                torch.backends.cuda.enable_math_sdp(True)
    except ImportError:
        pass

    # Transformers patches
    try:
        import transformers
        from transformers import PretrainedConfig
        from transformers.modeling_utils import PreTrainedModel

        # Disable SDPA availability check
        transformers.utils.is_torch_sdpa_available = lambda: False
        if hasattr(transformers.utils, 'import_utils'):
            transformers.utils.import_utils.is_torch_sdpa_available = lambda: False

        # Patch PretrainedConfig.__init__
        original_config_init = PretrainedConfig.__init__
        def patched_config_init(self, **kwargs):
            kwargs.pop('attn_implementation', None)
            kwargs['attn_implementation'] = 'eager'
            original_config_init(self, **kwargs)
        PretrainedConfig.__init__ = patched_config_init

        # Patch PreTrainedModel._autoset_attn_implementation
        if hasattr(PreTrainedModel, '_autoset_attn_implementation'):
            def patched_autoset(cls, config, *args, **kwargs):
                config._attn_implementation = 'eager'
                return config
            PreTrainedModel._autoset_attn_implementation = classmethod(patched_autoset)

        # Patch PreTrainedModel.from_pretrained
        original_model_from_pretrained = PreTrainedModel.from_pretrained.__func__

        @classmethod
        def patched_model_from_pretrained(cls, *args, **kwargs):
            kwargs['attn_implementation'] = 'eager'
            kwargs.pop('output_attentions', None)
            return original_model_from_pretrained(cls, *args, **kwargs)

        PreTrainedModel.from_pretrained = patched_model_from_pretrained

        print("[SDPA PATCH] Successfully applied - using eager attention")
        return True

    except Exception as e:
        print(f"[SDPA PATCH] Warning: {e}")
        return False


# Auto-apply on import
_patch_applied = apply_sdpa_patch()


def get_sdpa_status():
    """Check current SDPA status"""
    status = {
        "patch_applied": _patch_applied,
        "env_vars": {
            "TORCH_SDPA_ENABLED": os.environ.get("TORCH_SDPA_ENABLED"),
            "ATTN_BACKEND": os.environ.get("ATTN_BACKEND"),
        }
    }

    try:
        import torch
        if torch.cuda.is_available():
            status["cuda"] = {
                "flash_sdp": torch.backends.cuda.flash_sdp_enabled() if hasattr(torch.backends.cuda, 'flash_sdp_enabled') else None,
                "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled() if hasattr(torch.backends.cuda, 'mem_efficient_sdp_enabled') else None,
                "math_sdp": torch.backends.cuda.math_sdp_enabled() if hasattr(torch.backends.cuda, 'math_sdp_enabled') else None,
            }
    except:
        pass

    return status


if __name__ == "__main__":
    print("SDPA Patch Status:")
    import json
    print(json.dumps(get_sdpa_status(), indent=2))
