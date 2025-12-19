"""
Chatterbox TTS Server Configuration
RTX 5070 (sm_120) support with PyTorch cu128
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings

# ============================================================
# Device Configuration
# ============================================================

FORCE_CPU = os.environ.get("FORCE_CPU", "0").lower() in ("1", "true", "yes")
DEVICE = "cpu"

if not FORCE_CPU:
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            print(f"[Config] GPU: {device_name}")
            print(f"[Config] CUDA: {cuda_version}")
            DEVICE = "cuda"
        else:
            print("[Config] CUDA not available, using CPU")
    except Exception as e:
        print(f"[Config] GPU check failed: {e}, using CPU")

print(f"[Config] Device: {DEVICE}")

# ============================================================
# Settings Class
# ============================================================

class Settings(BaseSettings):
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8100

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    VOICES_DIR: Path = BASE_DIR / "voices"
    OUTPUT_DIR: Path = BASE_DIR / "output"

    # Device
    DEVICE: str = DEVICE

    # Model
    MODEL_SAMPLE_RATE: int = 24000

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

# Create directories
settings.VOICES_DIR.mkdir(parents=True, exist_ok=True)
settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Create language subdirectories
for lang in ["ko", "en", "ja", "zh", "es", "fr", "de", "pt"]:
    (settings.VOICES_DIR / lang).mkdir(exist_ok=True)

print(f"[Config] Voices dir: {settings.VOICES_DIR}")
print(f"[Config] Output dir: {settings.OUTPUT_DIR}")
