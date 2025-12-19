"""
TTS Engine with VRAM management and RTX 5070 compatibility
"""
import gc
import time
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

# Import torch conditionally
TORCH_AVAILABLE = False
CUDA_AVAILABLE = False

try:
    import torch
    import torchaudio as ta
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    logger.warning("PyTorch not available")

# Import settings
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from app.config import settings


class TTSEngine:
    """Singleton TTS Engine with VRAM management"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.model = None
        self.model_type = None
        self.device = settings.DEVICE
        self.sample_rate = 24000
        self._initialized = True
        logger.info(f"TTS Engine initialized. Device: {self.device}")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def get_status(self) -> Dict[str, Any]:
        """Get engine status including VRAM usage"""
        vram_used = None
        vram_total = None
        vram_percent = None

        if TORCH_AVAILABLE and CUDA_AVAILABLE:
            try:
                vram_used = torch.cuda.memory_allocated() / 1024 / 1024
                vram_total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
                vram_percent = (vram_used / vram_total) * 100 if vram_total > 0 else 0
            except Exception as e:
                logger.warning(f"VRAM status error: {e}")

        return {
            "loaded": self.is_loaded,
            "model_type": self.model_type,
            "device": self.device,
            "vram_used_mb": round(vram_used, 2) if vram_used else None,
            "vram_total_mb": round(vram_total, 2) if vram_total else None,
            "vram_percent": round(vram_percent, 2) if vram_percent else None
        }

    def load(self, multilingual: bool = True) -> Dict[str, Any]:
        """Load model to GPU/CPU"""
        if self.is_loaded:
            return {"status": "already_loaded", **self.get_status()}

        if not TORCH_AVAILABLE:
            return {"status": "error", "error": "PyTorch not installed"}

        start = time.time()
        logger.info(f"Loading model on {self.device}...")

        try:
            if multilingual:
                # 다국어 모델 (한국어, 영어, 일본어, 중국어 등 지원)
                from chatterbox import ChatterboxMultilingualTTS
                self.model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
                self.model_type = "multilingual"
                logger.info("Loaded ChatterboxMultilingualTTS (supports language_id)")
            else:
                # 영어 전용 모델
                from chatterbox.tts import ChatterboxTTS
                self.model = ChatterboxTTS.from_pretrained(device=self.device)
                self.model_type = "english"
                logger.info("Loaded ChatterboxTTS (English only)")

            self.sample_rate = self.model.sr

            load_time = time.time() - start
            logger.info(f"Model loaded in {load_time:.1f}s. Sample rate: {self.sample_rate}")

            return {
                "status": "loaded",
                "load_time_seconds": round(load_time, 2),
                **self.get_status()
            }
        except Exception as e:
            logger.error(f"Load failed: {e}")
            import traceback
            traceback.print_exc()
            return {"status": "error", "error": str(e)}

    def unload(self) -> Dict[str, Any]:
        """Unload model and free VRAM"""
        if not self.is_loaded:
            return {"status": "not_loaded", "vram_freed_mb": 0}

        vram_before = 0
        if TORCH_AVAILABLE and CUDA_AVAILABLE:
            try:
                vram_before = torch.cuda.memory_allocated() / 1024 / 1024
            except:
                pass

        logger.info(f"Unloading model... VRAM before: {vram_before:.1f}MB")

        # Delete model
        del self.model
        self.model = None
        self.model_type = None

        # Force garbage collection
        gc.collect()

        # Clear CUDA cache
        if TORCH_AVAILABLE and CUDA_AVAILABLE:
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except:
                pass

        vram_after = 0
        if TORCH_AVAILABLE and CUDA_AVAILABLE:
            try:
                vram_after = torch.cuda.memory_allocated() / 1024 / 1024
            except:
                pass

        freed = vram_before - vram_after
        logger.info(f"Model unloaded. Freed: {freed:.1f}MB")

        return {
            "status": "unloaded",
            "vram_freed_mb": round(freed, 2)
        }

    def generate(
        self,
        text: str,
        language: str = "ko",
        voice_ref: Optional[str] = None,
        cfg_weight: Optional[float] = None,
        exaggeration: Optional[float] = None,
        speed: float = 1.0,
        seed: int = 42
    ) -> Tuple[any, float]:
        """Generate TTS audio"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")

        # Get language preset
        preset = settings.LANGUAGE_PRESETS.get(language, {})
        cfg = cfg_weight if cfg_weight is not None else preset.get("cfg_weight", 0.5)
        exag = exaggeration if exaggeration is not None else preset.get("exaggeration", 0.5)

        logger.info(f"Generating: lang={language}, cfg={cfg}, exag={exag}, speed={speed}")

        # Set seed for reproducibility
        torch.manual_seed(seed)
        if CUDA_AVAILABLE:
            torch.cuda.manual_seed(seed)

        # Find voice reference
        voice_path = None
        if voice_ref and voice_ref != "default":
            voice_path = self._find_voice(voice_ref, language)
            if voice_path:
                logger.info(f"Using voice: {voice_path}")

        # Generate - 다국어 모델과 영어 전용 모델 분기
        try:
            is_multilingual = self.model_type == "multilingual"
            logger.info(f"Model type: {self.model_type}, is_multilingual: {is_multilingual}")

            if is_multilingual:
                # ChatterboxMultilingualTTS - language_id 지원
                wav = self.model.generate(
                    text,
                    language_id=language,
                    audio_prompt_path=voice_path,
                    exaggeration=exag,
                    cfg_weight=cfg
                )
            else:
                # ChatterboxTTS - 영어 전용 (language_id 없음)
                wav = self.model.generate(
                    text,
                    audio_prompt_path=voice_path,
                    exaggeration=exag,
                    cfg_weight=cfg
                )
        except Exception as e:
            logger.error(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            raise

        # Squeeze if needed
        if wav.dim() > 1:
            wav = wav.squeeze(0)

        # Adjust speed
        if speed != 1.0:
            wav = self._adjust_speed(wav, speed)

        duration = wav.shape[-1] / self.sample_rate
        logger.info(f"Generated: {duration:.2f}s")

        return wav, duration

    def _find_voice(self, voice_ref: str, language: str) -> Optional[str]:
        """Find voice reference file"""
        # Absolute path
        if Path(voice_ref).is_absolute() and Path(voice_ref).exists():
            return voice_ref

        # Language directory first
        lang_dir = settings.VOICES_DIR / language
        if lang_dir.exists():
            for ext in [".wav", ""]:
                path = lang_dir / f"{voice_ref}{ext}"
                if path.exists():
                    return str(path)

        # All language directories
        for subdir in settings.VOICES_DIR.iterdir():
            if subdir.is_dir():
                for ext in [".wav", ""]:
                    path = subdir / f"{voice_ref}{ext}"
                    if path.exists():
                        return str(path)

        logger.warning(f"Voice not found: {voice_ref}")
        return None

    def _adjust_speed(self, wav, speed: float):
        """Adjust playback speed via resampling"""
        if speed == 1.0 or not TORCH_AVAILABLE:
            return wav

        new_sr = int(self.sample_rate * speed)

        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        resampler = ta.transforms.Resample(new_sr, self.sample_rate).to(wav.device)
        result = resampler(wav)

        if result.dim() > 1:
            result = result.squeeze(0)

        return result

    def save_audio(self, wav, output_path: str) -> str:
        """Save audio to file using soundfile (bypasses torchcodec issue)"""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available")

        import soundfile as sf
        import numpy as np

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to numpy
        if wav.dim() > 1:
            wav = wav.squeeze(0)
        wav_np = wav.cpu().numpy()

        # Normalize to [-1, 1] if needed
        if wav_np.max() > 1.0 or wav_np.min() < -1.0:
            wav_np = wav_np / max(abs(wav_np.max()), abs(wav_np.min()))

        # Save using soundfile (no torchcodec dependency)
        sf.write(str(output_path), wav_np, self.sample_rate)

        logger.info(f"Saved: {output_path}")
        return str(output_path)


# Singleton instance
tts_engine = TTSEngine()
