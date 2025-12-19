"""
Chatterbox TTS FastAPI Application
SDPA Patched Version
"""

# ============================================================
# SDPA PATCH (MUST BE BEFORE ALL OTHER IMPORTS!)
# ============================================================
import os
os.environ["TORCH_SDPA_ENABLED"] = "0"
os.environ["ATTN_BACKEND"] = "eager"

import torch
if torch.cuda.is_available():
    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, 'enable_math_sdp'):
        torch.backends.cuda.enable_math_sdp(True)

try:
    import transformers
    transformers.utils.is_torch_sdpa_available = lambda: False

    from transformers import PretrainedConfig
    from transformers.modeling_utils import PreTrainedModel

    _orig_from_pretrained = PreTrainedModel.from_pretrained.__func__
    @classmethod
    def _patched_from_pretrained(cls, *args, **kwargs):
        kwargs['attn_implementation'] = 'eager'
        kwargs.pop('output_attentions', None)
        return _orig_from_pretrained(cls, *args, **kwargs)
    PreTrainedModel.from_pretrained = _patched_from_pretrained

    print("[main.py] SDPA patch applied")
except Exception as e:
    print(f"[main.py] SDPA patch warning: {e}")

# ============================================================
# Standard Imports
# ============================================================
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from pathlib import Path
import uuid
import gc
import subprocess
import random
import time

from app.config import settings
from app.gpu_optimizer import GPUOptimizer
from app.batch_processor import BatchTTSProcessor, get_batch_processor, reset_batch_processor
from app.audio_combiner import StreamingAudioCombiner, get_audio_combiner
from app.text_normalizer import normalize_korean_text

# 서버 시작 시간 기록
server_start_time = time.time()

# 성능 통계
performance_stats = {
    "avg_chunk_time": 0.0,
    "total_generated": 0,
    "realtime_factor": 0.0
}

# ============================================================
# FastAPI App
# ============================================================

app = FastAPI(
    title="Chatterbox TTS API",
    description="Text-to-Speech API with voice cloning support",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Startup Event - GPU Optimization
# ============================================================

@app.on_event("startup")
async def startup_event():
    """서버 시작 시 최적화 설정"""
    print("\n" + "=" * 50)
    print("  Chatterbox TTS Server v2.0")
    print("  Optimized for Longform Generation")
    print("=" * 50)

    # GPU 최적화 적용
    GPUOptimizer.optimize_for_inference()

    # GPU 정보 출력
    gpu_info = GPUOptimizer.get_memory_info()
    if gpu_info.get("available"):
        print(f"  GPU: {gpu_info.get('device', 'Unknown')}")
        print(f"  VRAM: {gpu_info.get('total_gb', 0):.1f}GB")
    else:
        print("  GPU: Not available (using CPU)")

    print("=" * 50 + "\n")

# ============================================================
# Global State
# ============================================================

model_state = {
    "loaded": False,
    "model": None,
    "device": settings.DEVICE
}

# ============================================================
# Language Presets
# ============================================================

LANGUAGE_PRESETS = {
    "ko": {"cfg_weight": 0.3, "exaggeration": 0.5, "speed": 0.9, "name": "Korean", "flag": "KR"},
    "en": {"cfg_weight": 0.5, "exaggeration": 0.5, "speed": 1.0, "name": "English", "flag": "US"},
    "ja": {"cfg_weight": 0.3, "exaggeration": 0.5, "speed": 0.9, "name": "Japanese", "flag": "JP"},
    "zh": {"cfg_weight": 0.3, "exaggeration": 0.5, "speed": 0.9, "name": "Chinese", "flag": "CN"},
    "es": {"cfg_weight": 0.5, "exaggeration": 0.5, "speed": 1.0, "name": "Spanish", "flag": "ES"},
    "fr": {"cfg_weight": 0.5, "exaggeration": 0.5, "speed": 1.0, "name": "French", "flag": "FR"},
    "de": {"cfg_weight": 0.5, "exaggeration": 0.5, "speed": 1.0, "name": "German", "flag": "DE"},
    "pt": {"cfg_weight": 0.5, "exaggeration": 0.5, "speed": 1.0, "name": "Portuguese", "flag": "BR"},
}

# ============================================================
# Voice Configuration
# ============================================================

import json

def load_voices_config():
    """Load voice metadata from voices.json"""
    voices_file = settings.VOICES_DIR / "voices.json"
    if voices_file.exists():
        try:
            with open(voices_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARNING] Failed to load voices.json: {e}")
    return {}

VOICES_CONFIG = load_voices_config()

# ============================================================
# Emotion Tags (Chatterbox 지원)
# ============================================================

EMOTION_TAGS = {
    "laugh": {"tag": "[laugh]", "description": "웃음 소리", "icon": "😂"},
    "chuckle": {"tag": "[chuckle]", "description": "낮은 웃음", "icon": "😄"},
    "cough": {"tag": "[cough]", "description": "기침 소리", "icon": "😷"},
    "sigh": {"tag": "[sigh]", "description": "한숨", "icon": "😔"},
    "gasp": {"tag": "[gasp]", "description": "헐떡임/놀람", "icon": "😲"},
    "hmm": {"tag": "[hmm]", "description": "음... (생각)", "icon": "🤔"},
    "uh": {"tag": "[uh]", "description": "어... (망설임)", "icon": "😐"},
    "um": {"tag": "[um]", "description": "음... (망설임)", "icon": "🤨"},
    "clear_throat": {"tag": "[clears throat]", "description": "목 가다듬기", "icon": "😤"},
    "sniff": {"tag": "[sniff]", "description": "코 훌쩍임", "icon": "🤧"}
}

# ============================================================
# Pydantic Models
# ============================================================

class TTSSettings(BaseModel):
    language: str = "ko"
    voice_name: Optional[str] = None
    voice_id: Optional[str] = None  # 새 음성 ID 필드
    voice_ref_path: Optional[str] = None  # 직접 경로 지정
    speed: float = 1.0
    cfg_weight: Optional[float] = None
    exaggeration: Optional[float] = None
    temperature: Optional[float] = None
    seed: Optional[int] = None
    repetition_penalty: Optional[float] = 1.1  # 반복 패널티 (낮을수록 반복 허용, 긴 텍스트는 1.0~1.1)

class TTSRequest(BaseModel):
    text: str
    settings: TTSSettings = TTSSettings()

class LongformScene(BaseModel):
    id: str
    text: str
    voice_name: Optional[str] = None
    voice_id: Optional[str] = None

class LongformRequest(BaseModel):
    scenes: List[LongformScene]
    settings: TTSSettings = TTSSettings()
    generate_srt: bool = True
    normalize_audio: bool = True
    crossfade_ms: int = 100

# Batch TTS 요청
class BatchTTSItem(BaseModel):
    text: str
    voice_id: Optional[str] = None
    language: str = "ko"
    exaggeration: Optional[float] = None

class BatchTTSRequest(BaseModel):
    items: List[BatchTTSItem]
    settings: TTSSettings = TTSSettings()

# ============================================================
# Health & Status Endpoints
# ============================================================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": settings.DEVICE
    }


@app.get("/check-deps")
async def check_dependencies():
    """
    속도 조절 관련 의존성 확인

    ffmpeg, soundfile, librosa 설치 상태 및 버전 확인
    """
    deps = {}

    # ffmpeg 확인
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            deps["ffmpeg"] = {"installed": True, "version": version_line}
        else:
            deps["ffmpeg"] = {"installed": False, "error": result.stderr}
    except FileNotFoundError:
        deps["ffmpeg"] = {"installed": False, "error": "ffmpeg not found in PATH"}
    except Exception as e:
        deps["ffmpeg"] = {"installed": False, "error": str(e)}

    # soundfile 확인
    try:
        import soundfile as sf
        deps["soundfile"] = {"installed": True, "version": sf.__version__}
    except ImportError:
        deps["soundfile"] = {"installed": False, "error": "pip install soundfile"}
    except Exception as e:
        deps["soundfile"] = {"installed": False, "error": str(e)}

    # librosa 확인
    try:
        import librosa
        deps["librosa"] = {"installed": True, "version": librosa.__version__}
    except ImportError:
        deps["librosa"] = {"installed": False, "error": "pip install librosa"}
    except Exception as e:
        deps["librosa"] = {"installed": False, "error": str(e)}

    # torchaudio sox 확인
    try:
        import torchaudio
        # sox 사용 가능 여부 확인
        try:
            wav = torch.zeros(1, 1000)
            effects = [["tempo", "1.0"]]
            torchaudio.sox_effects.apply_effects_tensor(wav, 24000, effects)
            deps["torchaudio_sox"] = {"installed": True, "version": torchaudio.__version__}
        except Exception as e:
            deps["torchaudio_sox"] = {"installed": True, "sox_error": str(e)}
    except ImportError:
        deps["torchaudio_sox"] = {"installed": False, "error": "pip install torchaudio"}

    # 권장 사항
    recommendations = []
    if not deps.get("ffmpeg", {}).get("installed"):
        recommendations.append("ffmpeg 설치 권장: 최고 품질 속도 조절을 위해 필요")
    if not deps.get("soundfile", {}).get("installed"):
        recommendations.append("soundfile 설치 필요: pip install soundfile")

    return {
        "dependencies": deps,
        "recommendations": recommendations,
        "speed_quality_order": [
            "1. ffmpeg atempo (최고 품질)",
            "2. sox tempo -s (음성 최적화)",
            "3. librosa (최적화 파라미터)"
        ]
    }

@app.get("/status")
async def get_status():
    """Get server and model status"""
    vram_used, vram_total = None, None

    try:
        import torch
        if torch.cuda.is_available():
            vram_used = torch.cuda.memory_allocated() / 1024 / 1024
            vram_total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
    except:
        pass

    return {
        "loaded": model_state["loaded"],
        "device": model_state["device"],
        "vram_used_mb": round(vram_used, 2) if vram_used else None,
        "vram_total_mb": round(vram_total, 2) if vram_total else None,
    }

# ============================================================
# Model Management
# ============================================================

def check_chatterbox_params():
    """
    Chatterbox generate() 지원 파라미터 확인 (디버깅용)
    서버 시작 시 호출하여 어떤 파라미터가 지원되는지 로그 출력
    """
    try:
        import inspect

        print("\n" + "=" * 60)
        print("[Debug] Checking Chatterbox TTS parameters...")
        print("=" * 60)

        # ChatterboxMultilingualTTS 확인
        try:
            from chatterbox import ChatterboxMultilingualTTS
            sig = inspect.signature(ChatterboxMultilingualTTS.generate)
            print("\n📌 ChatterboxMultilingualTTS.generate() parameters:")
            for name, param in sig.parameters.items():
                default = param.default if param.default != inspect.Parameter.empty else "(required)"
                print(f"  - {name}: {default}")
        except Exception as e:
            print(f"  ChatterboxMultilingualTTS not available: {e}")

        # ChatterboxTTS 확인
        try:
            from chatterbox.tts import ChatterboxTTS
            sig = inspect.signature(ChatterboxTTS.generate)
            print("\n📌 ChatterboxTTS.generate() parameters:")
            for name, param in sig.parameters.items():
                default = param.default if param.default != inspect.Parameter.empty else "(required)"
                print(f"  - {name}: {default}")
        except Exception as e:
            print(f"  ChatterboxTTS not available: {e}")

        print("=" * 60 + "\n")

    except Exception as e:
        print(f"[Debug] Parameter check failed: {e}")


# 서버 시작 시 파라미터 확인
check_chatterbox_params()


@app.post("/load")
async def load_model(multilingual: bool = True):
    """Load the TTS model - 다국어 모델 기본 사용"""
    if model_state["loaded"]:
        return {"status": "already_loaded", "device": model_state["device"], "multilingual": model_state.get("multilingual", False)}

    try:
        # SDPA 비활성화 (attention 호환성 문제 해결)
        import torch
        if torch.cuda.is_available():
            if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
                torch.backends.cuda.enable_flash_sdp(False)
            if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
                torch.backends.cuda.enable_mem_efficient_sdp(False)
            if hasattr(torch.backends.cuda, 'enable_math_sdp'):
                torch.backends.cuda.enable_math_sdp(True)

        try:
            import transformers
            transformers.utils.is_torch_sdpa_available = lambda: False
        except:
            pass

        mode = "multilingual" if multilingual else "english-only"
        print(f"[API] Loading {mode} model on {settings.DEVICE}...")

        if multilingual:
            # 다국어 모델 (한국어, 영어, 일본어, 중국어 등 지원)
            from chatterbox import ChatterboxMultilingualTTS
            model = ChatterboxMultilingualTTS.from_pretrained(device=settings.DEVICE)
            print(f"[API] Loaded ChatterboxMultilingualTTS (supports language_id)")
        else:
            # 영어 전용 모델
            from chatterbox.tts import ChatterboxTTS
            model = ChatterboxTTS.from_pretrained(device=settings.DEVICE)
            print(f"[API] Loaded ChatterboxTTS (English only)")

        model_state["model"] = model
        model_state["loaded"] = True
        model_state["device"] = settings.DEVICE
        model_state["multilingual"] = multilingual

        print(f"[API] Model loaded successfully! (multilingual={multilingual})")

        return {
            "status": "loaded",
            "device": settings.DEVICE,
            "multilingual": multilingual
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[API] Model loading failed: {e}")
        return {
            "status": "error",
            "error": str(e)
        }

@app.post("/unload")
async def unload_model():
    """Unload model and free memory"""
    if not model_state["loaded"]:
        return {"status": "not_loaded"}

    try:
        del model_state["model"]
        model_state["model"] = None
        model_state["loaded"] = False

        gc.collect()

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass

        return {"status": "unloaded"}
    except Exception as e:
        return {"status": "error", "error": str(e)}

# ============================================================
# Languages & Presets
# ============================================================

@app.get("/languages")
async def get_languages():
    """Get supported languages"""
    return list(LANGUAGE_PRESETS.keys())

@app.get("/presets")
async def get_all_presets():
    """Get all language presets"""
    return LANGUAGE_PRESETS

@app.get("/presets/{language}")
async def get_preset(language: str):
    """Get preset for specific language"""
    if language not in LANGUAGE_PRESETS:
        return LANGUAGE_PRESETS.get("en")
    return LANGUAGE_PRESETS[language]

# ============================================================
# Voice Management (확장)
# ============================================================

def get_voice_path(voice_id: str) -> Optional[str]:
    """voice_id로 음성 파일 경로 찾기"""
    if not voice_id:
        return None

    # voices.json에서 검색
    for lang_data in VOICES_CONFIG.values():
        for voice in lang_data.get("voices", []):
            if voice.get("id") == voice_id:
                file_path = settings.VOICES_DIR / voice.get("file", "")
                if file_path.exists():
                    return str(file_path)

    # custom 폴더에서 검색
    custom_dir = settings.VOICES_DIR / "custom"
    if custom_dir.exists():
        for f in custom_dir.glob("*.wav"):
            if voice_id in f.stem:
                return str(f)

    return None


@app.get("/voices")
async def list_all_voices():
    """모든 음성 목록 (메타데이터 포함)"""
    # voices.json 데이터 반환
    if VOICES_CONFIG:
        return {
            "config": VOICES_CONFIG,
            "total_languages": len(VOICES_CONFIG),
            "source": "voices.json"
        }

    # fallback: 폴더 스캔
    voices = []
    for lang_dir in settings.VOICES_DIR.iterdir():
        if lang_dir.is_dir() and lang_dir.name != "custom":
            for audio_file in lang_dir.glob("*.wav"):
                voices.append({
                    "id": f"{lang_dir.name}_{audio_file.stem}",
                    "name": audio_file.stem.replace("_", " ").title(),
                    "gender": "unknown",
                    "language": lang_dir.name,
                    "file": f"{lang_dir.name}/{audio_file.name}",
                    "sample_url": f"/preview/voices/{lang_dir.name}/{audio_file.name}"
                })

    return {"voices": voices, "total": len(voices), "source": "folder_scan"}


@app.get("/voices/{language}")
async def list_voices_by_language(language: str):
    """특정 언어의 음성 목록"""
    if language in VOICES_CONFIG:
        lang_data = VOICES_CONFIG[language]
        voices = lang_data.get("voices", [])

        # 파일 존재 여부 확인 및 sample_url 추가
        for voice in voices:
            file_path = settings.VOICES_DIR / voice.get("file", "")
            voice["available"] = file_path.exists()
            voice["sample_url"] = f"/preview/voices/{voice.get('file', '')}"

        return {
            "language": language,
            "language_name": lang_data.get("language_name", language),
            "flag": lang_data.get("flag", ""),
            "voices": voices,
            "total": len(voices)
        }

    # fallback
    voices = []
    lang_dir = settings.VOICES_DIR / language
    if lang_dir.exists():
        for audio_file in lang_dir.glob("*.wav"):
            voices.append({
                "id": f"{language}_{audio_file.stem}",
                "name": audio_file.stem.replace("_", " ").title(),
                "gender": "unknown",
                "file": f"{language}/{audio_file.name}",
                "available": True
            })

    return {"language": language, "voices": voices, "total": len(voices)}


@app.get("/voices/{language}/{gender}")
async def list_voices_by_gender(language: str, gender: str):
    """성별로 필터링된 음성 목록"""
    if language not in VOICES_CONFIG:
        return {"language": language, "gender": gender, "voices": [], "total": 0}

    voices = VOICES_CONFIG[language].get("voices", [])
    filtered = [v for v in voices if v.get("gender") == gender]

    return {
        "language": language,
        "gender": gender,
        "voices": filtered,
        "total": len(filtered)
    }


@app.get("/voices/custom/list")
async def list_custom_voices():
    """사용자 업로드 음성 목록"""
    custom_dir = settings.VOICES_DIR / "custom"
    voices = []

    if custom_dir.exists():
        for audio_file in custom_dir.glob("*.wav"):
            voices.append({
                "id": f"custom_{audio_file.stem}",
                "name": audio_file.stem,
                "file": f"custom/{audio_file.name}",
                "sample_url": f"/preview/voices/custom/{audio_file.name}"
            })

    return {"voices": voices, "total": len(voices)}


@app.post("/voices/upload")
async def upload_voice(
    file: UploadFile = File(...),
    name: str = Form(...),
    language: str = Form("ko"),
    gender: str = Form("neutral"),
    description: str = Form("")
):
    """사용자 음성 파일 업로드 (Voice Cloning용)"""
    try:
        # 파일 형식 검증
        allowed_ext = ('.wav', '.mp3', '.ogg', '.flac', '.m4a')
        if not file.filename.lower().endswith(allowed_ext):
            raise HTTPException(400, f"지원 형식: {', '.join(allowed_ext)}")

        # custom 폴더에 저장
        custom_dir = settings.VOICES_DIR / "custom"
        custom_dir.mkdir(exist_ok=True)

        # 안전한 파일명 생성
        safe_name = "".join(c for c in name if c.isalnum() or c in "._- ").strip()
        if not safe_name:
            safe_name = f"voice_{uuid.uuid4().hex[:8]}"

        file_path = custom_dir / f"{language}_{safe_name}.wav"

        # 파일 저장
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        return {
            "success": True,
            "voice_id": f"custom_{safe_name}",
            "name": safe_name,
            "language": language,
            "gender": gender,
            "path": str(file_path),
            "sample_url": f"/preview/voices/custom/{file_path.name}",
            "message": f"음성 '{safe_name}'이 업로드되었습니다."
        }
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.delete("/voices/custom/{voice_name}")
async def delete_custom_voice(voice_name: str):
    """사용자 업로드 음성 삭제"""
    custom_dir = settings.VOICES_DIR / "custom"

    # 파일 찾기
    for audio_file in custom_dir.glob(f"*{voice_name}*.wav"):
        audio_file.unlink()
        return {"success": True, "deleted": str(audio_file)}

    raise HTTPException(404, f"음성 '{voice_name}'을 찾을 수 없습니다.")


# ============================================================
# Voice Analysis (자동 파라미터 추천)
# ============================================================

from app.voice_analyzer import analyze_voice as _analyze_voice


class VoiceAnalyzeRequest(BaseModel):
    audio_path: str  # 분석할 오디오 파일 경로


@app.post("/analyze_voice")
async def analyze_voice_endpoint(request: VoiceAnalyzeRequest):
    """
    Reference audio 분석 후 최적 파라미터 추천

    음성 특성 분석:
    - 피치 (F0): 높낮이, 변동성
    - 에너지: 볼륨, 강약
    - 발화 속도

    추천 파라미터:
    - exaggeration: 감정 표현 강도
    - cfg_weight: 원본 충실도
    - temperature: 출력 다양성
    - speed: 속도 조절
    """
    try:
        audio_path = request.audio_path

        # 경로 확인
        path = Path(audio_path)
        if not path.exists():
            # voice_id로 찾기 시도
            found_path = get_voice_path(audio_path)
            if found_path and Path(found_path).exists():
                audio_path = found_path
            else:
                return {
                    "success": False,
                    "error": f"Audio file not found: {audio_path}"
                }

        # 분석 실행
        result = _analyze_voice(audio_path)

        if result is None:
            return {
                "success": False,
                "error": "Analysis failed"
            }

        return {
            "success": True,
            **result
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e)
        }


@app.post("/voices/upload_and_analyze")
async def upload_and_analyze_voice(
    file: UploadFile = File(...),
    name: str = Form(...),
    language: str = Form("ko")
):
    """
    음성 파일 업로드 + 자동 분석 + 파라미터 추천

    1. 파일 업로드
    2. 음성 분석
    3. 최적 파라미터 추천
    """
    try:
        # 1. 파일 업로드
        allowed_ext = ('.wav', '.mp3', '.ogg', '.flac', '.m4a')
        if not file.filename.lower().endswith(allowed_ext):
            return {"success": False, "error": f"Supported formats: {', '.join(allowed_ext)}"}

        # custom 폴더에 저장
        custom_dir = settings.VOICES_DIR / "custom"
        custom_dir.mkdir(exist_ok=True)

        safe_name = "".join(c for c in name if c.isalnum() or c in "._- ").strip()
        if not safe_name:
            safe_name = f"voice_{uuid.uuid4().hex[:8]}"

        file_path = custom_dir / f"{language}_{safe_name}.wav"

        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        # 2. 음성 분석
        analysis_result = _analyze_voice(str(file_path))

        if analysis_result is None:
            # 분석 실패해도 업로드는 성공
            return {
                "success": True,
                "voice_id": f"custom_{safe_name}",
                "name": safe_name,
                "path": str(file_path),
                "analysis": None,
                "recommended": None,
                "message": f"Voice '{safe_name}' uploaded (analysis failed)"
            }

        # 3. 결과 반환
        return {
            "success": True,
            "voice_id": f"custom_{safe_name}",
            "name": safe_name,
            "language": language,
            "path": str(file_path),
            "sample_url": f"/preview/voices/custom/{file_path.name}",
            **analysis_result,
            "message": f"Voice '{safe_name}' uploaded and analyzed"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ============================================================
# Emotion Tags
# ============================================================

@app.get("/emotion-tags")
async def get_emotion_tags():
    """사용 가능한 감정 태그 목록"""
    return {
        "tags": EMOTION_TAGS,
        "usage": "텍스트에 [laugh], [sigh] 등을 삽입하면 해당 소리가 생성됩니다.",
        "example": "안녕하세요 [laugh] 오늘 기분이 좋네요.",
        "supported": True
    }


# ============================================================
# Batch Generation
# ============================================================

@app.post("/generate/batch")
async def generate_batch(request: BatchTTSRequest):
    """여러 텍스트 동시 생성"""
    if not model_state["loaded"]:
        raise HTTPException(400, "Model not loaded. Call POST /load first.")

    try:
        import soundfile as sf
        import numpy as np

        model = model_state["model"]
        is_multilingual = model_state.get("multilingual", False)
        results = []

        for i, item in enumerate(request.items):
            try:
                # voice path 찾기
                voice_path = get_voice_path(item.voice_id)
                language = item.language or request.settings.language

                # 텍스트 정규화 (숫자/영어 → 한국어)
                item_text = item.text
                if language == "ko":
                    item_text = normalize_korean_text(item_text)

                # 생성
                if is_multilingual:
                    wav = model.generate(
                        item_text,
                        language_id=language,
                        audio_prompt_path=voice_path,
                        exaggeration=item.exaggeration or 0.5
                    )
                else:
                    wav = model.generate(
                        item_text,
                        audio_prompt_path=voice_path,
                        exaggeration=item.exaggeration or 0.5
                    )

                # 오디오 끝 잡음 제거
                wav = clean_audio_end(wav, model.sr, trim_ms=100, fade_ms=50)

                # 저장
                filename = f"batch_{uuid.uuid4().hex[:8]}.wav"
                output_path = settings.OUTPUT_DIR / filename

                if wav.dim() > 1:
                    wav = wav.squeeze(0)
                wav_np = wav.cpu().numpy()
                sf.write(str(output_path), wav_np, model.sr)

                results.append({
                    "index": i,
                    "text": item.text[:50] + "..." if len(item.text) > 50 else item.text,
                    "success": True,
                    "audio_url": f"/download/{filename}",
                    "duration": wav.shape[-1] / model.sr
                })

            except Exception as e:
                results.append({
                    "index": i,
                    "text": item.text[:50] + "..." if len(item.text) > 50 else item.text,
                    "success": False,
                    "error": str(e)
                })

        success_count = sum(1 for r in results if r["success"])
        return {
            "results": results,
            "total": len(results),
            "success_count": success_count,
            "failed_count": len(results) - success_count
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}

# ============================================================
# 고품질 속도 조절 (피치 유지) - ffmpeg atempo 기반
# ============================================================

def adjust_speed_ffmpeg(wav: torch.Tensor, speed: float, sample_rate: int) -> Optional[torch.Tensor]:
    """
    ffmpeg atempo로 고품질 속도 조절 (피치 유지)

    ffmpeg atempo 필터:
    - 방송/영상 편집 업계 표준
    - 잡음 없이 깨끗한 속도 조절
    - 피치 완벽 유지

    Args:
        wav: 오디오 텐서
        speed: 속도 배율 (0.5 ~ 2.0)
        sample_rate: 샘플레이트

    Returns:
        속도 조절된 오디오 (고품질) 또는 None (실패 시)
    """
    import numpy as np

    try:
        import soundfile as sf
    except ImportError:
        print("[Speed] soundfile not installed")
        return None

    print(f"[Speed] Adjusting speed with ffmpeg atempo: {speed}x")

    # 텐서 → numpy
    device = wav.device
    if wav.dim() == 2:
        wav_np = wav.squeeze(0).cpu().numpy()
    else:
        wav_np = wav.cpu().numpy()

    wav_np = wav_np.astype(np.float32)

    # 임시 파일 생성
    temp_dir = Path("temp/speed")
    temp_dir.mkdir(parents=True, exist_ok=True)

    uid = uuid.uuid4().hex[:8]
    input_path = temp_dir / f"input_{uid}.wav"
    output_path = temp_dir / f"output_{uid}.wav"

    try:
        # 입력 파일 저장
        sf.write(str(input_path), wav_np, sample_rate)

        # atempo는 0.5 ~ 2.0 범위만 지원
        # 범위 밖이면 여러 번 적용
        atempo_filters = []
        remaining_speed = speed

        while remaining_speed > 2.0:
            atempo_filters.append("atempo=2.0")
            remaining_speed /= 2.0
        while remaining_speed < 0.5:
            atempo_filters.append("atempo=0.5")
            remaining_speed /= 0.5

        atempo_filters.append(f"atempo={remaining_speed:.4f}")
        filter_str = ",".join(atempo_filters)

        # ffmpeg 실행
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(input_path),
            "-filter:a", filter_str,
            "-ar", str(sample_rate),
            "-acodec", "pcm_f32le",  # float32 PCM
            str(output_path)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        if result.returncode != 0:
            print(f"[Speed] ffmpeg error: {result.stderr}")
            return None

        # 결과 로드
        wav_out, _ = sf.read(str(output_path), dtype='float32')
        wav_out = torch.from_numpy(wav_out).float().to(device)

        original_duration = len(wav_np) / sample_rate
        new_duration = len(wav_out) / sample_rate
        print(f"[Speed] ✅ ffmpeg atempo success: {original_duration:.2f}s → {new_duration:.2f}s")

        return wav_out

    except subprocess.TimeoutExpired:
        print("[Speed] ffmpeg timeout")
        return None
    except FileNotFoundError:
        print("[Speed] ffmpeg not found in PATH")
        return None
    except Exception as e:
        print(f"[Speed] ffmpeg error: {e}")
        return None

    finally:
        # 임시 파일 정리
        for p in [input_path, output_path]:
            try:
                if p.exists():
                    p.unlink()
            except:
                pass


def adjust_speed_sox(wav: torch.Tensor, speed: float, sample_rate: int) -> Optional[torch.Tensor]:
    """
    torchaudio sox tempo로 속도 조절 (음성 최적화)

    Args:
        wav: 오디오 텐서
        speed: 속도 배율
        sample_rate: 샘플레이트

    Returns:
        속도 조절된 오디오 또는 None (실패 시)
    """
    print(f"[Speed] Adjusting speed with sox tempo -s: {speed}x")

    try:
        import torchaudio

        device = wav.device
        if wav.dim() == 1:
            wav_2d = wav.unsqueeze(0)
        else:
            wav_2d = wav

        # tempo -s: speech optimized (음성에 최적화)
        effects = [["tempo", "-s", str(speed)]]
        wav_out, sr_out = torchaudio.sox_effects.apply_effects_tensor(
            wav_2d.cpu(), sample_rate, effects
        )

        original_duration = wav_2d.shape[-1] / sample_rate
        new_duration = wav_out.shape[-1] / sr_out
        print(f"[Speed] ✅ sox tempo success: {original_duration:.2f}s → {new_duration:.2f}s")

        return wav_out.squeeze(0).to(device)

    except Exception as e:
        print(f"[Speed] sox error: {e}")
        return None


def adjust_speed_librosa(wav: torch.Tensor, speed: float, sample_rate: int) -> Optional[torch.Tensor]:
    """
    librosa time_stretch 최적화 버전

    TTS 음성에 최적화된 파라미터 사용:
    - n_fft=1024 (기본 2048보다 작게 → 시간 해상도 향상)
    - hop_length=256 (n_fft/4)

    Args:
        wav: 오디오 텐서
        speed: 속도 배율
        sample_rate: 샘플레이트

    Returns:
        속도 조절된 오디오 또는 None (실패 시)
    """
    print(f"[Speed] Adjusting speed with librosa (optimized): {speed}x")

    try:
        import librosa
        import numpy as np

        device = wav.device
        if wav.dim() == 2:
            wav_np = wav.squeeze(0).cpu().numpy()
        else:
            wav_np = wav.cpu().numpy()

        wav_np = wav_np.astype(np.float32)

        # TTS 음성에 최적화된 파라미터
        n_fft = 1024  # 기본 2048보다 작게 (음성용)
        hop_length = n_fft // 4  # 256

        # STFT 기반 time stretch (더 세밀한 제어)
        stft = librosa.stft(wav_np, n_fft=n_fft, hop_length=hop_length)
        stft_stretched = librosa.phase_vocoder(stft, rate=speed, hop_length=hop_length)
        wav_stretched = librosa.istft(stft_stretched, hop_length=hop_length)

        wav_out = torch.from_numpy(wav_stretched.astype(np.float32)).to(device)

        original_duration = len(wav_np) / sample_rate
        new_duration = len(wav_stretched) / sample_rate
        print(f"[Speed] ✅ librosa optimized success: {original_duration:.2f}s → {new_duration:.2f}s")

        return wav_out

    except ImportError:
        print("[Speed] librosa not installed")
        return None
    except Exception as e:
        print(f"[Speed] librosa error: {e}")
        return None


def adjust_speed_preserve_pitch(wav: torch.Tensor, speed: float, sample_rate: int) -> torch.Tensor:
    """
    고품질 속도 조절 (피치 유지) - 여러 방법 시도

    우선순위:
    1. ffmpeg atempo (최고 품질, 업계 표준)
    2. sox tempo -s (음성 최적화)
    3. librosa (최적화 파라미터)
    4. 원본 반환 (실패 시)

    Args:
        wav: 오디오 텐서
        speed: 속도 배율 (0.5~2.0)
        sample_rate: 샘플레이트

    Returns:
        속도 조절된 오디오 (피치 유지)
    """
    if speed == 1.0:
        return wav

    # 속도 범위 제한 (0.5 ~ 2.0)
    original_speed = speed
    speed = max(0.5, min(2.0, speed))
    if original_speed != speed:
        print(f"[Speed] ⚠️ Speed clamped: {original_speed} → {speed}")

    print(f"[Speed] High quality speed adjustment: {speed}x (pitch preserved)")
    print(f"[Speed] Input shape: {wav.shape}, sample_rate: {sample_rate}")

    # 방법 1: ffmpeg atempo (최고 품질)
    result = adjust_speed_ffmpeg(wav, speed, sample_rate)
    if result is not None:
        return result

    # 방법 2: sox tempo -s (음성 최적화)
    result = adjust_speed_sox(wav, speed, sample_rate)
    if result is not None:
        return result

    # 방법 3: librosa (최적화 파라미터)
    result = adjust_speed_librosa(wav, speed, sample_rate)
    if result is not None:
        return result

    # 모든 방법 실패 - 원본 반환
    print("[Speed] ⚠️ All methods failed, returning original audio (no speed change)")
    return wav


# ============================================================
# Audio End Noise Removal (잡음 제거)
# ============================================================

def clean_audio_end(wav: torch.Tensor, sample_rate: int,
                    trim_ms: int = 100, fade_ms: int = 50) -> torch.Tensor:
    """
    오디오 끝부분 정리 (잡음 제거)

    Chatterbox TTS 또는 ffmpeg 처리 후 발생하는 끝부분 잡음 제거:
    - 지하철 지나가는 것 같은 "쉬익" 또는 "웅" 소리
    - 버퍼/패딩으로 인한 노이즈

    처리 순서:
    1. 끝부분 무음 제거 (trailing silence)
    2. 마지막 100ms 잘라내기 (노이즈 있는 부분)
    3. Fade out 적용 (부드러운 종료)

    Args:
        wav: 오디오 텐서
        sample_rate: 샘플레이트
        trim_ms: 끝에서 잘라낼 밀리초 (기본 100ms)
        fade_ms: fade out 적용할 밀리초 (기본 50ms)

    Returns:
        정리된 오디오
    """
    import numpy as np

    # 디바이스 저장
    device = wav.device

    # 1D로 변환
    if wav.dim() == 2:
        wav_np = wav.squeeze(0).cpu().numpy()
    else:
        wav_np = wav.cpu().numpy()

    wav_np = wav_np.astype(np.float32)
    original_len = len(wav_np)

    # ========== 1. 끝부분 무음 제거 (trailing silence) ==========
    # 진폭이 threshold 이하인 끝부분 제거
    threshold = 0.01
    abs_wav = np.abs(wav_np)
    non_silent = np.where(abs_wav > threshold)[0]

    if len(non_silent) > 0:
        last_sound = non_silent[-1]
        # 약간의 여유 (50ms)
        margin = int(sample_rate * 0.05)
        end_idx = min(last_sound + margin, len(wav_np))
        wav_np = wav_np[:end_idx]

    # ========== 2. 끝부분 잘라내기 (노이즈 있는 부분) ==========
    trim_samples = int(sample_rate * trim_ms / 1000)
    if trim_samples > 0 and len(wav_np) > trim_samples * 2:
        wav_np = wav_np[:-trim_samples]

    # ========== 3. Fade out 적용 (부드러운 종료) ==========
    fade_samples = int(sample_rate * fade_ms / 1000)
    if fade_samples > 0 and len(wav_np) > fade_samples:
        # 선형 fade out
        fade_curve = np.linspace(1.0, 0.0, fade_samples)
        wav_np[-fade_samples:] = wav_np[-fade_samples:] * fade_curve

    # 텐서로 변환
    wav_clean = torch.from_numpy(wav_np).float().to(device)

    reduction_ms = (original_len - len(wav_np)) / sample_rate * 1000
    print(f"[Clean] Audio cleaned: {original_len} → {len(wav_np)} samples ({reduction_ms:.0f}ms trimmed, {fade_ms}ms fade)")

    return wav_clean


# ============================================================
# Text Repetition Detection & Prevention (단어 반복 방지)
# ============================================================

import re
from typing import List, Tuple, Optional as TypingOptional

def detect_repetition(text: str, threshold: int = 2) -> List[Tuple[str, int]]:
    """
    텍스트에서 연속 반복되는 단어/구문 감지

    "사우디아라비아 사우디아라비아 사우디아라비아" → [("사우디아라비아", 3)]

    Args:
        text: 검사할 텍스트
        threshold: 반복 횟수 임계값 (이 이상이면 감지)

    Returns:
        [(반복된 단어, 반복 횟수), ...] 리스트
    """
    repetitions = []

    # 패턴 1: 연속 단어 반복 (공백으로 구분)
    # "안녕 안녕 안녕" → ("안녕", 3)
    words = text.split()
    i = 0
    while i < len(words):
        word = words[i]
        count = 1
        while i + count < len(words) and words[i + count] == word:
            count += 1
        if count >= threshold:
            repetitions.append((word, count))
        i += count

    # 패턴 2: 붙어있는 반복 (공백 없이)
    # "사우디아라비아사우디아라비아" → ("사우디아라비아", 2)
    # 한글 단어 3글자 이상 반복 감지
    pattern = r'([\uAC00-\uD7AF]{3,})\1+'
    for match in re.finditer(pattern, text):
        word = match.group(1)
        full_match = match.group(0)
        count = len(full_match) // len(word)
        if count >= threshold:
            # 이미 공백 반복으로 감지되지 않은 경우만 추가
            if not any(w == word for w, _ in repetitions):
                repetitions.append((word, count))

    # 패턴 3: 영어/숫자 반복
    pattern_en = r'(\b[A-Za-z0-9]{2,}\b)(\s+\1)+'
    for match in re.finditer(pattern_en, text):
        word = match.group(1)
        full_match = match.group(0)
        count = full_match.count(word)
        if count >= threshold:
            if not any(w == word for w, _ in repetitions):
                repetitions.append((word, count))

    if repetitions:
        print(f"[RepetitionDetect] Found {len(repetitions)} repeated patterns:")
        for word, count in repetitions:
            print(f"  - '{word}' x {count}")

    return repetitions


def clean_repeated_text(text: str, max_repeat: int = 1) -> str:
    """
    연속 반복되는 단어/구문을 max_repeat 횟수까지만 유지

    "사우디아라비아 사우디아라비아 사우디아라비아" → "사우디아라비아"
    "정말 정말 좋아요" → "정말 좋아요" (max_repeat=1)
    "정말 정말 좋아요" → "정말 정말 좋아요" (max_repeat=2)

    Args:
        text: 정리할 텍스트
        max_repeat: 최대 허용 반복 횟수 (기본 1 = 반복 제거)

    Returns:
        정리된 텍스트
    """
    original_text = text

    # 1. 공백으로 구분된 연속 반복 제거
    # "단어 단어 단어" → "단어"
    words = text.split()
    cleaned_words = []
    i = 0

    while i < len(words):
        word = words[i]
        count = 1
        while i + count < len(words) and words[i + count] == word:
            count += 1

        # max_repeat 횟수까지만 유지
        for _ in range(min(count, max_repeat)):
            cleaned_words.append(word)

        i += count

    text = ' '.join(cleaned_words)

    # 2. 붙어있는 반복 제거 (공백 없이)
    # "사우디아라비아사우디아라비아" → "사우디아라비아"
    # 한글 3글자 이상 반복
    def replace_korean_repeat(match):
        word = match.group(1)
        return word * max_repeat

    text = re.sub(r'([\uAC00-\uD7AF]{3,})\1+', replace_korean_repeat, text)

    # 3. 영어/숫자 붙어있는 반복
    def replace_en_repeat(match):
        word = match.group(1)
        return word * max_repeat

    text = re.sub(r'(\b[A-Za-z0-9]{2,})(\1)+', replace_en_repeat, text)

    if text != original_text:
        print(f"[CleanRepeat] Text cleaned:")
        print(f"  Before: {original_text[:80]}...")
        print(f"  After:  {text[:80]}...")

    return text


def preprocess_text_for_tts(text: str) -> str:
    """
    TTS 생성 전 텍스트 전처리

    1. 연속 반복 단어 제거
    2. 불필요한 공백 정리
    3. 특수문자 정리

    Args:
        text: 원본 텍스트

    Returns:
        전처리된 텍스트
    """
    if not text:
        return text

    original = text

    # 1. 연속 반복 단어 제거
    text = clean_repeated_text(text, max_repeat=1)

    # 2. 여러 공백을 하나로
    text = re.sub(r'\s+', ' ', text)

    # 3. 앞뒤 공백 제거
    text = text.strip()

    if text != original:
        print(f"[Preprocess] Text preprocessed: {len(original)} → {len(text)} chars")

    return text


# ============================================================
# Text Chunking for Long Text TTS (긴 텍스트 분할)
# ============================================================

def split_text_into_chunks(text: str, max_chars: int = 200) -> List[str]:
    """
    긴 텍스트를 TTS 생성에 적합한 크기로 분할

    Chatterbox TTS는 긴 텍스트에서 토큰 반복 감지로 인해
    강제 종료되는 문제가 있음. 문장 단위로 분할하여 해결.

    규칙:
    1. 문장 단위로 분할 (., !, ?, 。 등)
    2. 각 청크는 max_chars 이하
    3. 문장이 max_chars보다 길면 쉼표/공백으로 추가 분할

    Args:
        text: 원본 텍스트
        max_chars: 청크당 최대 문자 수 (기본 200자)

    Returns:
        분할된 텍스트 리스트
    """

    if len(text) <= max_chars:
        return [text]

    # 1. 문장 단위로 분할 (한국어/영어 문장 부호)
    sentence_pattern = r'(?<=[.!?。！？])\s*'
    sentences = re.split(sentence_pattern, text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # 문장 자체가 max_chars보다 긴 경우
        if len(sentence) > max_chars:
            # 현재 청크 저장
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            # 긴 문장을 쉼표/공백으로 추가 분할
            sub_parts = _split_long_sentence(sentence, max_chars)
            chunks.extend(sub_parts)

        # 현재 청크에 추가 가능한 경우
        elif len(current_chunk) + len(sentence) + 1 <= max_chars:
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence

        # 새 청크 시작
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence

    # 마지막 청크 저장
    if current_chunk:
        chunks.append(current_chunk.strip())

    print(f"[Chunk] Split {len(text)} chars into {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        preview = chunk[:50] + "..." if len(chunk) > 50 else chunk
        print(f"  [{i+1}] {len(chunk)} chars: {preview}")

    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    """
    긴 문장을 쉼표, 접속사, 공백 기준으로 분할
    """
    # 쉼표로 분할 시도
    parts = re.split(r'[,，、]\s*', sentence)

    result = []
    current = ""

    for part in parts:
        if len(part) > max_chars:
            # 여전히 길면 공백으로 분할
            words = part.split()
            for word in words:
                if len(current) + len(word) + 1 <= max_chars:
                    current = current + " " + word if current else word
                else:
                    if current:
                        result.append(current.strip())
                    current = word
        elif len(current) + len(part) + 2 <= max_chars:
            current = current + ", " + part if current else part
        else:
            if current:
                result.append(current.strip())
            current = part

    if current:
        result.append(current.strip())

    return result


def concatenate_audio_chunks(wavs: List[torch.Tensor], sample_rate: int,
                             silence_ms: int = 300) -> torch.Tensor:
    """
    여러 오디오 청크를 하나로 결합

    Args:
        wavs: 오디오 텐서 리스트
        sample_rate: 샘플레이트
        silence_ms: 청크 사이 무음 길이 (밀리초)

    Returns:
        결합된 오디오 텐서
    """

    if not wavs:
        raise ValueError("No audio chunks to concatenate")

    if len(wavs) == 1:
        return wavs[0]

    # 무음 생성 (청크 사이에 삽입)
    silence_samples = int(sample_rate * silence_ms / 1000)
    silence = torch.zeros(silence_samples)

    # 모든 청크를 1D로 변환
    flat_wavs = []
    for wav in wavs:
        if wav.dim() == 2:
            wav = wav.squeeze(0)
        flat_wavs.append(wav.cpu())

    # 결합 (청크 사이에 무음 삽입)
    result_parts = []
    for i, wav in enumerate(flat_wavs):
        result_parts.append(wav)
        if i < len(flat_wavs) - 1:  # 마지막이 아니면 무음 추가
            result_parts.append(silence)

    combined = torch.cat(result_parts, dim=0)

    print(f"[Concat] Combined {len(wavs)} chunks with {silence_ms}ms gaps, total {combined.shape[0]} samples")

    return combined


# ============================================================
# Audio Preprocessing for Voice Cloning
# ============================================================

import torchaudio
import torchaudio.transforms as T

def preprocess_reference_audio(audio_path: str, target_sr: int = 24000) -> str:
    """
    참조 오디오 전처리 (Voice Cloning 품질 향상)

    - 샘플레이트 통일 (24kHz - Chatterbox 기본값)
    - 모노 변환
    - 정규화
    - 적절한 길이로 조정 (3-10초 권장)

    Args:
        audio_path: 원본 오디오 경로
        target_sr: 목표 샘플레이트

    Returns:
        전처리된 오디오 경로 (실패 시 원본 반환)
    """
    try:
        # 오디오 로드
        wav, sr = torchaudio.load(audio_path)
        print(f"[Preprocess] Loaded: {audio_path}")
        print(f"[Preprocess] Original: {sr}Hz, shape={wav.shape}")

        # 스테레오 → 모노
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
            print(f"[Preprocess] Converted to mono")

        # 리샘플링
        if sr != target_sr:
            resampler = T.Resample(orig_freq=sr, new_freq=target_sr)
            wav = resampler(wav)
            print(f"[Preprocess] Resampled: {sr}Hz → {target_sr}Hz")

        # 정규화 (-1 ~ 1)
        max_val = wav.abs().max()
        if max_val > 0:
            wav = wav / (max_val + 1e-8)
            print(f"[Preprocess] Normalized (max was {max_val:.4f})")

        # 길이 조정 (3-10초, 최대 10초)
        max_samples = target_sr * 10  # 10초
        min_samples = target_sr * 3   # 3초

        if wav.shape[1] > max_samples:
            wav = wav[:, :max_samples]
            print(f"[Preprocess] Trimmed to 10 seconds")
        elif wav.shape[1] < min_samples:
            # 짧으면 반복해서 늘림
            repeats = (min_samples // wav.shape[1]) + 1
            wav = wav.repeat(1, repeats)[:, :min_samples]
            print(f"[Preprocess] Extended to 3 seconds (repeated)")

        # 임시 파일로 저장
        temp_dir = Path("temp/preprocessed")
        temp_dir.mkdir(parents=True, exist_ok=True)

        output_path = temp_dir / f"ref_{uuid.uuid4().hex[:8]}.wav"
        torchaudio.save(str(output_path), wav, target_sr)

        print(f"[Preprocess] Saved preprocessed: {output_path}")
        return str(output_path)

    except Exception as e:
        print(f"[Preprocess] Error (using original): {e}")
        return audio_path  # 실패 시 원본 반환


# ============================================================
# TTS Generation
# ============================================================

@app.post("/generate")
async def generate_tts(request: TTSRequest):
    """Generate TTS audio - ALL PARAMETERS APPLIED"""
    import random

    if not model_state["loaded"]:
        raise HTTPException(400, "Model not loaded. Call POST /load first.")

    try:
        import torch
        import torchaudio as ta
        import soundfile as sf
        import numpy as np

        model = model_state["model"]
        text = request.text
        s = request.settings

        # ========== 텍스트 검증 ==========
        if not text or not text.strip():
            print("[ERROR] Empty text received!")
            return {"success": False, "error": "Empty text"}

        # ========== 텍스트 전처리 (반복 단어 제거) ==========
        text = preprocess_text_for_tts(text)

        # ========== 파라미터 추출 (프리셋 적용) ==========
        preset = LANGUAGE_PRESETS.get(s.language, LANGUAGE_PRESETS["en"])

        language = s.language or "ko"

        # ========== 텍스트 정규화 (숫자/영어 → 한국어) ==========
        if language == "ko":
            original_text = text
            text = normalize_korean_text(text)
            if text != original_text:
                print(f"[Normalize] {original_text[:50]}... → {text[:50]}...")

        exag = s.exaggeration if s.exaggeration is not None else preset.get("exaggeration", 0.5)
        cfg = s.cfg_weight if s.cfg_weight is not None else preset.get("cfg_weight", 0.5)
        speed = s.speed if s.speed is not None else preset.get("speed", 1.0)
        temperature = s.temperature if s.temperature is not None else 0.8
        # 반복 패널티 (낮을수록 반복 허용, 긴 텍스트는 낮게!)
        rep_penalty = getattr(s, 'repetition_penalty', 1.1) or 1.1
        rep_penalty = max(1.0, min(2.5, rep_penalty))

        # ========== SEED 처리 (None이면 랜덤!) ==========
        seed = s.seed
        if seed is None or seed < 0:
            seed = random.randint(0, 2**31 - 1)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        # ========== 디버깅 로그 (모든 파라미터) ==========
        print("=" * 60)
        print(f"[Generate] TTS Request")
        print(f"  Text: '{text[:60]}...' ({len(text)} chars)")
        print(f"  Language: {language}")
        print(f"  Exaggeration: {exag}")
        print(f"  CFG Weight: {cfg}")
        print(f"  Speed: {speed}")
        print(f"  Temperature: {temperature}")
        print(f"  Repetition Penalty: {rep_penalty}")
        print(f"  Seed: {seed} {'(random)' if s.seed is None else '(fixed)'}")
        print("-" * 60)
        print(f"[Voice Clone Debug]")
        print(f"  voice_ref_path: {s.voice_ref_path}")
        print(f"  voice_id: {s.voice_id}")
        print(f"  voice_name: {s.voice_name}")
        print("=" * 60)

        # ========== 음성 파일 경로 찾기 ==========
        # 우선순위: voice_ref_path(업로드) > voice_id(프리셋) > voice_name(레거시)
        voice_path = None
        original_voice_path = None

        # 1. 직접 업로드된 파일 (최우선!)
        if s.voice_ref_path:
            ref_path = Path(s.voice_ref_path)
            print(f"[Voice] Checking voice_ref_path: {ref_path}")
            if ref_path.exists():
                original_voice_path = str(ref_path)
                print(f"[Voice] ✅ Found uploaded file: {original_voice_path}")
            else:
                print(f"[Voice] ❌ File not found: {ref_path}")
                # Windows 경로 문제 해결 시도
                try:
                    # 경로에서 파일명만 추출해서 temp 폴더에서 찾기
                    filename = ref_path.name
                    temp_paths = [
                        Path("temp") / filename,
                        Path("temp/uploads") / filename,
                        Path("uploads") / filename,
                    ]
                    for tp in temp_paths:
                        if tp.exists():
                            original_voice_path = str(tp)
                            print(f"[Voice] ✅ Found in alternate path: {original_voice_path}")
                            break
                except Exception as e:
                    print(f"[Voice] Path resolution error: {e}")

        # 2. voice_id로 찾기 (프리셋)
        if not original_voice_path and s.voice_id:
            found_path = get_voice_path(s.voice_id)
            if found_path:
                original_voice_path = found_path
                print(f"[Voice] ✅ Found by voice_id '{s.voice_id}': {original_voice_path}")
            else:
                print(f"[Voice] ❌ voice_id '{s.voice_id}' not found in voices.json")

        # 3. voice_name으로 찾기 (레거시)
        if not original_voice_path and s.voice_name:
            for ext in [".wav", ""]:
                check_path = settings.VOICES_DIR / language / f"{s.voice_name}{ext}"
                if check_path.exists():
                    original_voice_path = str(check_path)
                    print(f"[Voice] ✅ Found by voice_name: {original_voice_path}")
                    break
            if not original_voice_path:
                print(f"[Voice] ❌ voice_name '{s.voice_name}' not found")

        # ========== 참조 오디오 전처리 (Voice Cloning 품질 향상) ==========
        if original_voice_path:
            print(f"[Voice] 🎤 Voice Cloning ENABLED")
            voice_path = preprocess_reference_audio(original_voice_path)
            print(f"[Voice] Preprocessed: {voice_path}")
        else:
            print(f"[Voice] 🔊 Using DEFAULT voice (no cloning)")

        # ========== 텍스트 분할 (긴 텍스트 처리) ==========
        MAX_CHUNK_CHARS = 200

        if len(text) > MAX_CHUNK_CHARS:
            print(f"[Generate] Long text detected ({len(text)} chars), splitting...")
            chunks = split_text_into_chunks(text, MAX_CHUNK_CHARS)
        else:
            chunks = [text]

        # ========== TTS 생성 (청크별) ==========
        is_multilingual = model_state.get("multilingual", False)

        # 기본 파라미터
        generate_kwargs = {
            "audio_prompt_path": voice_path,
            "exaggeration": exag,
        }

        # 다국어 모델이면 language_id 추가
        if is_multilingual:
            generate_kwargs["language_id"] = language

        # optional 파라미터 (지원 여부에 따라)
        optional_params = {
            "cfg_weight": cfg,
            "temperature": temperature,
        }

        # repetition_penalty 추가 시도 (모델이 지원하면)
        try:
            optional_params["repetition_penalty"] = rep_penalty
            optional_params["min_p"] = 0.02  # 더 낮게 설정
        except:
            pass

        all_wavs = []

        for chunk_idx, chunk_text in enumerate(chunks):
            print(f"\n[Generate] Processing chunk {chunk_idx+1}/{len(chunks)}: '{chunk_text[:50]}...'")

            # 청크별 시드 (연속성 유지)
            chunk_seed = seed + chunk_idx
            torch.manual_seed(chunk_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(chunk_seed)

            # 먼저 모든 optional 파라미터로 시도
            try:
                wav = model.generate(chunk_text, **optional_params, **generate_kwargs)
                print(f"[Generate] Chunk {chunk_idx+1}: All params applied")
            except TypeError as e:
                # 지원하지 않는 파라미터가 있으면 하나씩 제거하며 재시도
                error_msg = str(e)
                print(f"[Generate] Some params not supported: {error_msg}")

                # repetition_penalty 제거
                fallback_params = {k: v for k, v in optional_params.items()
                                   if k not in ['repetition_penalty', 'min_p']}

                try:
                    wav = model.generate(chunk_text, **fallback_params, **generate_kwargs)
                    print(f"[Generate] Chunk {chunk_idx+1}: Without repetition_penalty")
                except TypeError as e2:
                    # temperature 제거 시도
                    if "temperature" in str(e2):
                        try:
                            wav = model.generate(chunk_text, cfg_weight=cfg, **generate_kwargs)
                            print(f"[Generate] Chunk {chunk_idx+1}: cfg_weight only")
                        except TypeError:
                            wav = model.generate(chunk_text, **generate_kwargs)
                            print(f"[Generate] Chunk {chunk_idx+1}: exaggeration only")
                    elif "cfg_weight" in str(e2):
                        try:
                            wav = model.generate(chunk_text, temperature=temperature, **generate_kwargs)
                            print(f"[Generate] Chunk {chunk_idx+1}: temperature only")
                        except TypeError:
                            wav = model.generate(chunk_text, **generate_kwargs)
                            print(f"[Generate] Chunk {chunk_idx+1}: exaggeration only")
                    else:
                        wav = model.generate(chunk_text, **generate_kwargs)
                        print(f"[Generate] Chunk {chunk_idx+1}: fallback - exaggeration only")

            print(f"[Generate] Chunk {chunk_idx+1} done: shape={wav.shape}")
            all_wavs.append(wav)

        # ========== 청크 결합 ==========
        if len(all_wavs) > 1:
            wav = concatenate_audio_chunks(all_wavs, model.sr, silence_ms=300)
            print(f"[Generate] Combined {len(all_wavs)} chunks into single audio")
        else:
            wav = all_wavs[0]

        print(f"[Generate] Final audio shape: {wav.shape}")

        # ========== 속도 조절 (피치 유지!) ==========
        if speed != 1.0:
            wav = adjust_speed_preserve_pitch(wav, speed, model.sr)

        # ========== 오디오 끝 잡음 제거 ==========
        # 지하철 소리 같은 끝부분 노이즈 제거 + fade out
        wav = clean_audio_end(wav, model.sr, trim_ms=100, fade_ms=50)

        # ========== 저장 ==========
        filename = f"tts_{uuid.uuid4().hex[:8]}.wav"
        output_path = settings.OUTPUT_DIR / filename

        if wav.dim() > 1:
            wav = wav.squeeze(0)
        wav_np = wav.cpu().numpy()

        sf.write(str(output_path), wav_np, model.sr)

        # 오디오 길이 계산
        duration = wav.shape[-1] / model.sr

        print(f"[Generate] Success! Duration: {duration:.2f}s, File: {filename}, Chunks: {len(chunks)}")

        return {
            "success": True,
            "audio_url": f"/download/{filename}",
            "preview_url": f"/preview/{filename}",
            "audio_path": f"/download/{filename}",
            "duration_seconds": round(duration, 2),
            "sample_rate": model.sr,
            "seed_used": seed,
            "chunks_processed": len(chunks),  # 처리된 청크 수
            "params_applied": {
                "exaggeration": exag,
                "cfg_weight": cfg,
                "speed": speed,
                "temperature": temperature,
                "language": language,
                "repetition_penalty": rep_penalty
            }
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e)
        }

@app.post("/generate/longform")
async def generate_longform(request: LongformRequest):
    """Generate long-form TTS with multiple scenes - ALL PARAMETERS APPLIED"""
    import random

    if not model_state["loaded"]:
        raise HTTPException(400, "Model not loaded. Call POST /load first.")

    try:
        import torch
        import soundfile as sf
        import numpy as np

        model = model_state["model"]
        s = request.settings

        # ========== 파라미터 추출 ==========
        preset = LANGUAGE_PRESETS.get(s.language, LANGUAGE_PRESETS["en"])
        language = s.language or "ko"
        exag = s.exaggeration if s.exaggeration is not None else preset.get("exaggeration", 0.5)
        cfg = s.cfg_weight if s.cfg_weight is not None else preset.get("cfg_weight", 0.5)
        speed = s.speed if s.speed is not None else preset.get("speed", 1.0)

        # Seed 처리
        seed = s.seed
        if seed is None or seed < 0:
            seed = random.randint(0, 2**31 - 1)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        all_wavs = []
        srt_entries = []
        current_time = 0.0

        is_multilingual = model_state.get("multilingual", False)

        print("=" * 60)
        print(f"[Longform] Scenes: {len(request.scenes)}")
        print(f"[Longform] Language: {language}, Multilingual: {is_multilingual}")
        print(f"[Longform] Exaggeration: {exag}, CFG: {cfg}, Speed: {speed}")
        print(f"[Longform] Seed: {seed}")
        print("=" * 60)

        for i, scene in enumerate(request.scenes):
            # Find voice - voice_id 우선
            original_voice_path = None
            if scene.voice_id:
                original_voice_path = get_voice_path(scene.voice_id)
            elif s.voice_id:
                original_voice_path = get_voice_path(s.voice_id)
            elif scene.voice_name or s.voice_name:
                voice_name = scene.voice_name or s.voice_name
                check_path = settings.VOICES_DIR / language / f"{voice_name}.wav"
                if check_path.exists():
                    original_voice_path = str(check_path)

            # 참조 오디오 전처리 (Voice Cloning 품질 향상)
            voice_path = None
            if original_voice_path:
                voice_path = preprocess_reference_audio(original_voice_path)

            print(f"[Longform] Scene {i+1}/{len(request.scenes)}: '{scene.text[:30]}...'")

            # 텍스트 정규화 (숫자/영어 → 한국어)
            scene_text = scene.text
            if language == "ko":
                scene_text = normalize_korean_text(scene_text)

            # Generate kwargs
            generate_kwargs = {
                "audio_prompt_path": voice_path,
                "exaggeration": exag,
            }
            if is_multilingual:
                generate_kwargs["language_id"] = language

            # cfg_weight 지원 여부 확인
            try:
                wav = model.generate(scene_text, cfg_weight=cfg, **generate_kwargs)
            except TypeError as e:
                if "cfg_weight" in str(e):
                    wav = model.generate(scene_text, **generate_kwargs)
                else:
                    raise

            # Speed adjustment (피치 유지!)
            if speed != 1.0:
                wav = adjust_speed_preserve_pitch(wav, speed, model.sr)

            # 각 씬의 오디오 끝 잡음 제거
            wav = clean_audio_end(wav, model.sr, trim_ms=80, fade_ms=30)

            if wav.dim() == 1:
                wav = wav.unsqueeze(0)

            all_wavs.append(wav)

            # SRT entry
            duration = wav.shape[-1] / model.sr
            if request.generate_srt:
                srt_entries.append({
                    "index": i + 1,
                    "start": current_time,
                    "end": current_time + duration,
                    "text": scene.text
                })

            current_time += duration

        # Concatenate
        final_wav = torch.cat(all_wavs, dim=-1)

        # 최종 오디오 끝 잡음 제거
        final_wav = clean_audio_end(final_wav, model.sr, trim_ms=100, fade_ms=50)

        # Save audio
        audio_filename = f"longform_{uuid.uuid4().hex[:8]}.wav"
        audio_path = settings.OUTPUT_DIR / audio_filename

        if final_wav.dim() > 1:
            final_wav = final_wav.squeeze(0)
        wav_np = final_wav.cpu().numpy()
        sf.write(str(audio_path), wav_np, model.sr)

        # Generate SRT
        srt_url = None
        if request.generate_srt and srt_entries:
            srt_filename = audio_filename.replace(".wav", ".srt")
            srt_path = settings.OUTPUT_DIR / srt_filename

            with open(srt_path, "w", encoding="utf-8") as f:
                for entry in srt_entries:
                    start = format_srt_time(entry["start"])
                    end = format_srt_time(entry["end"])
                    f.write(f"{entry['index']}\n")
                    f.write(f"{start} --> {end}\n")
                    f.write(f"{entry['text']}\n\n")

            srt_url = f"/download/{srt_filename}"

        print(f"[Longform] Success! Total duration: {current_time:.2f}s")

        return {
            "success": True,
            "audio_url": f"/download/{audio_filename}",
            "merged_audio": f"/download/{audio_filename}",
            "final_audio_url": f"/download/{audio_filename}",
            "srt_url": srt_url,
            "srt_path": srt_url,
            "duration_seconds": round(current_time, 2),
            "total_duration_seconds": round(current_time, 2),
            "scene_count": len(request.scenes),
            "seed_used": seed
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}


def format_srt_time(seconds: float) -> str:
    """Format seconds to SRT timestamp"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

# ============================================================
# File Access
# ============================================================

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download generated file"""
    file_path = settings.OUTPUT_DIR / filename

    if not file_path.exists():
        raise HTTPException(404, "File not found")

    media_type = "audio/wav" if filename.endswith(".wav") else "text/plain"
    return FileResponse(str(file_path), media_type=media_type, filename=filename)

@app.get("/preview/{filepath:path}")
async def preview_file(filepath: str):
    """Preview audio file"""
    if filepath.startswith("voices/"):
        file_path = settings.VOICES_DIR / filepath.replace("voices/", "")
    else:
        file_path = settings.OUTPUT_DIR / filepath

    if not file_path.exists():
        raise HTTPException(404, "File not found")

    return FileResponse(str(file_path), media_type="audio/wav")

# ============================================================
# Shutdown
# ============================================================

@app.post("/shutdown")
async def shutdown():
    """Shutdown the server"""
    import os
    import signal

    # Unload model first
    await unload_model()

    # Send shutdown signal
    os.kill(os.getpid(), signal.SIGTERM)

    return {"status": "shutting_down"}


# ============================================================
# Optimized Longform Generation V2 (배치 처리 + GPU 최적화)
# ============================================================

@app.post("/generate/longform/v2")
async def generate_longform_v2(request: LongformRequest):
    """
    롱폼 TTS 생성 - 최적화 버전 V2

    개선사항:
    1. 배치 처리로 속도 향상 (2-3x 빠름)
    2. 스트리밍 결합으로 메모리 효율
    3. 진행률 추적 및 성능 통계
    4. 실패한 청크 자동 재시도
    """
    global performance_stats

    if not model_state["loaded"]:
        raise HTTPException(400, "Model not loaded. Call POST /load first.")

    try:
        import torch
        import soundfile as sf

        model = model_state["model"]
        s = request.settings

        start_time = time.time()

        # ========== 파라미터 추출 ==========
        preset = LANGUAGE_PRESETS.get(s.language, LANGUAGE_PRESETS["en"])
        language = s.language or "ko"
        exag = s.exaggeration if s.exaggeration is not None else preset.get("exaggeration", 0.5)
        cfg = s.cfg_weight if s.cfg_weight is not None else preset.get("cfg_weight", 0.5)
        speed = s.speed if s.speed is not None else preset.get("speed", 1.0)
        temperature = s.temperature if s.temperature is not None else 0.8
        rep_penalty = getattr(s, 'repetition_penalty', 1.15) or 1.15

        # Seed 처리
        seed = s.seed
        if seed is None or seed < 0:
            seed = random.randint(0, 2**31 - 1)

        is_multilingual = model_state.get("multilingual", False)

        print("\n" + "=" * 60)
        print("[Longform V2] Optimized Processing Started")
        print("=" * 60)
        print(f"  Scenes: {len(request.scenes)}")
        print(f"  Language: {language}, Multilingual: {is_multilingual}")
        print(f"  Exaggeration: {exag}, CFG: {cfg}, Speed: {speed}")
        print(f"  Temperature: {temperature}, Rep. Penalty: {rep_penalty}")
        print(f"  Seed: {seed}")
        print("=" * 60)

        # ========== 1. 텍스트 수집 및 청킹 ==========
        all_chunks = []
        chunk_scene_map = []  # 청크 -> 씬 매핑 (SRT용)

        for scene_idx, scene in enumerate(request.scenes):
            text = scene.text.strip()
            if not text:
                continue

            # 텍스트 전처리 (반복 제거)
            text = preprocess_text_for_tts(text)

            # 텍스트 정규화 (숫자/영어 → 한국어)
            if language == "ko":
                text = normalize_korean_text(text)

            # 긴 텍스트 분할
            if len(text) > 200:
                chunks = split_text_into_chunks(text, max_chars=200)
            else:
                chunks = [text]

            for chunk in chunks:
                all_chunks.append(chunk)
                chunk_scene_map.append({
                    "scene_idx": scene_idx,
                    "text": scene.text  # 원본 텍스트 (SRT용)
                })

        total_chunks = len(all_chunks)
        print(f"[Longform V2] Total chunks: {total_chunks}")

        if total_chunks == 0:
            return {"success": False, "error": "No text to process"}

        # ========== 2. Voice Cloning 설정 ==========
        voice_path = None
        if request.scenes:
            first_scene = request.scenes[0]
            if first_scene.voice_id:
                original_path = get_voice_path(first_scene.voice_id)
                if original_path:
                    voice_path = preprocess_reference_audio(original_path)
            elif s.voice_id:
                original_path = get_voice_path(s.voice_id)
                if original_path:
                    voice_path = preprocess_reference_audio(original_path)

        if voice_path:
            print(f"[Longform V2] Voice cloning: {voice_path}")

        # ========== 3. 배치 TTS 생성 ==========
        batch_processor = get_batch_processor(model, model.sr)
        if batch_processor is None:
            # 프로세서 초기화
            from app.batch_processor import BatchTTSProcessor
            batch_processor = BatchTTSProcessor(model, model.sr)

        params = {
            "exaggeration": exag,
            "cfg_weight": cfg,
            "temperature": temperature,
            "repetition_penalty": rep_penalty,
            "audio_prompt_path": voice_path,
            "language_id": language if is_multilingual else None,
            "seed": seed,
        }

        wavs = batch_processor.process_longform_sync(
            all_chunks,
            params,
            progress_callback=lambda p, msg: print(f"[Longform V2] {p*100:.0f}% - {msg}")
        )

        # ========== 4. 속도 조절 ==========
        if speed != 1.0:
            print(f"[Longform V2] Applying speed adjustment: {speed}x")
            adjusted_wavs = []
            for wav in wavs:
                adjusted_wav = adjust_speed_preserve_pitch(wav, speed, model.sr)
                adjusted_wavs.append(adjusted_wav)
            wavs = adjusted_wavs

        # ========== 5. 오디오 결합 ==========
        audio_combiner = get_audio_combiner(model.sr, gap_ms=300)

        output_dir = settings.OUTPUT_DIR / "longform"
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_filename = f"longform_v2_{uuid.uuid4().hex[:8]}.wav"
        audio_path = output_dir / audio_filename

        combine_result = audio_combiner.combine_chunks(
            wavs,
            str(audio_path),
            progress_callback=lambda p, msg: print(f"[Longform V2] Combine: {p*100:.0f}%"),
            trim_end_ms=100,
            fade_ms=50
        )

        # ========== 6. SRT 생성 ==========
        srt_url = None
        if request.generate_srt:
            srt_filename = audio_filename.replace(".wav", ".srt")
            srt_path = output_dir / srt_filename

            # 청크별 시간 계산
            srt_entries = []
            current_time = 0.0

            for i, wav in enumerate(wavs):
                if wav.dim() == 2:
                    wav = wav.squeeze(0)
                duration = len(wav) / model.sr

                scene_info = chunk_scene_map[i] if i < len(chunk_scene_map) else {"text": all_chunks[i]}

                srt_entries.append({
                    "index": i + 1,
                    "start": current_time,
                    "end": current_time + duration,
                    "text": all_chunks[i]  # 청크 텍스트
                })

                current_time += duration
                if i < len(wavs) - 1:
                    current_time += 0.3  # 갭

            with open(srt_path, "w", encoding="utf-8") as f:
                for entry in srt_entries:
                    start = format_srt_time(entry["start"])
                    end = format_srt_time(entry["end"])
                    f.write(f"{entry['index']}\n")
                    f.write(f"{start} --> {end}\n")
                    f.write(f"{entry['text']}\n\n")

            srt_url = f"/download/longform/{srt_filename}"

        # ========== 7. GPU 메모리 정리 ==========
        GPUOptimizer.clear_memory()

        # ========== 8. 성능 통계 ==========
        elapsed = time.time() - start_time
        duration = combine_result["duration"]
        realtime_factor = duration / elapsed if elapsed > 0 else 0

        # 전역 통계 업데이트
        performance_stats["total_generated"] += total_chunks
        performance_stats["avg_chunk_time"] = elapsed / total_chunks
        performance_stats["realtime_factor"] = realtime_factor

        print("\n" + "=" * 60)
        print("[Longform V2] ✅ Complete!")
        print(f"  Duration: {duration:.1f}s ({duration/60:.1f}min)")
        print(f"  Processing time: {elapsed:.1f}s")
        print(f"  Realtime factor: {realtime_factor:.1f}x")
        print(f"  Chunks: {total_chunks}")
        print(f"  File: {audio_path}")
        print("=" * 60 + "\n")

        return {
            "success": True,
            "audio_url": f"/download/longform/{audio_filename}",
            "merged_audio": f"/download/longform/{audio_filename}",
            "final_audio_url": f"/download/longform/{audio_filename}",
            "srt_url": srt_url,
            "srt_path": srt_url,
            "duration_seconds": round(duration, 2),
            "duration_minutes": round(duration / 60, 2),
            "total_duration_seconds": round(duration, 2),
            "processing_time_seconds": round(elapsed, 2),
            "realtime_factor": round(realtime_factor, 2),
            "scene_count": len(request.scenes),
            "chunks_processed": total_chunks,
            "file_size_mb": round(combine_result["file_size"] / 1024 / 1024, 2),
            "seed_used": seed
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        GPUOptimizer.clear_memory()
        return {"success": False, "error": str(e)}


# ============================================================
# Test & Status Endpoints (테스트 및 상태 확인)
# ============================================================

@app.get("/status/detailed")
async def detailed_status():
    """
    상세 서버 상태

    GPU, 모델, 성능 통계 포함
    """
    return {
        "server": {
            "uptime_seconds": round(time.time() - server_start_time, 0),
            "uptime_minutes": round((time.time() - server_start_time) / 60, 1),
            "version": "2.0.0",
            "features": ["batch_processing", "gpu_optimization", "longform_v2", "voice_cloning"]
        },
        "model": {
            "loaded": model_state.get("loaded", False),
            "type": "multilingual" if model_state.get("multilingual") else "standard",
            "sample_rate": getattr(model_state.get("model"), "sr", None) if model_state.get("model") else None
        },
        "gpu": GPUOptimizer.get_memory_info(),
        "performance": {
            "avg_chunk_time_seconds": round(performance_stats.get("avg_chunk_time", 0), 3),
            "total_chunks_generated": performance_stats.get("total_generated", 0),
            "realtime_factor": round(performance_stats.get("realtime_factor", 0), 2)
        }
    }


@app.get("/test/all")
async def test_all_features():
    """
    전체 기능 테스트

    각 기능별 상태와 테스트 결과 반환
    """
    from datetime import datetime

    results = {
        "timestamp": datetime.now().isoformat(),
        "tests": {}
    }

    # 1. 모델 상태
    results["tests"]["model"] = {
        "loaded": model_state.get("loaded", False),
        "multilingual": model_state.get("multilingual", False),
        "sample_rate": getattr(model_state.get("model"), "sr", None) if model_state.get("model") else None
    }

    # 2. GPU 상태
    results["tests"]["gpu"] = GPUOptimizer.get_memory_info()

    # 3. TTS 생성 테스트
    if model_state.get("loaded"):
        try:
            test_text = "테스트입니다."
            model = model_state["model"]
            is_multilingual = model_state.get("multilingual", False)

            gen_kwargs = {"exaggeration": 0.5}
            if is_multilingual:
                gen_kwargs["language_id"] = "ko"

            test_start = time.time()
            wav = model.generate(test_text, **gen_kwargs)
            test_time = time.time() - test_start

            results["tests"]["generate"] = {
                "success": True,
                "output_samples": wav.shape[-1],
                "duration_seconds": round(wav.shape[-1] / model.sr, 2),
                "generation_time_seconds": round(test_time, 2)
            }
        except Exception as e:
            results["tests"]["generate"] = {
                "success": False,
                "error": str(e)
            }
    else:
        results["tests"]["generate"] = {
            "success": False,
            "error": "Model not loaded"
        }

    # 4. 속도 조절 테스트
    try:
        test_wav = torch.randn(24000)  # 1초
        adjusted = adjust_speed_preserve_pitch(test_wav, 1.5, 24000)
        results["tests"]["speed_adjust"] = {
            "success": True,
            "input_samples": 24000,
            "output_samples": len(adjusted),
            "expected_ratio": round(24000 / 1.5),
            "actual_ratio": round(24000 / len(adjusted), 2) if len(adjusted) > 0 else 0
        }
    except Exception as e:
        results["tests"]["speed_adjust"] = {
            "success": False,
            "error": str(e)
        }

    # 5. 파일 시스템
    results["tests"]["filesystem"] = {
        "output_dir_exists": settings.OUTPUT_DIR.exists(),
        "voices_dir_exists": settings.VOICES_DIR.exists(),
        "longform_dir_exists": (settings.OUTPUT_DIR / "longform").exists()
    }

    # 6. 배치 프로세서 상태
    batch_processor = get_batch_processor()
    if batch_processor:
        results["tests"]["batch_processor"] = {
            "initialized": True,
            "stats": batch_processor.get_stats()
        }
    else:
        results["tests"]["batch_processor"] = {
            "initialized": False,
            "reason": "Not yet initialized (will be initialized on first longform request)"
        }

    # 전체 결과
    all_success = all(
        t.get("success", True) if isinstance(t, dict) else True
        for t in results["tests"].values()
    )
    results["overall"] = "PASS" if all_success else "PARTIAL"

    return results


@app.get("/test/longform/estimate")
async def estimate_longform(
    text_length: int = 5000,
    avg_chunk_length: int = 150
):
    """
    롱폼 처리 시간 예측

    Args:
        text_length: 총 텍스트 길이 (문자 수)
        avg_chunk_length: 평균 청크 길이
    """
    num_chunks = max(1, text_length // avg_chunk_length)

    batch_processor = get_batch_processor()
    if batch_processor:
        estimated_time = batch_processor.estimate_time(num_chunks)
    else:
        # 기본 추정: 청크당 2초
        estimated_time = num_chunks * 2.0

    audio_combiner = get_audio_combiner()
    output_estimate = audio_combiner.estimate_output_size(num_chunks)

    return {
        "input": {
            "text_length": text_length,
            "avg_chunk_length": avg_chunk_length,
            "estimated_chunks": num_chunks
        },
        "estimate": {
            "processing_time_seconds": round(estimated_time, 0),
            "processing_time_minutes": round(estimated_time / 60, 1),
            "output_duration_seconds": output_estimate["duration_seconds"],
            "output_duration_minutes": output_estimate["duration_minutes"],
            "output_file_size_mb": output_estimate["file_size_mb"]
        },
        "performance": {
            "expected_realtime_factor": round(output_estimate["duration_seconds"] / estimated_time, 1) if estimated_time > 0 else 0
        }
    }


# ============================================================
# Longform 다운로드 엔드포인트
# ============================================================

@app.get("/download/longform/{filename}")
async def download_longform_file(filename: str):
    """Longform 생성 파일 다운로드"""
    file_path = settings.OUTPUT_DIR / "longform" / filename

    if not file_path.exists():
        raise HTTPException(404, "File not found")

    if filename.endswith(".wav"):
        media_type = "audio/wav"
    elif filename.endswith(".srt"):
        media_type = "text/plain"
    else:
        media_type = "application/octet-stream"

    return FileResponse(str(file_path), media_type=media_type, filename=filename)
