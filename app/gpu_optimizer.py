"""
GPU Optimizer Module for Chatterbox TTS

GPU 메모리 및 성능 최적화
- TF32 활성화 (RTX 30xx/40xx/50xx)
- cuDNN 벤치마크 최적화
- 메모리 관리
"""

import torch
import gc
from typing import Dict, Optional


class GPUOptimizer:
    """GPU 메모리 및 성능 최적화"""

    _initialized = False

    @classmethod
    def optimize_for_inference(cls):
        """
        추론 최적화 설정

        - TF32 활성화 (RTX 30xx 이상)
        - cuDNN 벤치마크 활성화
        - 메모리 분할 설정
        """
        if cls._initialized:
            return

        if not torch.cuda.is_available():
            print("[GPU] CUDA not available, skipping optimization")
            return

        try:
            # 1. TF32 활성화 (RTX 30xx/40xx/50xx)
            # 32비트 연산을 19비트로 근사하여 속도 향상
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            # 2. cuDNN 벤치마크 (최적 알고리즘 자동 선택)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True

            # 3. 메모리 분할 설정 (단편화 방지)
            torch.cuda.set_per_process_memory_fraction(0.9)  # GPU 메모리 90% 사용

            cls._initialized = True
            print("[GPU] Optimization enabled: TF32, cuDNN benchmark")

        except Exception as e:
            print(f"[GPU] Optimization warning: {e}")

    @staticmethod
    def clear_memory():
        """GPU 메모리 정리"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    @staticmethod
    def get_memory_info() -> Dict:
        """GPU 메모리 정보"""
        if not torch.cuda.is_available():
            return {"available": False}

        try:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            device_name = torch.cuda.get_device_name(0)

            return {
                "available": True,
                "device": device_name,
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "total_gb": round(total, 2),
                "free_gb": round(total - reserved, 2),
                "utilization_pct": round((reserved / total) * 100, 1)
            }
        except Exception as e:
            return {"available": True, "error": str(e)}

    @staticmethod
    def get_device() -> str:
        """현재 사용 가능한 최적 디바이스 반환"""
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def memory_stats() -> Optional[Dict]:
        """상세 메모리 통계"""
        if not torch.cuda.is_available():
            return None

        try:
            stats = torch.cuda.memory_stats()
            return {
                "peak_allocated_gb": stats.get("allocated_bytes.all.peak", 0) / 1024**3,
                "current_allocated_gb": stats.get("allocated_bytes.all.current", 0) / 1024**3,
                "num_allocs": stats.get("allocation.all.current", 0),
            }
        except Exception:
            return None


# 싱글톤 인스턴스
gpu_optimizer = GPUOptimizer()
