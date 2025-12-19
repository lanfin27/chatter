"""
Streaming Audio Combiner for Longform TTS

대용량 오디오 메모리 효율적 결합
- 스트리밍 방식 파일 쓰기
- 크로스페이드 지원
- 오디오 끝 잡음 제거
"""

import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Callable, Optional
import uuid
import time


class StreamingAudioCombiner:
    """
    스트리밍 방식 오디오 결합

    대용량 오디오도 메모리 효율적으로 처리
    """

    def __init__(self, sample_rate: int = 24000, gap_ms: int = 300):
        self.sample_rate = sample_rate
        self.gap_ms = gap_ms
        self.gap_samples = int(sample_rate * gap_ms / 1000)

    def combine_chunks(
        self,
        wavs: List[torch.Tensor],
        output_path: str,
        progress_callback: Optional[Callable] = None,
        trim_end_ms: int = 100,
        fade_ms: int = 50
    ) -> Dict:
        """
        오디오 청크들을 하나의 파일로 결합

        Args:
            wavs: 오디오 텐서 리스트
            output_path: 출력 파일 경로
            progress_callback: 진행률 콜백
            trim_end_ms: 끝 자르기 (ms)
            fade_ms: 페이드아웃 (ms)

        Returns:
            {"duration": float, "file_size": int, "chunks": int}
        """
        import soundfile as sf

        if not wavs:
            raise ValueError("No audio chunks to combine")

        start_time = time.time()
        total_chunks = len(wavs)

        print(f"\n[Combiner] Combining {total_chunks} chunks...")

        # 1. 각 청크 전처리 및 결합
        processed_wavs = []

        for i, wav in enumerate(wavs):
            # 텐서 정규화
            if wav.dim() == 2:
                wav = wav.squeeze(0)
            wav = wav.cpu()

            # 각 청크 끝부분 정리 (마지막 제외)
            if i < total_chunks - 1:
                wav = self._clean_chunk_end(wav, trim_ms=50, fade_ms=20)

            processed_wavs.append(wav)

            if progress_callback and i % 10 == 0:
                progress_callback((i + 1) / total_chunks * 0.3, f"Processing {i+1}/{total_chunks}")

        # 2. 전체 결합
        silence = torch.zeros(self.gap_samples)
        result_parts = []

        for i, wav in enumerate(processed_wavs):
            result_parts.append(wav)

            # 갭 추가 (마지막 제외)
            if i < len(processed_wavs) - 1:
                result_parts.append(silence)

            if progress_callback and i % 10 == 0:
                progress_callback(0.3 + (i + 1) / total_chunks * 0.5, f"Combining {i+1}/{total_chunks}")

        combined = torch.cat(result_parts)

        # 3. 최종 오디오 정리
        combined = self._clean_chunk_end(combined, trim_ms=trim_end_ms, fade_ms=fade_ms)

        if progress_callback:
            progress_callback(0.9, "Saving file...")

        # 4. 파일 저장
        combined_np = combined.numpy().astype(np.float32)
        sf.write(output_path, combined_np, self.sample_rate)

        # 결과 정보
        duration = len(combined) / self.sample_rate
        file_size = Path(output_path).stat().st_size

        elapsed = time.time() - start_time

        print(f"[Combiner] Saved: {duration:.1f}s audio ({file_size/1024/1024:.1f}MB) in {elapsed:.1f}s")

        if progress_callback:
            progress_callback(1.0, "Complete")

        return {
            "duration": duration,
            "file_size": file_size,
            "chunks": total_chunks,
            "processing_time": elapsed
        }

    def combine_with_crossfade(
        self,
        wavs: List[torch.Tensor],
        crossfade_ms: int = 50
    ) -> torch.Tensor:
        """
        크로스페이드로 자연스럽게 결합 (메모리에서)

        Args:
            wavs: 오디오 텐서 리스트
            crossfade_ms: 크로스페이드 길이 (ms)

        Returns:
            결합된 오디오 텐서
        """
        if not wavs:
            return torch.zeros(1)

        if len(wavs) == 1:
            wav = wavs[0]
            if wav.dim() == 2:
                wav = wav.squeeze(0)
            return wav.cpu()

        crossfade_samples = int(self.sample_rate * crossfade_ms / 1000)

        result_parts = []

        for i, wav in enumerate(wavs):
            if wav.dim() == 2:
                wav = wav.squeeze(0)
            wav = wav.cpu().float()

            # 첫 번째가 아니고 충분히 길면 페이드 인
            if i > 0 and len(wav) > crossfade_samples * 2:
                fade_in = torch.linspace(0, 1, crossfade_samples)
                wav = wav.clone()
                wav[:crossfade_samples] *= fade_in

            # 마지막이 아니고 충분히 길면 페이드 아웃
            if i < len(wavs) - 1 and len(wav) > crossfade_samples * 2:
                fade_out = torch.linspace(1, 0, crossfade_samples)
                wav = wav.clone()
                wav[-crossfade_samples:] *= fade_out

            result_parts.append(wav)

            # 갭 추가 (마지막 제외)
            if i < len(wavs) - 1:
                gap = torch.zeros(self.gap_samples - crossfade_samples)
                result_parts.append(gap)

        return torch.cat(result_parts)

    def _clean_chunk_end(
        self,
        wav: torch.Tensor,
        trim_ms: int = 50,
        fade_ms: int = 30,
        silence_threshold: float = 0.01
    ) -> torch.Tensor:
        """
        청크 끝부분 정리 (잡음 제거)
        """
        wav = wav.cpu().float()
        wav_np = wav.numpy()

        # 1. 끝부분 무음 제거
        abs_wav = np.abs(wav_np)
        non_silent = np.where(abs_wav > silence_threshold)[0]

        if len(non_silent) > 0:
            last_sound = non_silent[-1]
            margin = int(self.sample_rate * 0.03)  # 30ms 여유
            end_idx = min(last_sound + margin, len(wav_np))
            wav_np = wav_np[:end_idx]

        # 2. 끝부분 자르기
        trim_samples = int(self.sample_rate * trim_ms / 1000)
        if trim_samples > 0 and len(wav_np) > trim_samples * 2:
            wav_np = wav_np[:-trim_samples]

        # 3. 페이드 아웃
        fade_samples = int(self.sample_rate * fade_ms / 1000)
        if fade_samples > 0 and len(wav_np) > fade_samples:
            fade_curve = np.linspace(1.0, 0.0, fade_samples)
            wav_np[-fade_samples:] = wav_np[-fade_samples:] * fade_curve

        return torch.from_numpy(wav_np).float()

    def estimate_output_size(self, chunks: int, avg_chunk_duration: float = 3.0) -> Dict:
        """
        예상 출력 크기 계산

        Args:
            chunks: 청크 수
            avg_chunk_duration: 평균 청크 길이 (초)

        Returns:
            {"duration_seconds": float, "file_size_mb": float}
        """
        total_duration = chunks * avg_chunk_duration
        total_duration += (chunks - 1) * (self.gap_ms / 1000)  # 갭

        # WAV: 24000Hz * 4bytes (float32) * duration
        file_size_bytes = self.sample_rate * 4 * total_duration

        return {
            "duration_seconds": round(total_duration, 1),
            "duration_minutes": round(total_duration / 60, 1),
            "file_size_mb": round(file_size_bytes / 1024 / 1024, 1)
        }


# 싱글톤 인스턴스
_combiner: Optional[StreamingAudioCombiner] = None


def get_audio_combiner(sample_rate: int = 24000, gap_ms: int = 300) -> StreamingAudioCombiner:
    """StreamingAudioCombiner 싱글톤 인스턴스"""
    global _combiner

    if _combiner is None or _combiner.sample_rate != sample_rate:
        _combiner = StreamingAudioCombiner(sample_rate, gap_ms)

    return _combiner
