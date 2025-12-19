"""
오디오 후처리 서비스
- 음량 정규화
- 크로스페이드 병합
- 포맷 변환
"""

from pydub import AudioSegment
from pydub.effects import normalize
from pathlib import Path
from typing import List, Optional
import logging

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.config import settings

logger = logging.getLogger(__name__)


class AudioProcessor:
    """오디오 후처리 서비스"""

    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or settings.SAMPLE_RATE

    def merge_with_crossfade(
        self,
        audio_paths: List[str],
        output_path: str,
        crossfade_ms: int = 100,
        normalize_audio: bool = True
    ) -> str:
        """
        여러 오디오 파일을 크로스페이드로 병합

        Args:
            audio_paths: 병합할 오디오 파일 경로 목록
            output_path: 출력 파일 경로
            crossfade_ms: 크로스페이드 길이 (밀리초)
            normalize_audio: 음량 정규화 여부

        Returns:
            출력 파일 경로
        """
        if not audio_paths:
            raise ValueError("병합할 오디오 파일이 없습니다")

        logger.info(f"Merging {len(audio_paths)} audio files with {crossfade_ms}ms crossfade")

        combined = None

        for i, audio_path in enumerate(audio_paths):
            try:
                segment = AudioSegment.from_wav(audio_path)

                if combined is None:
                    combined = segment
                else:
                    if crossfade_ms > 0 and len(segment) > crossfade_ms:
                        combined = combined.append(segment, crossfade=crossfade_ms)
                    else:
                        combined = combined + segment

            except Exception as e:
                logger.error(f"Failed to load audio {audio_path}: {e}")
                raise

        if combined is None:
            raise ValueError("오디오 병합 실패")

        # 음량 정규화
        if normalize_audio:
            combined = normalize(combined)
            logger.info("Audio normalized")

        # 저장
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.export(str(output_path), format="wav")
        logger.info(f"Merged audio saved: {output_path} ({len(combined)}ms)")

        return str(output_path)

    def normalize_audio(self, input_path: str, output_path: str = None) -> str:
        """
        오디오 음량 정규화

        Args:
            input_path: 입력 파일 경로
            output_path: 출력 파일 경로 (None이면 덮어쓰기)

        Returns:
            출력 파일 경로
        """
        output_path = output_path or input_path

        audio = AudioSegment.from_file(input_path)
        normalized = normalize(audio)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        normalized.export(str(output_path), format="wav")

        logger.info(f"Normalized audio saved: {output_path}")
        return str(output_path)

    def adjust_volume(
        self,
        input_path: str,
        output_path: str = None,
        volume_change_db: float = 0.0
    ) -> str:
        """
        볼륨 조절

        Args:
            input_path: 입력 파일 경로
            output_path: 출력 파일 경로
            volume_change_db: 볼륨 변화 (dB)

        Returns:
            출력 파일 경로
        """
        output_path = output_path or input_path

        audio = AudioSegment.from_file(input_path)
        adjusted = audio + volume_change_db

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        adjusted.export(str(output_path), format="wav")

        logger.info(f"Volume adjusted by {volume_change_db}dB: {output_path}")
        return str(output_path)

    def convert_to_mp3(
        self,
        input_path: str,
        output_path: str = None,
        bitrate: str = "192k"
    ) -> str:
        """
        WAV를 MP3로 변환

        Args:
            input_path: 입력 WAV 파일 경로
            output_path: 출력 MP3 파일 경로
            bitrate: MP3 비트레이트

        Returns:
            출력 파일 경로
        """
        input_path = Path(input_path)
        if output_path is None:
            output_path = input_path.with_suffix(".mp3")
        else:
            output_path = Path(output_path)

        audio = AudioSegment.from_wav(str(input_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio.export(str(output_path), format="mp3", bitrate=bitrate)

        logger.info(f"Converted to MP3: {output_path}")
        return str(output_path)

    def get_duration(self, audio_path: str) -> float:
        """
        오디오 파일 길이 (초) 반환

        Args:
            audio_path: 오디오 파일 경로

        Returns:
            길이 (초)
        """
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0

    def trim_silence(
        self,
        input_path: str,
        output_path: str = None,
        silence_thresh: int = -50,
        min_silence_len: int = 100
    ) -> str:
        """
        오디오 시작/끝 무음 제거

        Args:
            input_path: 입력 파일 경로
            output_path: 출력 파일 경로
            silence_thresh: 무음 임계값 (dB)
            min_silence_len: 최소 무음 길이 (ms)

        Returns:
            출력 파일 경로
        """
        from pydub.silence import detect_leading_silence

        output_path = output_path or input_path

        audio = AudioSegment.from_file(input_path)

        # 앞부분 무음 감지
        start_trim = detect_leading_silence(audio, silence_threshold=silence_thresh, chunk_size=10)

        # 뒷부분 무음 감지 (오디오 뒤집어서 처리)
        end_trim = detect_leading_silence(audio.reverse(), silence_threshold=silence_thresh, chunk_size=10)

        # 트리밍
        trimmed = audio[start_trim:len(audio) - end_trim]

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        trimmed.export(str(output_path), format="wav")

        logger.info(f"Trimmed {start_trim}ms from start, {end_trim}ms from end: {output_path}")
        return str(output_path)


# 싱글톤 인스턴스
audio_processor = AudioProcessor()
