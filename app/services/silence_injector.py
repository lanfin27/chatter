"""
시니어 친화 설정: 문단/문장 사이 무음 삽입
기존 UI의 '시니어 친화 설정' 기능 구현
"""

from pydub import AudioSegment
from pathlib import Path
from typing import List, Dict, Any
import re
import logging

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.config import settings

logger = logging.getLogger(__name__)


class SilenceInjector:
    """무음 삽입 서비스"""

    # 섹션 마커 패턴 (더 긴 무음 삽입)
    SECTION_MARKERS = [
        r'\[HOOK\]',
        r'\[INTRO\]',
        r'\[MAIN\]',
        r'\[OUTRO\]',
        r'\[CTA\]',
        r'##',
        r'---'
    ]

    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or settings.SAMPLE_RATE

    def create_silence(self, duration_seconds: float) -> AudioSegment:
        """지정된 길이의 무음 생성"""
        duration_ms = int(duration_seconds * 1000)
        return AudioSegment.silent(duration=duration_ms)

    def inject_silence_between_segments(
        self,
        audio_segments: List[str],  # 파일 경로 목록
        silence_duration: float = 1.5,
        output_path: str = None
    ) -> str:
        """
        세그먼트(씬) 사이에 무음 삽입

        Args:
            audio_segments: 오디오 파일 경로 목록
            silence_duration: 무음 길이 (초)
            output_path: 출력 파일 경로

        Returns:
            출력 파일 경로
        """
        if not audio_segments:
            raise ValueError("오디오 세그먼트가 없습니다")

        logger.info(f"Injecting {silence_duration}s silence between {len(audio_segments)} segments")

        silence = self.create_silence(silence_duration)
        combined = None

        for i, audio_path in enumerate(audio_segments):
            try:
                segment = AudioSegment.from_wav(audio_path)

                if combined is None:
                    combined = segment
                else:
                    # 무음 삽입 후 다음 세그먼트 추가
                    combined = combined + silence + segment

            except Exception as e:
                logger.error(f"Failed to load audio {audio_path}: {e}")
                raise

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            combined.export(str(output_path), format="wav")
            logger.info(f"Audio with silence saved: {output_path}")

        return str(output_path) if output_path else None

    def inject_silence_at_positions(
        self,
        audio_path: str,
        positions: List[Dict[str, Any]],
        output_path: str = None
    ) -> str:
        """
        지정된 위치에 무음 삽입

        Args:
            audio_path: 원본 오디오 파일 경로
            positions: 무음 삽입 위치 [{time_ms, silence_ms, type}, ...]
            output_path: 출력 파일 경로

        Returns:
            출력 파일 경로
        """
        output_path = output_path or audio_path

        audio = AudioSegment.from_file(audio_path)

        # 위치를 역순으로 정렬 (뒤에서부터 삽입해야 위치가 안 밀림)
        positions = sorted(positions, key=lambda x: x["time_ms"], reverse=True)

        for pos in positions:
            time_ms = pos["time_ms"]
            silence_ms = pos.get("silence_ms", int(settings.DEFAULT_SILENCE_DURATION * 1000))
            silence = AudioSegment.silent(duration=silence_ms)

            # 오디오 분할 후 무음 삽입
            before = audio[:time_ms]
            after = audio[time_ms:]
            audio = before + silence + after

            logger.debug(f"Inserted {silence_ms}ms silence at {time_ms}ms")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio.export(str(output_path), format="wav")

        logger.info(f"Audio with {len(positions)} silence insertions saved: {output_path}")
        return str(output_path)

    def detect_section_markers(self, text: str) -> List[Dict[str, Any]]:
        """
        텍스트에서 섹션 마커 감지

        Args:
            text: 스크립트 텍스트

        Returns:
            섹션 마커 위치 리스트
        """
        markers = []

        for pattern in self.SECTION_MARKERS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                markers.append({
                    "position": match.start(),
                    "type": "section",
                    "marker": match.group(),
                    "silence_ms": int(settings.SECTION_SILENCE_DURATION * 1000)
                })

        # 위치순 정렬
        markers.sort(key=lambda x: x["position"])
        return markers

    def detect_paragraph_breaks(self, text: str) -> List[Dict[str, Any]]:
        """
        텍스트에서 문단 구분 감지 (빈 줄 기준)

        Args:
            text: 스크립트 텍스트

        Returns:
            문단 구분 위치 리스트
        """
        breaks = []

        # 빈 줄로 문단 구분
        pattern = r'\n\s*\n'
        for match in re.finditer(pattern, text):
            breaks.append({
                "position": match.start(),
                "type": "paragraph",
                "silence_ms": int(settings.DEFAULT_SILENCE_DURATION * 1000)
            })

        return breaks

    def split_by_sentences(self, text: str, language: str = "ko") -> List[str]:
        """문장 단위로 분리"""
        if language in ["ko", "ja", "zh"]:
            # 한국어/일본어/중국어
            sentences = re.split(r'(?<=[.!?。！？])\s*', text)
        else:
            # 영어 등
            sentences = re.split(r'(?<=[.!?])\s+', text)

        return [s.strip() for s in sentences if s.strip()]

    def split_by_paragraphs(self, text: str) -> List[str]:
        """문단 단위로 분리 (빈 줄 기준)"""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def calculate_total_silence(self, positions: List[Dict[str, Any]]) -> int:
        """총 무음 길이 계산 (ms)"""
        return sum(pos.get("silence_ms", 0) for pos in positions)


# 싱글톤 인스턴스
silence_injector = SilenceInjector()
