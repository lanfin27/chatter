"""
SRT 자막 생성 서비스
텍스트 기반 타임스탬프 추정
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def ms_to_srt_time(ms: int) -> str:
    """밀리초를 SRT 타임스탬프로 변환 (00:00:00,000)"""
    hours = ms // 3600000
    minutes = (ms % 3600000) // 60000
    seconds = (ms % 60000) // 1000
    millis = ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def srt_time_to_ms(time_str: str) -> int:
    """SRT 타임스탬프를 밀리초로 변환"""
    time_str = time_str.replace(',', '.')
    parts = time_str.split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    sec_parts = parts[2].split('.')
    seconds = int(sec_parts[0])
    millis = int(sec_parts[1]) if len(sec_parts) > 1 else 0
    return hours * 3600000 + minutes * 60000 + seconds * 1000 + millis


class SRTGenerator:
    """SRT 자막 생성기"""

    # 언어별 문장 분리 패턴
    SENTENCE_PATTERNS = {
        "ko": r'(?<=[.!?。！？])\s*',
        "ja": r'(?<=[。！？])\s*',
        "zh": r'(?<=[。！？])\s*',
        "en": r'(?<=[.!?])\s+'
    }

    # 언어별 평균 발화 속도 (자/분)
    CHARS_PER_MINUTE = {
        "ko": 300,
        "ja": 350,
        "zh": 280,
        "en": 150  # 영어는 단어 기반이므로 낮음
    }

    def __init__(self, language: str = "ko"):
        self.language = language
        self.pattern = self.SENTENCE_PATTERNS.get(language, self.SENTENCE_PATTERNS["ko"])
        self.cpm = self.CHARS_PER_MINUTE.get(language, 300)

    def split_sentences(self, text: str, language: str = None) -> List[str]:
        """텍스트를 문장 단위로 분리"""
        lang = language or self.language
        pattern = self.SENTENCE_PATTERNS.get(lang, self.SENTENCE_PATTERNS["ko"])

        sentences = re.split(pattern, text)
        return [s.strip() for s in sentences if s.strip()]

    def estimate_timestamps(
        self,
        sentences: List[str],
        total_duration: float,
        offset: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        문장별 타임스탬프 추정

        Args:
            sentences: 문장 목록
            total_duration: 전체 오디오 길이 (초)
            offset: 시작 오프셋 (초)

        Returns:
            타임스탬프가 포함된 SRT 엔트리 리스트
        """
        if not sentences:
            return []

        # 전체 글자 수
        total_chars = sum(len(s) for s in sentences)
        if total_chars == 0:
            return []

        entries = []
        current_time_ms = int(offset * 1000)
        total_duration_ms = int(total_duration * 1000)

        for i, sentence in enumerate(sentences):
            # 글자 수 비율로 시간 배분
            char_ratio = len(sentence) / total_chars
            duration_ms = int(total_duration_ms * char_ratio)

            # 최소 1초, 최대 10초
            duration_ms = max(1000, min(10000, duration_ms))

            start_ms = current_time_ms
            end_ms = current_time_ms + duration_ms

            entries.append({
                "index": i + 1,
                "start_time": ms_to_srt_time(start_ms),
                "end_time": ms_to_srt_time(end_ms),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": sentence
            })

            current_time_ms = end_ms

        return entries

    def generate_srt_content(self, entries: List[Dict[str, Any]]) -> str:
        """SRT 엔트리를 SRT 문자열로 변환"""
        lines = []

        for entry in entries:
            lines.append(str(entry["index"]))
            lines.append(f"{entry['start_time']} --> {entry['end_time']}")
            lines.append(entry["text"])
            lines.append("")

        return "\n".join(lines)

    def save_srt(self, entries: List[Dict[str, Any]], output_path: str) -> str:
        """SRT 파일 저장"""
        content = self.generate_srt_content(entries)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

        logger.info(f"SRT saved: {output_path} ({len(entries)} entries)")
        return str(output_path)

    def save_srt_from_dicts(self, entries: List[Dict[str, Any]], output_path: str) -> str:
        """딕셔너리 리스트에서 SRT 파일 저장"""
        # 인덱스 재정렬
        for i, entry in enumerate(entries, 1):
            entry["index"] = i

        return self.save_srt(entries, output_path)

    def generate_from_text(
        self,
        text: str,
        total_duration: float,
        output_path: str,
        language: str = None
    ) -> Dict[str, Any]:
        """
        텍스트에서 SRT 생성

        Args:
            text: 원본 텍스트
            total_duration: 전체 오디오 길이 (초)
            output_path: 출력 파일 경로
            language: 언어 코드

        Returns:
            결과 딕셔너리
        """
        lang = language or self.language
        sentences = self.split_sentences(text, lang)
        entries = self.estimate_timestamps(sentences, total_duration)
        self.save_srt(entries, output_path)

        return {
            "success": True,
            "srt_path": output_path,
            "segment_count": len(entries)
        }

    def adjust_timestamps_for_silence(
        self,
        entries: List[Dict[str, Any]],
        silence_positions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        무음 삽입 위치에 따라 타임스탬프 조정

        Args:
            entries: SRT 엔트리 리스트
            silence_positions: 무음 삽입 위치 [{time_ms, silence_ms}, ...]

        Returns:
            조정된 SRT 엔트리 리스트
        """
        if not silence_positions:
            return entries

        # 무음 위치 정렬
        silence_positions = sorted(silence_positions, key=lambda x: x["time_ms"])

        adjusted = []
        accumulated_silence = 0

        for entry in entries:
            start_ms = entry["start_ms"]
            end_ms = entry["end_ms"]

            # 이 엔트리 이전에 삽입된 무음 누적량 계산
            for silence in silence_positions:
                if silence["time_ms"] <= start_ms:
                    accumulated_silence += silence["silence_ms"]
                else:
                    break

            new_start = start_ms + accumulated_silence
            new_end = end_ms + accumulated_silence

            adjusted.append({
                **entry,
                "start_ms": new_start,
                "end_ms": new_end,
                "start_time": ms_to_srt_time(new_start),
                "end_time": ms_to_srt_time(new_end)
            })

        return adjusted


# 싱글톤 인스턴스
srt_generator = SRTGenerator()
