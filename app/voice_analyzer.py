"""
Voice Analyzer Module for Automatic TTS Parameter Recommendation

Reference audio를 분석하여 최적의 TTS 파라미터를 추천합니다.

분석 항목:
- 피치 (F0): 높고 낮음 → exaggeration 조절
- 에너지/볼륨 변화: → cfg_weight 조절
- 발화 속도: → speed 조절
- 음성 안정성: → temperature 조절
"""

import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class VoiceAnalysisResult:
    """음성 분석 결과"""
    # 분석된 특성
    pitch_mean: float  # 평균 피치 (Hz)
    pitch_std: float  # 피치 변동성
    pitch_range: Tuple[float, float]  # 피치 범위 (min, max)
    energy_mean: float  # 평균 에너지
    energy_std: float  # 에너지 변동성
    speaking_rate: float  # 발화 속도 (syllables/sec 추정)
    duration: float  # 오디오 길이 (초)

    # 추천 파라미터
    recommended_exaggeration: float
    recommended_cfg_weight: float
    recommended_temperature: float
    recommended_speed: float

    # 분석 신뢰도
    confidence: float  # 0~1

    # 음성 특성 설명
    characteristics: Dict[str, str]


class VoiceAnalyzer:
    """음성 분석기"""

    def __init__(self, target_sr: int = 24000):
        self.target_sr = target_sr

    def analyze(self, audio_path: str) -> Optional[VoiceAnalysisResult]:
        """
        음성 파일을 분석하여 TTS 파라미터 추천

        Args:
            audio_path: 분석할 오디오 파일 경로

        Returns:
            VoiceAnalysisResult 또는 None (실패 시)
        """
        try:
            print(f"\n[VoiceAnalyzer] Analyzing: {audio_path}")

            # 오디오 로드
            wav, sr = torchaudio.load(audio_path)

            # 스테레오 → 모노
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)

            # 리샘플링
            if sr != self.target_sr:
                resampler = torchaudio.transforms.Resample(sr, self.target_sr)
                wav = resampler(wav)
                sr = self.target_sr

            wav = wav.squeeze().numpy()
            duration = len(wav) / sr

            print(f"[VoiceAnalyzer] Duration: {duration:.2f}s, Sample rate: {sr}Hz")

            # 1. 피치 분석
            pitch_mean, pitch_std, pitch_range = self._analyze_pitch(wav, sr)

            # 2. 에너지 분석
            energy_mean, energy_std = self._analyze_energy(wav)

            # 3. 발화 속도 추정
            speaking_rate = self._estimate_speaking_rate(wav, sr)

            # 4. 파라미터 추천
            recommended = self._recommend_parameters(
                pitch_mean, pitch_std,
                energy_mean, energy_std,
                speaking_rate,
                duration
            )

            # 5. 신뢰도 계산
            confidence = self._calculate_confidence(duration, pitch_std, energy_std)

            # 6. 특성 설명 생성
            characteristics = self._describe_characteristics(
                pitch_mean, pitch_std,
                energy_mean, energy_std,
                speaking_rate
            )

            result = VoiceAnalysisResult(
                pitch_mean=pitch_mean,
                pitch_std=pitch_std,
                pitch_range=pitch_range,
                energy_mean=energy_mean,
                energy_std=energy_std,
                speaking_rate=speaking_rate,
                duration=duration,
                recommended_exaggeration=recommended['exaggeration'],
                recommended_cfg_weight=recommended['cfg_weight'],
                recommended_temperature=recommended['temperature'],
                recommended_speed=recommended['speed'],
                confidence=confidence,
                characteristics=characteristics
            )

            self._print_result(result)

            return result

        except Exception as e:
            print(f"[VoiceAnalyzer] Error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _analyze_pitch(self, wav: np.ndarray, sr: int) -> Tuple[float, float, Tuple[float, float]]:
        """피치 분석 (YIN 알고리즘 기반 간단 구현)"""
        try:
            # librosa 사용 시도
            import librosa

            # F0 추출 (pyin)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                wav,
                fmin=50,  # 최소 피치
                fmax=500,  # 최대 피치
                sr=sr,
                frame_length=2048
            )

            # 유성음 구간만 분석
            f0_voiced = f0[voiced_flag]

            if len(f0_voiced) > 0:
                pitch_mean = float(np.nanmean(f0_voiced))
                pitch_std = float(np.nanstd(f0_voiced))
                pitch_min = float(np.nanmin(f0_voiced))
                pitch_max = float(np.nanmax(f0_voiced))
            else:
                # 유성음이 없으면 기본값
                pitch_mean, pitch_std = 150.0, 30.0
                pitch_min, pitch_max = 100.0, 200.0

        except ImportError:
            # librosa 없으면 간단한 방법
            pitch_mean, pitch_std = self._simple_pitch_estimate(wav, sr)
            pitch_min, pitch_max = pitch_mean * 0.7, pitch_mean * 1.3

        print(f"[VoiceAnalyzer] Pitch: mean={pitch_mean:.1f}Hz, std={pitch_std:.1f}, range=({pitch_min:.1f}, {pitch_max:.1f})")

        return pitch_mean, pitch_std, (pitch_min, pitch_max)

    def _simple_pitch_estimate(self, wav: np.ndarray, sr: int) -> Tuple[float, float]:
        """간단한 피치 추정 (librosa 없이)"""
        # 자기상관 기반 피치 추정
        frame_size = int(0.03 * sr)  # 30ms
        hop_size = int(0.01 * sr)  # 10ms

        pitches = []

        for i in range(0, len(wav) - frame_size, hop_size):
            frame = wav[i:i + frame_size]

            # 자기상관
            corr = np.correlate(frame, frame, mode='full')
            corr = corr[len(corr)//2:]

            # 첫 번째 피크 찾기 (피치 주기)
            min_period = int(sr / 500)  # 500Hz 최대
            max_period = int(sr / 50)   # 50Hz 최소

            if len(corr) > max_period:
                corr_segment = corr[min_period:max_period]
                if len(corr_segment) > 0:
                    peak_idx = np.argmax(corr_segment) + min_period
                    if peak_idx > 0:
                        pitch = sr / peak_idx
                        if 50 < pitch < 500:
                            pitches.append(pitch)

        if pitches:
            return float(np.mean(pitches)), float(np.std(pitches))
        else:
            return 150.0, 30.0  # 기본값

    def _analyze_energy(self, wav: np.ndarray) -> Tuple[float, float]:
        """에너지/볼륨 분석"""
        # RMS 에너지 계산
        frame_size = 2048
        hop_size = 512

        energies = []
        for i in range(0, len(wav) - frame_size, hop_size):
            frame = wav[i:i + frame_size]
            rms = np.sqrt(np.mean(frame ** 2))
            if rms > 0.001:  # 무음 제외
                energies.append(rms)

        if energies:
            energy_mean = float(np.mean(energies))
            energy_std = float(np.std(energies))
        else:
            energy_mean, energy_std = 0.1, 0.05

        print(f"[VoiceAnalyzer] Energy: mean={energy_mean:.4f}, std={energy_std:.4f}")

        return energy_mean, energy_std

    def _estimate_speaking_rate(self, wav: np.ndarray, sr: int) -> float:
        """발화 속도 추정 (syllables/sec)"""
        # 에너지 기반 음절 수 추정
        # 에너지 피크 = 음절

        frame_size = int(0.025 * sr)  # 25ms
        hop_size = int(0.010 * sr)    # 10ms

        energies = []
        for i in range(0, len(wav) - frame_size, hop_size):
            frame = wav[i:i + frame_size]
            energies.append(np.sqrt(np.mean(frame ** 2)))

        energies = np.array(energies)

        # 임계값 이상인 피크 카운트
        threshold = np.mean(energies) * 0.5

        # 피크 찾기 (간단한 방법)
        peaks = 0
        above_threshold = False
        for e in energies:
            if e > threshold and not above_threshold:
                peaks += 1
                above_threshold = True
            elif e < threshold:
                above_threshold = False

        duration = len(wav) / sr
        speaking_rate = peaks / duration if duration > 0 else 3.0

        # 합리적인 범위로 제한 (1~8 syllables/sec)
        speaking_rate = max(1.0, min(8.0, speaking_rate))

        print(f"[VoiceAnalyzer] Speaking rate: ~{speaking_rate:.1f} syllables/sec")

        return speaking_rate

    def _recommend_parameters(
        self,
        pitch_mean: float,
        pitch_std: float,
        energy_mean: float,
        energy_std: float,
        speaking_rate: float,
        duration: float
    ) -> Dict[str, float]:
        """분석 결과 기반 파라미터 추천"""

        # === Exaggeration (0.0 ~ 1.0) ===
        # 피치 변동성이 클수록 더 높은 exaggeration
        # 에너지 변동성도 고려

        # 피치 변동 계수 (CV)
        pitch_cv = pitch_std / pitch_mean if pitch_mean > 0 else 0
        energy_cv = energy_std / energy_mean if energy_mean > 0 else 0

        # 피치 CV가 0.1 미만이면 단조로운 음성, 0.3 이상이면 감정적
        if pitch_cv < 0.1:
            exag_base = 0.3  # 단조로운 → 낮은 exaggeration
        elif pitch_cv < 0.2:
            exag_base = 0.5  # 보통
        else:
            exag_base = 0.7  # 감정적 → 높은 exaggeration

        # 에너지 변동도 반영
        exaggeration = exag_base + (energy_cv * 0.2)
        exaggeration = max(0.2, min(0.9, exaggeration))

        # === CFG Weight (0.0 ~ 1.0) ===
        # 음성의 일관성/안정성에 따라 조절
        # 안정적인 음성 → 높은 cfg_weight (더 원본에 충실)
        # 변동이 큰 음성 → 낮은 cfg_weight (더 자유롭게)

        stability = 1 - min(1, (pitch_cv + energy_cv) / 2)
        cfg_weight = 0.2 + (stability * 0.5)  # 0.2 ~ 0.7 범위
        cfg_weight = max(0.2, min(0.7, cfg_weight))

        # === Temperature (0.5 ~ 1.2) ===
        # 음성의 다양성/창의성 조절
        # 일관된 음성 → 낮은 temperature (더 결정적)
        # 다양한 음성 → 높은 temperature (더 다양한 출력)

        if pitch_cv < 0.15:
            temperature = 0.6  # 일관된 음성
        elif pitch_cv < 0.25:
            temperature = 0.8  # 보통
        else:
            temperature = 0.95  # 다양한 음성

        # === Speed (0.7 ~ 1.3) ===
        # 원본 발화 속도에 맞춤
        # 한국어 평균 발화 속도: 약 4 syllables/sec

        avg_rate = 4.0  # 기준 발화 속도
        speed_ratio = speaking_rate / avg_rate

        # 원본이 빠르면 약간 느리게, 느리면 약간 빠르게 (보정)
        # 또는 원본 속도 유지
        if speed_ratio > 1.2:
            speed = 0.95  # 빠른 화자 → 약간 느리게
        elif speed_ratio < 0.8:
            speed = 1.05  # 느린 화자 → 약간 빠르게
        else:
            speed = 1.0  # 보통

        recommended = {
            'exaggeration': round(exaggeration, 2),
            'cfg_weight': round(cfg_weight, 2),
            'temperature': round(temperature, 2),
            'speed': round(speed, 2)
        }

        print(f"[VoiceAnalyzer] Recommended params: {recommended}")

        return recommended

    def _calculate_confidence(
        self,
        duration: float,
        pitch_std: float,
        energy_std: float
    ) -> float:
        """분석 신뢰도 계산"""
        confidence = 1.0

        # 짧은 오디오는 신뢰도 감소
        if duration < 3:
            confidence *= 0.7
        elif duration < 5:
            confidence *= 0.85

        # 너무 단조롭거나 너무 변동이 크면 신뢰도 감소
        if pitch_std < 10 or pitch_std > 100:
            confidence *= 0.8

        return round(confidence, 2)

    def _describe_characteristics(
        self,
        pitch_mean: float,
        pitch_std: float,
        energy_mean: float,
        energy_std: float,
        speaking_rate: float
    ) -> Dict[str, str]:
        """음성 특성 설명 생성"""
        characteristics = {}

        # 피치 특성
        if pitch_mean < 120:
            characteristics['pitch'] = "저음 (남성적)"
        elif pitch_mean < 180:
            characteristics['pitch'] = "중음"
        else:
            characteristics['pitch'] = "고음 (여성적)"

        # 감정 표현
        pitch_cv = pitch_std / pitch_mean if pitch_mean > 0 else 0
        if pitch_cv < 0.1:
            characteristics['expression'] = "단조로운 (뉴스 앵커 스타일)"
        elif pitch_cv < 0.2:
            characteristics['expression'] = "자연스러운"
        else:
            characteristics['expression'] = "감정적/표현력 풍부"

        # 발화 속도
        if speaking_rate < 3:
            characteristics['speed'] = "느림"
        elif speaking_rate < 5:
            characteristics['speed'] = "보통"
        else:
            characteristics['speed'] = "빠름"

        # 에너지
        if energy_mean < 0.05:
            characteristics['volume'] = "조용한 (속삭임)"
        elif energy_mean < 0.15:
            characteristics['volume'] = "보통"
        else:
            characteristics['volume'] = "큰 소리"

        return characteristics

    def _print_result(self, result: VoiceAnalysisResult):
        """분석 결과 출력"""
        print("\n" + "=" * 60)
        print("[VoiceAnalyzer] Analysis Result")
        print("=" * 60)
        print(f"Duration: {result.duration:.2f}s")
        print(f"Pitch: {result.pitch_mean:.1f}Hz (std: {result.pitch_std:.1f})")
        print(f"Energy: {result.energy_mean:.4f} (std: {result.energy_std:.4f})")
        print(f"Speaking Rate: ~{result.speaking_rate:.1f} syllables/sec")
        print(f"Confidence: {result.confidence * 100:.0f}%")
        print("-" * 60)
        print("Characteristics:")
        for key, value in result.characteristics.items():
            print(f"  {key}: {value}")
        print("-" * 60)
        print("Recommended Parameters:")
        print(f"  exaggeration: {result.recommended_exaggeration}")
        print(f"  cfg_weight: {result.recommended_cfg_weight}")
        print(f"  temperature: {result.recommended_temperature}")
        print(f"  speed: {result.recommended_speed}")
        print("=" * 60 + "\n")


# 싱글톤 인스턴스
_analyzer: Optional[VoiceAnalyzer] = None


def get_voice_analyzer() -> VoiceAnalyzer:
    """VoiceAnalyzer 싱글톤 인스턴스 반환"""
    global _analyzer
    if _analyzer is None:
        _analyzer = VoiceAnalyzer()
    return _analyzer


def analyze_voice(audio_path: str) -> Optional[Dict]:
    """
    음성 분석 후 딕셔너리로 결과 반환 (API 응답용)

    Args:
        audio_path: 분석할 오디오 파일 경로

    Returns:
        분석 결과 딕셔너리 또는 None
    """
    analyzer = get_voice_analyzer()
    result = analyzer.analyze(audio_path)

    if result is None:
        return None

    return {
        'analysis': {
            'pitch_mean': result.pitch_mean,
            'pitch_std': result.pitch_std,
            'pitch_range': list(result.pitch_range),
            'energy_mean': result.energy_mean,
            'energy_std': result.energy_std,
            'speaking_rate': result.speaking_rate,
            'duration': result.duration,
        },
        'recommended': {
            'exaggeration': result.recommended_exaggeration,
            'cfg_weight': result.recommended_cfg_weight,
            'temperature': result.recommended_temperature,
            'speed': result.recommended_speed,
        },
        'confidence': result.confidence,
        'characteristics': result.characteristics
    }
