"""
TTS 파라미터 테스트 스크립트

각 파라미터 변경에 따른 음성 변화 확인

사용법:
    python test_parameters.py
"""
import requests
import time
from pathlib import Path

BASE_URL = "http://localhost:8100"
OUTPUT_DIR = Path("test_output")
OUTPUT_DIR.mkdir(exist_ok=True)

TEST_TEXT = "안녕하세요. 파라미터 테스트입니다. 이 음성이 어떻게 달라지는지 확인해보세요."


def check_server():
    """서버 상태 확인"""
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        if r.status_code == 200:
            print("✅ 서버 연결됨")
            return True
    except:
        pass
    print("❌ 서버 연결 실패")
    return False


def check_model():
    """모델 로드 상태 확인"""
    try:
        r = requests.get(f"{BASE_URL}/status", timeout=5)
        if r.status_code == 200:
            status = r.json()
            if status.get("loaded"):
                print("✅ 모델 로드됨")
                return True
            else:
                print("⚠️ 모델 미로드 - 로드 중...")
                r = requests.post(f"{BASE_URL}/load", timeout=300)
                return r.json().get("status") == "loaded"
    except Exception as e:
        print(f"❌ 모델 확인 실패: {e}")
    return False


def generate_and_save(name: str, **params):
    """TTS 생성 및 저장"""
    print(f"\n{'='*60}")
    print(f"🎤 Test: {name}")
    print(f"   Params: {params}")

    payload = {
        "text": TEST_TEXT,
        "settings": {
            "language": "ko",
            **params
        }
    }

    try:
        start = time.time()
        r = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
        elapsed = time.time() - start

        result = r.json()

        if result.get("success"):
            # 오디오 다운로드
            audio_url = result["audio_url"]
            audio = requests.get(f"{BASE_URL}{audio_url}").content

            output_file = OUTPUT_DIR / f"{name}.wav"
            with open(output_file, "wb") as f:
                f.write(audio)

            print(f"   ✅ 성공!")
            print(f"   📁 파일: {output_file}")
            print(f"   ⏱️ 시간: {elapsed:.2f}초")
            print(f"   📊 길이: {result.get('duration_seconds')}초")
            print(f"   🎲 Seed: {result.get('seed_used')}")
            print(f"   📋 적용된 파라미터: {result.get('params_applied')}")
            return True
        else:
            print(f"   ❌ 실패: {result.get('error')}")
            return False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        return False


def main():
    print("="*60)
    print("🎛️ TTS 파라미터 테스트")
    print("="*60)

    # 서버 및 모델 확인
    if not check_server():
        print("\n서버를 먼저 시작하세요: python run.py")
        return

    if not check_model():
        print("\n모델 로드에 실패했습니다.")
        return

    print("\n" + "="*60)
    print("테스트 시작...")
    print("="*60)

    results = []

    # 1. 기본값 테스트
    results.append(("01_default", generate_and_save("01_default")))

    # 2. Exaggeration 테스트 (감정 강도)
    print("\n📊 Exaggeration 테스트 (감정 강도)")
    results.append(("02_exag_0.2", generate_and_save("02_exag_0.2", exaggeration=0.2)))
    results.append(("03_exag_0.5", generate_and_save("03_exag_0.5", exaggeration=0.5)))
    results.append(("04_exag_0.8", generate_and_save("04_exag_0.8", exaggeration=0.8)))

    # 3. CFG Weight 테스트 (품질/속도)
    print("\n📊 CFG Weight 테스트 (품질)")
    results.append(("05_cfg_0.2", generate_and_save("05_cfg_0.2", cfg_weight=0.2)))
    results.append(("06_cfg_0.5", generate_and_save("06_cfg_0.5", cfg_weight=0.5)))
    results.append(("07_cfg_0.9", generate_and_save("07_cfg_0.9", cfg_weight=0.9)))

    # 4. Speed 테스트 (말하기 속도)
    print("\n📊 Speed 테스트 (말하기 속도)")
    results.append(("08_speed_0.7", generate_and_save("08_speed_0.7", speed=0.7)))
    results.append(("09_speed_1.0", generate_and_save("09_speed_1.0", speed=1.0)))
    results.append(("10_speed_1.5", generate_and_save("10_speed_1.5", speed=1.5)))

    # 5. Temperature 테스트 (다양성)
    print("\n📊 Temperature 테스트 (다양성)")
    results.append(("11_temp_0.5", generate_and_save("11_temp_0.5", temperature=0.5)))
    results.append(("12_temp_0.8", generate_and_save("12_temp_0.8", temperature=0.8)))
    results.append(("13_temp_1.2", generate_and_save("13_temp_1.2", temperature=1.2)))

    # 6. Seed 테스트 (재현성)
    print("\n📊 Seed 테스트 (같은 시드 = 같은 결과)")
    results.append(("14_seed_12345_a", generate_and_save("14_seed_12345_a", seed=12345)))
    results.append(("15_seed_12345_b", generate_and_save("15_seed_12345_b", seed=12345)))  # 같아야 함!
    results.append(("16_seed_99999", generate_and_save("16_seed_99999", seed=99999)))    # 달라야 함!

    # 7. Voice Cloning 최적 설정 테스트
    print("\n📊 Voice Cloning 권장 설정")
    results.append(("17_clone_accurate", generate_and_save(
        "17_clone_accurate",
        exaggeration=0.3,
        cfg_weight=0.85,
        temperature=0.6
    )))
    results.append(("18_clone_natural", generate_and_save(
        "18_clone_natural",
        exaggeration=0.5,
        cfg_weight=0.7,
        temperature=0.8
    )))

    # 결과 요약
    print("\n" + "="*60)
    print("📋 테스트 결과 요약")
    print("="*60)

    success = sum(1 for _, r in results if r)
    failed = len(results) - success

    print(f"✅ 성공: {success}")
    print(f"❌ 실패: {failed}")
    print(f"\n📁 결과 폴더: {OUTPUT_DIR.absolute()}")

    print("\n📌 확인 방법:")
    print("  1. test_output 폴더의 WAV 파일들을 재생해 비교하세요")
    print("  2. 특히 확인할 것:")
    print("     - exag_0.2 vs exag_0.8: 0.8이 더 감정적")
    print("     - speed_0.7 vs speed_1.5: 속도 차이")
    print("     - seed_12345_a vs seed_12345_b: 동일해야 함!")
    print("     - seed_12345_a vs seed_99999: 달라야 함!")


if __name__ == "__main__":
    main()
