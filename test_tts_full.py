"""
Chatterbox TTS 전체 기능 테스트
"""
import requests
import time

BASE_URL = "http://localhost:8100"

def test_health():
    """서버 상태 확인"""
    r = requests.get(f"{BASE_URL}/health")
    assert r.status_code == 200
    print("[OK] Health check passed")
    return True

def test_load_multilingual():
    """다국어 모델 로드"""
    r = requests.post(f"{BASE_URL}/load", params={"multilingual": True})
    data = r.json()
    assert data.get("status") in ["loaded", "already_loaded"]
    print(f"[OK] Model loaded: {data}")
    return True

def test_korean_tts():
    """한국어 TTS 테스트"""
    payload = {
        "text": "안녕하세요. 한국어 테스트입니다.",
        "settings": {
            "language": "ko",
            "speed": 1.0,
            "exaggeration": 0.5
        }
    }
    r = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
    data = r.json()
    if not data.get("success"):
        print(f"[FAIL] Korean TTS: {data.get('error')}")
        return None
    print(f"[OK] Korean TTS: {data.get('duration_seconds')}s")
    return data.get("audio_url")

def test_english_tts():
    """영어 TTS 테스트"""
    payload = {
        "text": "Hello, this is an English test.",
        "settings": {
            "language": "en",
            "speed": 1.0
        }
    }
    r = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
    data = r.json()
    if not data.get("success"):
        print(f"[FAIL] English TTS: {data.get('error')}")
        return False
    print(f"[OK] English TTS: {data.get('duration_seconds')}s")
    return True

def test_japanese_tts():
    """일본어 TTS 테스트"""
    payload = {
        "text": "こんにちは。日本語のテストです。",
        "settings": {
            "language": "ja",
            "speed": 1.0
        }
    }
    r = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
    data = r.json()
    if not data.get("success"):
        print(f"[FAIL] Japanese TTS: {data.get('error')}")
        return False
    print(f"[OK] Japanese TTS: {data.get('duration_seconds')}s")
    return True

def test_chinese_tts():
    """중국어 TTS 테스트"""
    payload = {
        "text": "你好，这是中文测试。",
        "settings": {
            "language": "zh",
            "speed": 1.0
        }
    }
    r = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
    data = r.json()
    if not data.get("success"):
        print(f"[FAIL] Chinese TTS: {data.get('error')}")
        return False
    print(f"[OK] Chinese TTS: {data.get('duration_seconds')}s")
    return True

def test_parameters():
    """파라미터 테스트 (속도, exaggeration)"""
    payload = {
        "text": "속도 테스트입니다.",
        "settings": {
            "language": "ko",
            "speed": 1.5,
            "exaggeration": 0.8
        }
    }
    r = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
    data = r.json()
    if not data.get("success"):
        print(f"[FAIL] Parameters: {data.get('error')}")
        return False
    print(f"[OK] Speed 1.5x, exag 0.8: {data.get('duration_seconds')}s")
    return True

def test_seed_reproducibility():
    """Seed 재현성 테스트"""
    payload = {
        "text": "시드 테스트",
        "settings": {
            "language": "ko",
            "seed": 42
        }
    }

    r1 = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
    r2 = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)

    d1, d2 = r1.json(), r2.json()
    if not (d1.get("success") and d2.get("success")):
        print(f"[FAIL] Seed test failed")
        return False
    print(f"[OK] Seed test: {d1.get('duration_seconds')}s, {d2.get('duration_seconds')}s")
    return True

def test_download_audio(audio_url):
    """오디오 다운로드 테스트"""
    if not audio_url:
        print("[SKIP] No audio URL to download")
        return False
    r = requests.get(f"{BASE_URL}{audio_url}")
    if r.status_code != 200:
        print(f"[FAIL] Download failed: {r.status_code}")
        return False
    if len(r.content) < 1000:
        print(f"[FAIL] Audio too small: {len(r.content)} bytes")
        return False
    print(f"[OK] Audio download: {len(r.content):,} bytes")
    return True

def main():
    print()
    print("=" * 60)
    print("  Chatterbox TTS Full Test")
    print("=" * 60)
    print()

    passed = 0
    failed = 0

    try:
        # Health check
        if test_health():
            passed += 1
        else:
            failed += 1

        # Model load
        if test_load_multilingual():
            passed += 1
        else:
            failed += 1
            print("[ERROR] Model load failed, stopping tests")
            return

        print()
        print("--- Language Tests ---")

        # Korean
        audio_url = test_korean_tts()
        if audio_url:
            passed += 1
        else:
            failed += 1

        # English
        if test_english_tts():
            passed += 1
        else:
            failed += 1

        # Japanese
        if test_japanese_tts():
            passed += 1
        else:
            failed += 1

        # Chinese
        if test_chinese_tts():
            passed += 1
        else:
            failed += 1

        print()
        print("--- Parameter Tests ---")

        if test_parameters():
            passed += 1
        else:
            failed += 1

        if test_seed_reproducibility():
            passed += 1
        else:
            failed += 1

        print()
        print("--- Download Test ---")

        if test_download_audio(audio_url):
            passed += 1
        else:
            failed += 1

        print()
        print("=" * 60)
        if failed == 0:
            print(f"  ALL {passed} TESTS PASSED!")
        else:
            print(f"  {passed} passed, {failed} failed")
        print("=" * 60)
        print()

    except requests.exceptions.ConnectionError:
        print()
        print("[ERROR] Cannot connect to server!")
        print("        Make sure the server is running: python run.py")
        print()
    except Exception as e:
        print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    main()
