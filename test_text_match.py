"""
텍스트 매칭 테스트 스크립트
입력 텍스트가 정확히 전달되는지 확인
"""
import requests
import json

BASE_URL = "http://localhost:8100"

def test_text_matching():
    """다양한 텍스트로 API 테스트"""

    test_cases = [
        {"text": "안녕하세요", "lang": "ko"},
        {"text": "Hello world", "lang": "en"},
        {"text": "テストです", "lang": "ja"},
        {"text": "첫 번째 문장입니다. 두 번째 문장입니다.", "lang": "ko"},
    ]

    print("\n" + "=" * 60)
    print("텍스트 매칭 테스트")
    print("=" * 60 + "\n")

    # 1. 서버 상태 확인
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"[1] 서버 상태: {r.json()}")
    except Exception as e:
        print(f"[ERROR] 서버 연결 실패: {e}")
        return

    # 2. 모델 로드
    print("\n[2] 모델 로드 중...")
    try:
        r = requests.post(f"{BASE_URL}/load", params={"multilingual": True}, timeout=900)
        print(f"    결과: {r.json()}")
    except Exception as e:
        print(f"[ERROR] 모델 로드 실패: {e}")
        return

    # 3. 각 테스트 케이스 실행
    print("\n[3] 텍스트 테스트 시작...")

    for i, case in enumerate(test_cases, 1):
        print(f"\n--- 테스트 {i} ---")
        print(f"입력 텍스트: '{case['text']}'")
        print(f"언어: {case['lang']}")

        payload = {
            "text": case["text"],
            "settings": {
                "language": case["lang"],
                "speed": 1.0
            }
        }

        print(f"\nPayload 전송: {json.dumps(payload, ensure_ascii=False)}")

        try:
            r = requests.post(
                f"{BASE_URL}/generate",
                json=payload,
                timeout=120
            )
            result = r.json()

            if result.get("success"):
                print(f"✅ 성공: {result.get('duration_seconds')}초")
                audio_url = result.get("audio_url")
                print(f"   오디오: {audio_url}")

                # 오디오 다운로드 확인
                if audio_url:
                    audio_r = requests.get(f"{BASE_URL}{audio_url}", timeout=30)
                    print(f"   오디오 크기: {len(audio_r.content):,} bytes")
            else:
                print(f"❌ 실패: {result.get('error')}")

        except Exception as e:
            print(f"❌ 오류: {e}")

    print("\n" + "=" * 60)
    print("테스트 완료")
    print("서버 콘솔에서 [DEBUG] 로그를 확인하세요!")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    test_text_matching()
