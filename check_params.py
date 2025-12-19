"""
Chatterbox TTS 지원 파라미터 확인 스크립트
"""
import inspect

def check_chatterbox_params():
    """Chatterbox TTS가 지원하는 파라미터 확인"""

    print("=" * 60)
    print("Chatterbox TTS Parameter Check")
    print("=" * 60)

    try:
        from chatterbox.tts import ChatterboxTTS

        # 1. generate 메서드 시그니처
        print("\n[1] ChatterboxTTS.generate() signature:")
        print("-" * 40)

        sig = inspect.signature(ChatterboxTTS.generate)
        for name, param in sig.parameters.items():
            default = param.default
            if default is inspect.Parameter.empty:
                default = "(required)"
            print(f"  {name}: {default}")

        # 2. 클래스 속성
        print("\n[2] ChatterboxTTS public attributes:")
        print("-" * 40)

        for attr in dir(ChatterboxTTS):
            if not attr.startswith('_'):
                print(f"  {attr}")

        # 3. 소스 코드에서 파라미터 찾기
        print("\n[3] Looking for parameters in source:")
        print("-" * 40)

        try:
            source = inspect.getsource(ChatterboxTTS.generate)

            # 주요 파라미터 키워드 검색
            keywords = ['exaggeration', 'cfg', 'temperature', 'guidance', 'strength', 'style', 'audio_prompt']
            for kw in keywords:
                if kw.lower() in source.lower():
                    print(f"  Found: {kw}")
                else:
                    print(f"  Not found: {kw}")

            # 4. generate 함수 전체 출력
            print("\n[4] Full generate() source code (first 3000 chars):")
            print("-" * 40)
            print(source[:3000])

            if len(source) > 3000:
                print(f"\n... (truncated, total {len(source)} chars)")

        except Exception as e:
            print(f"  Could not get source: {e}")

        # 5. docstring 출력
        print("\n[5] generate() docstring:")
        print("-" * 40)
        if ChatterboxTTS.generate.__doc__:
            print(ChatterboxTTS.generate.__doc__)
        else:
            print("  No docstring available")

        # 6. 인스턴스 생성 시도 (GPU 필요할 수 있음)
        print("\n[6] Attempting to load model (may take time)...")
        print("-" * 40)

        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"  Device: {device}")

            # 실제 인스턴스 생성 - 무거울 수 있으므로 스킵 옵션
            skip_load = input("  Skip model loading? (y/n, default y): ").strip().lower()
            if skip_load != 'n':
                print("  Skipped model loading")
            else:
                model = ChatterboxTTS.from_pretrained(device=device)
                print(f"  Model loaded on {device}")
                print(f"  Sample rate: {model.sr}")

                # 인스턴스 메서드 시그니처
                instance_sig = inspect.signature(model.generate)
                print(f"\n  Instance generate() signature:")
                for name, param in instance_sig.parameters.items():
                    default = param.default
                    if default is inspect.Parameter.empty:
                        default = "(required)"
                    print(f"    {name}: {default}")

        except Exception as e:
            print(f"  Model load error: {e}")

    except ImportError as e:
        print(f"Could not import Chatterbox: {e}")
        print("\nTrying alternative import...")

        try:
            import chatterbox
            print(f"  chatterbox package found: {chatterbox}")
            print(f"  Package dir: {dir(chatterbox)}")
        except ImportError:
            print("  chatterbox package not installed")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    check_chatterbox_params()
