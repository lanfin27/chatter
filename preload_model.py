"""
Chatterbox TTS Model Preloader
첫 실행 시 모델을 미리 다운로드합니다.
"""
import sys
import os

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

def main():
    print()
    print("=" * 60)
    print("  Chatterbox TTS - Model Preloader")
    print("=" * 60)
    print()

    # Check CUDA
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            print(f"[OK] GPU: {gpu}")
            device = "cuda"
        else:
            print("[INFO] No GPU, using CPU")
            device = "cpu"
    except:
        print("[INFO] PyTorch issue, using CPU")
        device = "cpu"

    print()
    print("This will download the Chatterbox TTS model.")
    print("  - Size: approximately 2-4 GB")
    print("  - Time: 5-15 minutes (first time only)")
    print()
    print("The model will be cached in ~/.cache/huggingface/")
    print("Future loads will be much faster (30-60 seconds).")
    print()

    input("Press Enter to start downloading...")
    print()

    try:
        # 다국어 모델 사용 (한국어, 영어, 일본어, 중국어 등 지원)
        from chatterbox import ChatterboxMultilingualTTS

        print("[1/2] Downloading MULTILINGUAL model from Hugging Face...")
        print("      This model supports: ko, en, ja, zh, es, fr, de, pt")
        print("      Please wait, this may take several minutes...")
        print()

        model = ChatterboxMultilingualTTS.from_pretrained(device=device)

        print()
        print("[2/2] Model loaded successfully!")
        print(f"      Sample rate: {model.sr}")
        print(f"      Device: {device}")
        print()

        # Quick test with Korean
        print("Running quick test (Korean)...")
        wav = model.generate("안녕하세요. 테스트입니다.", language_id="ko")
        print(f"Test audio generated: {wav.shape}")
        print()

        print("=" * 60)
        print("  SUCCESS! Model is now cached.")
        print("=" * 60)
        print()
        print("You can now run the server: python run.py")
        print("Model loading will be much faster next time.")
        print()

    except Exception as e:
        print()
        print("=" * 60)
        print(f"  ERROR: {e}")
        print("=" * 60)
        print()
        import traceback
        traceback.print_exc()

    input("Press Enter to exit...")


if __name__ == "__main__":
    main()
