print("Testing imports...\n")

# Test 1: NumPy
try:
    import numpy as np
    print(f"✅ NumPy {np.__version__}")
except ImportError as e:
    print(f"❌ NumPy failed: {e}")
    exit(1)

# Test 2: OpenCV
try:
    import cv2
    print(f"✅ OpenCV {cv2.__version__}")
except ImportError as e:
    print(f"❌ OpenCV failed: {e}")
    exit(1)

# Test 3: PyTorch
try:
    import torch
    print(f"✅ PyTorch {torch.__version__}")
    print(f"   CUDA: {'✅ Available' if torch.cuda.is_available() else '⚠️ Not available (CPU mode)'}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
except ImportError as e:
    print(f"❌ PyTorch failed: {e}")
    exit(1)

# Test 4: FaceNet
try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
    print(f"✅ FaceNet PyTorch")
except ImportError as e:
    print(f"❌ FaceNet failed: {e}")
    exit(1)

# Test 5: CustomTkinter
try:
    import customtkinter
    print(f"✅ CustomTkinter")
except ImportError as e:
    print(f"❌ CustomTkinter failed: {e}")
    exit(1)

# Test 6: Pillow
try:
    from PIL import Image
    print(f"✅ Pillow")
except ImportError as e:
    print(f"❌ Pillow failed: {e}")
    exit(1)

print("\n" + "="*50)
print("🎉 ALL TESTS PASSED!")
print("="*50)
print("\nYou're ready to run: python main.py")