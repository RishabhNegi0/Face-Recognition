"""
Test if all packages are installed correctly
"""

def test_imports():
    errors = []
    
    # Test NumPy
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError as e:
        errors.append(f"❌ NumPy: {e}")
        print(errors[-1])
    
    # Test OpenCV
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
    except ImportError as e:
        errors.append(f"❌ OpenCV: {e}")
        print(errors[-1])
    
    # Test PyTorch
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        print(f"   CUDA: {torch.cuda.is_available()}")
    except ImportError as e:
        errors.append(f"❌ PyTorch: {e}")
        print(errors[-1])
    
    # Test FaceNet
    try:
        from facenet_pytorch import MTCNN
        print(f"✅ FaceNet PyTorch")
    except ImportError as e:
        errors.append(f"❌ FaceNet: {e}")
        print(errors[-1])
    
    # Test CustomTkinter
    try:
        import customtkinter
        print(f"✅ CustomTkinter")
    except ImportError as e:
        errors.append(f"❌ CustomTkinter: {e}")
        print(errors[-1])
    
    # Test PIL
    try:
        from PIL import Image
        print(f"✅ Pillow")
    except ImportError as e:
        errors.append(f"❌ Pillow: {e}")
        print(errors[-1])
    
    print("\n" + "="*50)
    if errors:
        print(f"❌ {len(errors)} package(s) failed to import")
        print("\nMissing packages:")
        for error in errors:
            print(f"  {error}")
    else:
        print("✅ ALL PACKAGES INSTALLED SUCCESSFULLY!")
        print("\nYou can now run: python main.py")
    print("="*50)

if __name__ == "__main__":
    test_imports()