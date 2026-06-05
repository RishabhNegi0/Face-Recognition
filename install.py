"""
Automatic Installation Script
Works on all platforms
"""

import subprocess
import sys
import platform

def install_package(package, description=""):
    """Install a package using pip"""
    print(f"\n{'='*60}")
    print(f"Installing: {description or package}")
    print('='*60)
    
    try:
        subprocess.check_call([
            sys.executable, 
            "-m", 
            "pip", 
            "install", 
            package
        ])
        print(f"✅ {package} installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def main():
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║        Face Recognition System - Auto Installer          ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    print(f"Python Version: {sys.version}")
    print(f"Platform: {platform.system()} {platform.release()}")
    
    # Upgrade pip first
    print("\nUpgrading pip...")
    subprocess.check_call([
        sys.executable, 
        "-m", 
        "pip", 
        "install", 
        "--upgrade", 
        "pip", 
        "setuptools", 
        "wheel"
    ])
    
    # List of packages to install
    packages = [
        "numpy",
        "opencv-python",
        "pillow",
        "customtkinter",
    ]
    
    # Install basic packages
    print("\n" + "="*60)
    print("INSTALLING BASIC PACKAGES")
    print("="*60)
    
    for package in packages:
        install_package(package)
    
    # Install PyTorch
    print("\n" + "="*60)
    print("INSTALLING PYTORCH WITH CUDA")
    print("="*60)
    
    pytorch_packages = [
        "torch",
        "torchvision", 
        "torchaudio",
        "--index-url",
        "https://download.pytorch.org/whl/cu118"
    ]
    
    try:
        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install"
        ] + pytorch_packages)
        print("✅ PyTorch installed successfully")
    except subprocess.CalledProcessError:
        print("⚠️ CUDA version failed, trying CPU version...")
        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "torch",
            "torchvision",
            "torchaudio"
        ])
    
    # Install FaceNet
    install_package("facenet-pytorch", "FaceNet PyTorch")
    
    # Verify installation
    print("\n" + "="*60)
    print("VERIFYING INSTALLATION")
    print("="*60)
    
    test_code = """
import sys
print("\\nPackage Versions:")
print("-" * 40)

try:
    import numpy as np
    print(f"✅ NumPy: {np.__version__}")
except Exception as e:
    print(f"❌ NumPy: {e}")

try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except Exception as e:
    print(f"❌ OpenCV: {e}")

try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"   🎮 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"   💻 Running on CPU")
except Exception as e:
    print(f"❌ PyTorch: {e}")

try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
    print(f"✅ FaceNet PyTorch: OK")
except Exception as e:
    print(f"❌ FaceNet: {e}")

try:
    import customtkinter as ctk
    print(f"✅ CustomTkinter: {ctk.__version__}")
except Exception as e:
    print(f"❌ CustomTkinter: {e}")

try:
    from PIL import Image
    import PIL
    print(f"✅ Pillow: {PIL.__version__}")
except Exception as e:
    print(f"❌ Pillow: {e}")

print("-" * 40)
"""
    
    subprocess.run([sys.executable, "-c", test_code])
    
    print("\n" + "="*60)
    print("✅ INSTALLATION COMPLETE!")
    print("="*60)
    print("\nRun the application with:")
    print("  python main.py")
    print("="*60)

if __name__ == "__main__":
    main()