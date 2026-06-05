@echo off
echo ========================================
echo Face Recognition System - Installation
echo ========================================
echo.

echo [1/7] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel
echo.

echo [2/7] Installing NumPy...
pip install numpy
echo.

echo [3/7] Installing OpenCV...
pip install opencv-python
echo.

echo [4/7] Installing Pillow...
pip install pillow
echo.

echo [5/7] Installing CustomTkinter...
pip install customtkinter
echo.

echo [6/7] Installing PyTorch with CUDA...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
echo.

echo [7/7] Installing FaceNet...
pip install facenet-pytorch
echo.

echo ========================================
echo Testing Installation...
echo ========================================
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "from facenet_pytorch import MTCNN; print('FaceNet: OK')"
python -c "import customtkinter; print('CustomTkinter: OK')"

echo.
echo ========================================
echo Installation Complete!
echo ========================================
pause