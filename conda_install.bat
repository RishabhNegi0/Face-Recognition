@echo off
echo ========================================
echo Conda Installation for Face Recognition
echo ========================================
echo.

echo [1/5] Installing NumPy, OpenCV, Pillow...
conda install -c conda-forge numpy opencv pillow -y
echo.

echo [2/5] Installing PyTorch with CUDA...
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
echo.

echo [3/5] Installing CustomTkinter...
pip install customtkinter
echo.

echo [4/5] Installing FaceNet...
pip install facenet-pytorch
echo.

echo [5/5] Verifying installation...
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import customtkinter; print('CustomTkinter:', customtkinter.__version__)"
python -c "from facenet_pytorch import MTCNN; print('FaceNet: OK')"

echo.
echo ========================================
echo Installation Complete!
echo Run: python main.py
echo ========================================
pause