# GPU-Accelerated Real-Time Face Recognition Pipeline

<p align="center">
  <img src="assets/banner.png" alt="Face Recognition System Banner" width="800" style="border-radius: 8px;"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Badge"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Badge"/>
  <img src="https://img.shields.io/badge/CUDA-11.8-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA GPU Badge"/>
  <img src="https://img.shields.io/badge/OpenCV-4.0+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV Badge"/>
  <img src="https://img.shields.io/badge/GUI-CustomTkinter-blueviolet?style=for-the-badge" alt="CustomTkinter Badge"/>
</p>

---

## 📌 Project Overview
This project is a high-performance, real-time **Face Recognition System** designed for modern security and biometric authentication applications. 

Traditional Python face recognition libraries (like `dlib`) are notoriously difficult to compile and run on Windows systems, often bottlenecked by CPU speeds. This project solves that problem by building a **pure PyTorch-based inference pipeline** that leverages hardware acceleration via **NVIDIA CUDA**. By offloading computationally intensive face detection and embedding calculations to the GPU, it achieves real-time frame rates and sub-100ms recognition latencies.

---

## ⚙️ Core Architecture & Pipeline
The application utilizes a modular, multi-threaded architecture to separate UI rendering from heavy deep learning inference:

```mermaid
graph TD
    A[Webcam Feed] -->|Asynchronous Thread| B[Preprocessing Engine]
    B -->|Convert BGR to RGB & Resize| C[MTCNN Detection Engine]
    C -->|Detect Faces / Bounding Boxes| D[Face Cropping & Normalization]
    D -->|Face Chips| E[InceptionResnetV1 embedding Engine]
    E -->|Extract 512-D Embeddings| F[Matching & Database Engine]
    F -->|Cosine Similarity / Tolerance Check| G[Presentation Layer]
    G -->|Update main CustomTkinter GUI| H[Display UI Feed]
```

### Key Engineering Features:
1. **Asynchronous Video Threading:** Running the frame grabber and PyTorch inference asynchronously ensures the **CustomTkinter GUI remains smooth and responsive at 60+ FPS**, avoiding the typical lagging camera feed associated with single-threaded Python scripts.
2. **Dlib-Free Pipeline:** Eliminates C++ compiler bottlenecks on Windows. We utilize `MTCNN` (Multi-task Cascaded Convolutional Networks) for facial localization and a pre-trained **Inception-ResNet-v1 (trained on VGGFace2)** to extract unique 512-dimensional facial embeddings.
3. **GPU/CPU Dynamic Allocation:** Automatically detects the presence of NVIDIA CUDA. If available, all tensors are shifted to the GPU (`.to('cuda')`); otherwise, it gracefully falls back to optimized CPU threads.
4. **Vector database representation:** Face models are stored as 512-dimensional floating-point vectors in a binary format (`.pkl`), allowing for instantaneous matching using Cosine Similarity metrics.

---

## 🌟 Features
* **Dual Operation Modes:**
  * **Recognition Mode:** Continuously tracks and matches faces against the local database in real-time, coloring unknown faces in red (`Unknown`) and registered users in green.
  * **Registration Mode:** Allows users to easily capture and register a new face by entering a name via a pop-up window directly from the interface.
* **Biometric Database Control Center:** An interactive database viewer enables admins to count, view, and permanently delete registered faces from the database.
* **FPS Counter & Status Diagnostics:** A real-time hardware performance monitor that displays frame-processing latency, active device (CPU vs. GPU), and FPS.

---

## 🛠️ Tech Stack & Dependencies
* **Programming Language:** Python 3.8+
* **Deep Learning Framework:** PyTorch & Torchvision (CUDA 11.8 optimized)
* **Computer Vision:** OpenCV (cv2)
* **GUI Engine:** CustomTkinter (Modern styling wrapper around TK)
* **Mathematical Operations:** NumPy
* **Image Manipulation:** Pillow (PIL)

---

## 🚀 Getting Started

### 📋 Prerequisites
* Python 3.8 or higher.
* *Recommended:* An NVIDIA GPU with CUDA installed for hardware acceleration.

### 🔌 Installation
We provide automated script setups for easy configuration:

**1. Clone the repository:**
```bash
git clone https://github.com/RishabhNegi0/Face-Recognition.git
cd Face-Recognition
```

**2. Virtual Environment Setup (Recommended):**
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate
```

**3. Run the Auto-Installer:**
Run our interactive Python-based installation script, which automatically resolves PyTorch dependencies with correct CUDA versions:
```bash
python install.py
```
*(Alternatively, you can run `install.bat` on Windows or `pip install -r requirements.txt`)*

---

## 🖥️ Usage
Start the system by running the main entry point:
```bash
python main.py
```

### Quick Guide:
1. **Launch:** Run the program. You will see a dark-themed UI displaying your camera feed.
2. **Register a Face:** Click on the **Registration Mode** toggle, input your name in the input box, and press **Register**.
3. **Recognize:** Switch back to **Recognition Mode**. The system will draw a bounding box around your face, outputting your name and match confidence score.
4. **Manage Database:** Click the database button in the control panel to view registered users or clean up the database.

---

## 📁 Repository Structure
```text
├── assets/
│   └── face_recognition_banner.png  # Project illustration assets
├── database/
│   └── face_encodings.pkl           # Persisted binary facial embeddings
├── utils/
│   ├── __init__.py
│   └── face_detector.py             # Inference pipeline & MTCNN/InceptionResnet modules
├── config.py                        # Styling, model configuration and app dimensions
├── install.py                       # Automated multi-platform dependency installer
├── main.py                          # GUI application & asynchronous frame-loop handler
├── requirements.txt                 # Project dependency list
└── README.md                        # Documentation
```

---

## 🏆 Recruiting takeaways
If you are evaluating this project, please note:
* **Object-Oriented Design:** The code follows strict OOP principles with decoupled UI, detection, and data-storage modules.
* **Resource Management:** Camera devices are released gracefully, and GPU tensors are systematically dereferenced to prevent CUDA Out-of-Memory (OOM) errors.
* **High Performant Pipeline:** The frame skipped parameters (`skip_frames` in configuration) dynamically trade-off between inference accuracy and CPU/GPU cycles.
