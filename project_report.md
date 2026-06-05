# Project Report: Face Recognition for Security Systems

## 1. Project Overview
**Project Title:** Face Recognition System - GPU Accelerated
**Domain:** Computer Vision, Artificial Intelligence, Security Systems
**Objective:** To develop a robust, real-time, and GPU-accelerated face recognition system suitable for modern security applications. The system bypasses traditional, slower libraries like Dlib in favor of a pure PyTorch and OpenCV-based pipeline, ensuring high accuracy, speed, and cross-platform compatibility.

## 2. Project Target and Achievement
**Target:** 
The primary target was to build an end-to-end biometric interface capable of registering user faces, storing their embeddings securely, and identifying them in real-time via live camera feed, all while maintaining high frame rates (FPS) using GPU acceleration.

**How We Achieved It:**
- **Detection & Extraction:** We utilized MTCNN (Multi-task Cascaded Convolutional Networks) for highly accurate face detection, even under varying lighting and angles.
- **Embeddings:** We implemented the `facenet-pytorch` library combined with a VGG/Inception Resnet model architecture to extract robust 512-dimensional facial embeddings.
- **Acceleration:** By leveraging PyTorch's CUDA capabilities, the system processes frames on the GPU (if available), significantly reducing latency and enabling real-time operation.
- **User Interface:** A modern, dark-themed GUI was built using `CustomTkinter`, providing a user-friendly control panel to seamlessly switch between "Registration Mode" and "Recognition Mode."

## 3. Tech Stack
- **Programming Language:** Python 3.x
- **Deep Learning Framework:** PyTorch & Torchvision (with CUDA 11.8 support)
- **Computer Vision:** OpenCV (cv2)
- **Face Recognition Models:** `facenet-pytorch` (MTCNN for detection, pre-trained network for recognition)
- **GUI Framework:** CustomTkinter (Modern Tkinter wrapper)
- **Image Processing:** Pillow (PIL)
- **Array Computation:** NumPy

## 4. Architecture
The architecture follows a modular, multi-threaded approach:
1. **Video Capture Thread:** Runs asynchronously using `threading` to read frames from the webcam via OpenCV without blocking the main GUI thread.
2. **Preprocessing Module:** Resizes frames and converts colorspaces (BGR to RGB) to match the model's expected input format.
3. **Detection Engine (MTCNN):** Scans the frame to locate bounding boxes of human faces.
4. **Embedding Engine:** Crops the detected faces, normalizes them, and passes them through the pre-trained neural network to generate unique feature vectors.
5. **Matching Engine:** Calculates the Cosine Similarity or Euclidean distance between the live embeddings and the stored database embeddings to find the closest match above a predefined confidence threshold (0.6).
6. **Presentation Layer:** Renders the bounding boxes, names, and confidence scores onto the video feed displayed in the CustomTkinter UI.

## 5. List of Features & Special Features
### Core Features:
- **Live Video Feed:** Real-time camera processing with an integrated FPS counter.
- **Two Operation Modes:**
  - *Recognition Mode:* Actively scans and identifies known faces, tagging unknown faces as "Unknown" in red.
  - *Registration Mode:* Highlights detected faces with instructions to register new individuals into the system via a simple text input.
- **Database Management:** Easily view, count, and delete registered faces from the database via an interactive popup window.

### Special/Advanced Features:
- **Pure PyTorch Pipeline:** Eliminates the dependency on Dlib, which is notoriously difficult to compile and install on Windows machines, ensuring a smooth setup process.
- **Dynamic GPU/CPU Switching:** The system automatically detects CUDA availability. If a GPU is present, it dynamically allocates memory for processing; otherwise, it gracefully falls back to the CPU.
- **Multi-Threading:** Ensures the UI remains highly responsive while complex tensor calculations occur in the background.
- **Premium UI/UX:** Uses a custom color palette, responsive design, and intuitive icons to provide a professional-grade software experience.

## 6. Development Timeline
- **Phase 1: Research & Planning:** Evaluated different face recognition libraries (OpenCV Haarcascades, Dlib, PyTorch). Decided on a pure PyTorch MTCNN approach for better accuracy and Windows compatibility.
- **Phase 2: Core Engine Development:** Implemented the underlying face recognition classes. Handled tensor operations, face cropping, and embedding generation.
- **Phase 3: UI/UX Design:** Built the interface using CustomTkinter, applying modern design principles, dark themes, and layout grids.
- **Phase 4: Integration & Threading:** Connected the live video feed to the UI using Python threads. Implemented the Registration and Recognition toggles.
- **Phase 5: Database & File Management:** Added functionality to save, load, and delete facial embeddings persistently.
- **Phase 6: Testing & Optimization:** Tested GPU acceleration, optimized the frame skipping parameters for better FPS, and finalized the capstone project report.

## 7. Conclusion
The Face Recognition for Security Systems project successfully demonstrates the application of deep learning in real-time biometric identification. By combining state-of-the-art neural networks with a polished user interface and hardware acceleration, the system serves as a highly scalable and effective prototype for modern security deployments.
