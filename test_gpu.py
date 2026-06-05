import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

print("=" * 50)
print("GPU SUPPORT TEST")
print("=" * 50)

# Check CUDA
print(f"\n✓ PyTorch Version: {torch.__version__}")
print(f"✓ CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"✓ CUDA Version: {torch.version.cuda}")
    print(f"✓ GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Test MTCNN
    device = torch.device('cuda:0')
    mtcnn = MTCNN(device=device)
    print(f"\n✅ MTCNN initialized on GPU successfully!")
    
    # Test InceptionResnetV1
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    print(f"✅ InceptionResnetV1 loaded on GPU successfully!")
    
    print("\n🎉 GPU SUPPORT FULLY WORKING!")
else:
    print("\n⚠️ No GPU detected - will use CPU")

print("=" * 50)