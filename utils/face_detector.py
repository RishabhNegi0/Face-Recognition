"""
Pure PyTorch Face Recognition - NO DLIB/FACE_RECOGNITION LIBRARY!
GPU-Accelerated with FaceNet
"""

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from typing import List, Tuple, Optional
import pickle
import os
from datetime import datetime

class FaceRecognitionGPU:
    def __init__(self, use_gpu=True):
        """
        Initialize Face Recognition (Auto-detects GPU/CPU)
        Pure PyTorch - No dlib needed!
        """
        # Auto-detect device
        if use_gpu and torch.cuda.is_available():
            self.device = torch.device('cuda:0')
            self.using_gpu = True
            print(f"🎮 Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            self.using_gpu = False
            print(f"💻 Using CPU (GPU not available)")
        
        # CPU optimizations
        if not self.using_gpu:
            torch.set_num_threads(4)
            print("⚡ CPU optimizations enabled")
        
        # Initialize MTCNN for face detection
        try:
            self.mtcnn = MTCNN(
                image_size=160,
                margin=20,
                min_face_size=60 if not self.using_gpu else 40,
                thresholds=[0.7, 0.8, 0.8] if not self.using_gpu else [0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True,
                device=self.device,
                keep_all=True
            )
            print("✅ MTCNN initialized")
        except Exception as e:
            print(f"❌ MTCNN error: {e}")
            raise
        
        # Initialize InceptionResnetV1 for recognition
        try:
            self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            print("✅ Recognition model loaded")
        except Exception as e:
            print(f"❌ Model error: {e}")
            raise
        
        # Storage
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_metadata = []
        self.database_path = 'database/face_encodings.pkl'
        
        # Settings
        self.similarity_threshold = 0.6
        self.frame_skip = 2 if not self.using_gpu else 1
        self.frame_count = 0
        self.last_detection = None
        
        # Load database
        self.load_database()
    
    def load_database(self):
        """Load face encodings from database"""
        try:
            os.makedirs('database', exist_ok=True)
            
            if os.path.exists(self.database_path):
                with open(self.database_path, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data.get('encodings', [])
                    self.known_face_names = data.get('names', [])
                    self.known_face_metadata = data.get('metadata', [{}] * len(self.known_face_names))
                
                print(f"✅ Loaded {len(self.known_face_names)} faces")
                if self.known_face_names:
                    print(f"📋 Names: {', '.join(self.known_face_names[:5])}" + 
                          (f" +{len(self.known_face_names)-5} more" if len(self.known_face_names) > 5 else ""))
            else:
                print("📁 New database created")
                self.save_database()
        except Exception as e:
            print(f"❌ Database error: {e}")
            self.known_face_encodings = []
            self.known_face_names = []
            self.known_face_metadata = []
    
    def save_database(self):
        """Save face encodings to database"""
        try:
            data = {
                'encodings': self.known_face_encodings,
                'names': self.known_face_names,
                'metadata': self.known_face_metadata,
                'version': '2.0',
                'last_updated': datetime.now().isoformat()
            }
            with open(self.database_path, 'wb') as f:
                pickle.dump(data, f)
            print("✅ Database saved")
            return True
        except Exception as e:
            print(f"❌ Save error: {e}")
            return False
    
    def detect_faces(self, frame):
        """
        Detect faces in frame
        Returns: boxes, probabilities
        """
        try:
            # Frame skipping for CPU
            if not self.using_gpu:
                self.frame_count += 1
                if self.frame_count % self.frame_skip != 0:
                    if self.last_detection is not None:
                        return self.last_detection
            
            # Resize for CPU performance
            if not self.using_gpu:
                scale = 0.5
                small_frame = cv2.resize(frame, None, fx=scale, fy=scale)
                rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            else:
                scale = 1.0
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect
            boxes, probs = self.mtcnn.detect(rgb_frame)
            
            if boxes is None:
                self.last_detection = (None, None)
                return None, None
            
            # Scale back
            if scale != 1.0:
                boxes = boxes / scale
            
            self.last_detection = (boxes, probs)
            return boxes, probs
            
        except Exception as e:
            print(f"❌ Detection error: {e}")
            return None, None
    
    def detect_and_extract_faces(self, frame):
        """
        Detect faces and extract face tensors
        Returns: boxes, probabilities, face_tensors
        """
        try:
            # Detect faces
            boxes, probs = self.detect_faces(frame)
            
            if boxes is None:
                return None, None, None
            
            # Extract face tensors
            face_tensors = []
            valid_boxes = []
            valid_probs = []
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            for box, prob in zip(boxes, probs):
                if prob > 0.9:
                    x1, y1, x2, y2 = [int(b) for b in box]
                    
                    # Add margin
                    margin = 20
                    x1 = max(0, x1 - margin)
                    y1 = max(0, y1 - margin)
                    x2 = min(frame.shape[1], x2 + margin)
                    y2 = min(frame.shape[0], y2 + margin)
                    
                    face = rgb_frame[y1:y2, x1:x2]
                    
                    if face.size > 0:
                        # Resize to 160x160
                        face_resized = cv2.resize(face, (160, 160))
                        
                        # Convert to tensor
                        face_tensor = torch.from_numpy(face_resized).permute(2, 0, 1).float()
                        face_tensor = (face_tensor - 127.5) / 128.0
                        face_tensor = face_tensor.unsqueeze(0).to(self.device)
                        
                        face_tensors.append(face_tensor)
                        valid_boxes.append([x1, y1, x2, y2])
                        valid_probs.append(prob)
            
            return valid_boxes, valid_probs, face_tensors
            
        except Exception as e:
            print(f"❌ Extract error: {e}")
            return None, None, None
    
    def get_face_embedding(self, face_tensor):
        """Get face embedding from tensor"""
        try:
            with torch.no_grad():
                embedding = self.resnet(face_tensor)
            return embedding.cpu().numpy()[0]
        except Exception as e:
            print(f"❌ Embedding error: {e}")
            return None
    
    def recognize_faces(self, frame):
        """
        Recognize faces in frame
        Returns: List of recognition results
        """
        results = []
        
        try:
            boxes, probs, face_tensors = self.detect_and_extract_faces(frame)
            
            if boxes is None or len(boxes) == 0:
                return results
            
            for box, prob, face_tensor in zip(boxes, probs, face_tensors):
                embedding = self.get_face_embedding(face_tensor)
                
                if embedding is None:
                    continue
                
                name = "Unknown"
                confidence = 0.0
                best_match_idx = -1
                
                if len(self.known_face_encodings) > 0:
                    known_embeddings = np.array(self.known_face_encodings)
                    
                    # Normalize
                    embedding_norm = embedding / np.linalg.norm(embedding)
                    known_embeddings_norm = known_embeddings / np.linalg.norm(known_embeddings, axis=1, keepdims=True)
                    
                    # Calculate similarities
                    similarities = np.dot(known_embeddings_norm, embedding_norm)
                    
                    best_match_idx = np.argmax(similarities)
                    best_similarity = similarities[best_match_idx]
                    confidence = float(best_similarity)
                    
                    if best_similarity > self.similarity_threshold:
                        name = self.known_face_names[best_match_idx]
                    else:
                        name = "Unknown"
                        confidence = 0.0
                
                results.append({
                    'name': name,
                    'confidence': confidence,
                    'box': box,
                    'detection_probability': float(prob),
                    'match_index': best_match_idx
                })
            
            return results
            
        except Exception as e:
            print(f"❌ Recognition error: {e}")
            return results
    
    def add_face(self, frame, name):
        """Add a new face to database"""
        try:
            if not name or len(name.strip()) == 0:
                return False, "Name cannot be empty"
            
            name = name.strip()
            
            if name in self.known_face_names:
                return False, f"'{name}' already exists"
            
            boxes, probs, face_tensors = self.detect_and_extract_faces(frame)
            
            if boxes is None or len(boxes) == 0:
                return False, "No face detected"
            
            if len(boxes) > 1:
                return False, "Multiple faces detected"
            
            if probs[0] < 0.95:
                return False, f"Low quality ({probs[0]*100:.1f}%)"
            
            embedding = self.get_face_embedding(face_tensors[0])
            
            if embedding is None:
                return False, "Could not encode face"
            
            # Check similarity with existing
            if len(self.known_face_encodings) > 0:
                known_embeddings = np.array(self.known_face_encodings)
                embedding_norm = embedding / np.linalg.norm(embedding)
                known_embeddings_norm = known_embeddings / np.linalg.norm(known_embeddings, axis=1, keepdims=True)
                similarities = np.dot(known_embeddings_norm, embedding_norm)
                max_similarity = np.max(similarities)
                
                if max_similarity > 0.8:
                    similar_name = self.known_face_names[np.argmax(similarities)]
                    return False, f"Similar to '{similar_name}'"
            
            # Add to database
            self.known_face_encodings.append(embedding)
            self.known_face_names.append(name)
            self.known_face_metadata.append({
                'added_date': datetime.now().isoformat(),
                'detection_quality': float(probs[0])
            })
            
            if self.save_database():
                return True, f"✅ Registered '{name}'"
            else:
                self.known_face_encodings.pop()
                self.known_face_names.pop()
                self.known_face_metadata.pop()
                return False, "Save failed"
            
        except Exception as e:
            print(f"❌ Add face error: {e}")
            return False, f"Error: {str(e)}"
    
    def remove_face(self, name):
        """Remove a face from database"""
        try:
            if name in self.known_face_names:
                idx = self.known_face_names.index(name)
                self.known_face_names.pop(idx)
                self.known_face_encodings.pop(idx)
                if idx < len(self.known_face_metadata):
                    self.known_face_metadata.pop(idx)
                
                if self.save_database():
                    return True, f"✅ Removed '{name}'"
                else:
                    return False, "Save failed"
            else:
                return False, f"'{name}' not found"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def get_all_names(self):
        """Get all registered names"""
        return self.known_face_names.copy()
    
    def get_database_info(self):
        """Get database info"""
        return {
            'total_faces': len(self.known_face_names),
            'names': self.known_face_names.copy(),
            'metadata': self.known_face_metadata.copy(),
            'using_gpu': self.using_gpu
        }
    
    def clear_database(self):
        """Clear all faces"""
        try:
            self.known_face_encodings = []
            self.known_face_names = []
            self.known_face_metadata = []
            
            if self.save_database():
                return True, "✅ Database cleared"
            else:
                return False, "Clear failed"
        except Exception as e:
            return False, f"Error: {str(e)}"