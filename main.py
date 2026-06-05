"""
Main Application - Face Recognition System with GPU Support
Pure PyTorch - NO DLIB REQUIRED!
Professional UI with High Visibility
"""

import customtkinter as ctk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
import threading
from config import COLORS, FONTS, APP_CONFIG, MODEL_CONFIG, GPU_CONFIG
from utils.face_detector import FaceRecognitionGPU
import torch

# Set appearance mode
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class FaceRecognitionApp:
    def __init__(self):
        self.window = ctk.CTk()
        self.window.title("🎯 Face Recognition System - GPU Accelerated")
        self.window.geometry(APP_CONFIG['window_size'])
        self.window.minsize(*APP_CONFIG['min_window_size'])
        
        # Initialize face recognition
        self.face_recognition = FaceRecognitionGPU(use_gpu=GPU_CONFIG['use_gpu'])
        
        # Video capture
        self.cap = None
        self.is_running = False
        self.current_frame = None
        
        # Mode
        self.mode = "recognition"  # "recognition" or "registration"
        
        # Setup UI
        self.setup_ui()
        
        # Check GPU availability
        self.check_gpu()
    
    def check_gpu(self):
        """Check GPU availability and show status"""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            status = f"✅ GPU: {gpu_name} ({gpu_memory:.1f}GB)"
            color = COLORS['success']
        else:
            status = "⚠️ Running on CPU (GPU not available)"
            color = COLORS['warning']
        
        self.gpu_status_label.configure(text=status, text_color=color)
    
    def setup_ui(self):
        """Setup the user interface"""
        
        # Configure grid
        self.window.grid_columnconfigure(1, weight=1)
        self.window.grid_rowconfigure(0, weight=1)
        
        # Left Panel - Controls
        self.left_panel = ctk.CTkFrame(
            self.window,
            fg_color=COLORS['secondary_bg'],
            corner_radius=15
        )
        self.left_panel.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        # Right Panel - Video Feed
        self.right_panel = ctk.CTkFrame(
            self.window,
            fg_color=COLORS['primary_bg'],
            corner_radius=15
        )
        self.right_panel.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        # Bottom Panel - Status
        self.bottom_panel = ctk.CTkFrame(
            self.window,
            fg_color=COLORS['accent'],
            height=60,
            corner_radius=15
        )
        self.bottom_panel.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="ew")
        
        self.create_left_panel()
        self.create_right_panel()
        self.create_bottom_panel()
    
    def create_left_panel(self):
        """Create left control panel"""
        
        # Title
        title = ctk.CTkLabel(
            self.left_panel,
            text="🎯 Control Panel",
            font=FONTS['title'],
            text_color=COLORS['text_primary']
        )
        title.pack(pady=20, padx=20)
        
        # Separator
        separator1 = ctk.CTkFrame(self.left_panel, height=2, fg_color=COLORS['accent'])
        separator1.pack(fill="x", padx=20, pady=10)
        
        # Camera Controls
        camera_label = ctk.CTkLabel(
            self.left_panel,
            text="📹 Camera Controls",
            font=FONTS['heading'],
            text_color=COLORS['text_primary']
        )
        camera_label.pack(pady=(20, 10), padx=20)
        
        # Start/Stop Button
        self.start_button = ctk.CTkButton(
            self.left_panel,
            text="▶️ Start Camera",
            command=self.toggle_camera,
            font=FONTS['button'],
            fg_color=COLORS['button'],
            hover_color=COLORS['button_hover'],
            height=50,
            corner_radius=10
        )
        self.start_button.pack(pady=10, padx=20, fill="x")
        
        # Separator
        separator2 = ctk.CTkFrame(self.left_panel, height=2, fg_color=COLORS['accent'])
        separator2.pack(fill="x", padx=20, pady=20)
        
        # Mode Selection
        mode_label = ctk.CTkLabel(
            self.left_panel,
            text="⚙️ Operation Mode",
            font=FONTS['heading'],
            text_color=COLORS['text_primary']
        )
        mode_label.pack(pady=(10, 10), padx=20)
        
        # Recognition Mode Button
        self.recognition_button = ctk.CTkButton(
            self.left_panel,
            text="🔍 Recognition Mode",
            command=lambda: self.set_mode("recognition"),
            font=FONTS['button'],
            fg_color=COLORS['success'],
            hover_color=COLORS['button_hover'],
            height=45,
            corner_radius=10
        )
        self.recognition_button.pack(pady=5, padx=20, fill="x")
        
        # Registration Mode Button
        self.registration_button = ctk.CTkButton(
            self.left_panel,
            text="➕ Registration Mode",
            command=lambda: self.set_mode("registration"),
            font=FONTS['button'],
            fg_color=COLORS['button'],
            hover_color=COLORS['button_hover'],
            height=45,
            corner_radius=10
        )
        self.registration_button.pack(pady=5, padx=20, fill="x")
        
        # Registration Controls (initially hidden)
        self.registration_frame = ctk.CTkFrame(
            self.left_panel,
            fg_color=COLORS['accent'],
            corner_radius=10
        )
        
        name_label = ctk.CTkLabel(
            self.registration_frame,
            text="Enter Name:",
            font=FONTS['normal'],
            text_color=COLORS['text_primary']
        )
        name_label.pack(pady=(15, 5), padx=20)
        
        self.name_entry = ctk.CTkEntry(
            self.registration_frame,
            placeholder_text="Full Name",
            font=FONTS['normal'],
            height=40,
            corner_radius=8
        )
        self.name_entry.pack(pady=5, padx=20, fill="x")
        
        self.register_button = ctk.CTkButton(
            self.registration_frame,
            text="✅ Register Face",
            command=self.register_face,
            font=FONTS['button'],
            fg_color=COLORS['success'],
            hover_color=COLORS['button_hover'],
            height=45,
            corner_radius=10
        )
        self.register_button.pack(pady=15, padx=20, fill="x")
        
        # Separator
        separator3 = ctk.CTkFrame(self.left_panel, height=2, fg_color=COLORS['accent'])
        separator3.pack(fill="x", padx=20, pady=20)
        
        # Database Management
        db_label = ctk.CTkLabel(
            self.left_panel,
            text="💾 Database",
            font=FONTS['heading'],
            text_color=COLORS['text_primary']
        )
        db_label.pack(pady=(10, 10), padx=20)
        
        self.db_count_label = ctk.CTkLabel(
            self.left_panel,
            text=f"Registered Faces: {len(self.face_recognition.get_all_names())}",
            font=FONTS['subheading'],
            text_color=COLORS['success']
        )
        self.db_count_label.pack(pady=5, padx=20)
        
        view_db_button = ctk.CTkButton(
            self.left_panel,
            text="👥 View Database",
            command=self.view_database,
            font=FONTS['button'],
            fg_color=COLORS['button'],
            hover_color=COLORS['button_hover'],
            height=40,
            corner_radius=10
        )
        view_db_button.pack(pady=5, padx=20, fill="x")
    
    def create_right_panel(self):
        """Create right video panel"""
        
        # Title
        video_title = ctk.CTkLabel(
            self.right_panel,
            text="📺 Live Video Feed",
            font=FONTS['title'],
            text_color=COLORS['text_primary']
        )
        video_title.pack(pady=15)
        
        # Video Label
        self.video_label = ctk.CTkLabel(
            self.right_panel,
            text="Camera is OFF\n\nClick 'Start Camera' to begin",
            font=FONTS['heading'],
            text_color=COLORS['text_secondary']
        )
        self.video_label.pack(expand=True, fill="both", padx=20, pady=20)
    
    def create_bottom_panel(self):
        """Create bottom status panel"""
        
        # GPU Status
        self.gpu_status_label = ctk.CTkLabel(
            self.bottom_panel,
            text="Checking GPU...",
            font=FONTS['normal'],
            text_color=COLORS['text_primary']
        )
        self.gpu_status_label.pack(side="left", padx=20, pady=15)
        
        # FPS Counter
        self.fps_label = ctk.CTkLabel(
            self.bottom_panel,
            text="FPS: 0",
            font=FONTS['normal'],
            text_color=COLORS['text_primary']
        )
        self.fps_label.pack(side="right", padx=20, pady=15)
        
        # Status Message
        self.status_label = ctk.CTkLabel(
            self.bottom_panel,
            text="Ready",
            font=FONTS['subheading'],
            text_color=COLORS['success']
        )
        self.status_label.pack(side="right", padx=20, pady=15)
    
    def set_mode(self, mode):
        """Set operation mode"""
        self.mode = mode
        
        if mode == "recognition":
            self.recognition_button.configure(fg_color=COLORS['success'])
            self.registration_button.configure(fg_color=COLORS['button'])
            self.registration_frame.pack_forget()
            self.update_status("Recognition Mode Active", COLORS['success'])
        else:
            self.recognition_button.configure(fg_color=COLORS['button'])
            self.registration_button.configure(fg_color=COLORS['success'])
            self.registration_frame.pack(pady=10, padx=20, fill="x")
            self.update_status("Registration Mode Active", COLORS['warning'])
    
    def toggle_camera(self):
        """Start/Stop camera"""
        if not self.is_running:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self):
        """Start camera capture"""
        try:
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.is_running = True
            self.start_button.configure(text="⏸️ Stop Camera", fg_color=COLORS['error'])
            self.update_status("Camera Started", COLORS['success'])
            
            # Start video thread
            self.video_thread = threading.Thread(target=self.update_frame, daemon=True)
            self.video_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not start camera: {str(e)}")
    
    def stop_camera(self):
        """Stop camera capture"""
        self.is_running = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.start_button.configure(text="▶️ Start Camera", fg_color=COLORS['button'])
        self.video_label.configure(image=None, text="Camera is OFF\n\nClick 'Start Camera' to begin")
        self.update_status("Camera Stopped", COLORS['warning'])
    
    def update_frame(self):
        """Update video frame"""
        import time
        fps_counter = 0
        fps_start_time = time.time()
        
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                
                if not ret:
                    continue
                
                # Store current frame
                self.current_frame = frame.copy()
                
                # Process based on mode
                if self.mode == "recognition":
                    frame = self.process_recognition(frame)
                else:
                    frame = self.process_registration(frame)
                
                # Convert to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Convert to PhotoImage
                img = Image.fromarray(frame_rgb)
                img = img.resize((1000, 600), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(image=img)
                
                # Update label
                self.video_label.configure(image=photo, text="")
                self.video_label.image = photo
                
                # Update FPS
                fps_counter += 1
                if time.time() - fps_start_time >= 1.0:
                    self.fps_label.configure(text=f"FPS: {fps_counter}")
                    fps_counter = 0
                    fps_start_time = time.time()
                
            except Exception as e:
                print(f"Error in update_frame: {e}")
                continue
    
    def process_recognition(self, frame):
        """Process frame for recognition"""
        results = self.face_recognition.recognize_faces(frame)
        
        for result in results:
            x1, y1, x2, y2 = result['box']
            name = result['name']
            confidence = result['confidence']
            
            # Choose color
            if name == "Unknown":
                color = (0, 0, 255)  # Red
                label = "Unknown"
            else:
                color = (0, 255, 0)  # Green
                label = f"{name} ({confidence*100:.1f}%)"
            
            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Draw label background
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
            cv2.rectangle(frame, (x1, y1 - 35), (x1 + label_size[0] + 10, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1 + 5, y1 - 10),
                       cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
        
        return frame
    
    def process_registration(self, frame):
        """Process frame for registration"""
        boxes, probs = self.face_recognition.detect_faces(frame)
        
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                
                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 3)
                
                # Draw label
                label = "Position face here"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 165, 0), 2)
        
        return frame
    
    def register_face(self):
        """Register a new face"""
        name = self.name_entry.get().strip()
        
        if not name:
            messagebox.showwarning("Warning", "Please enter a name")
            return
        
        if self.current_frame is None:
            messagebox.showwarning("Warning", "No frame available. Start camera first.")
            return
        
        # Add face to database
        success, message = self.face_recognition.add_face(self.current_frame, name)
        
        if success:
            messagebox.showinfo("Success", message)
            self.name_entry.delete(0, 'end')
            self.update_status(f"Registered: {name}", COLORS['success'])
            self.update_db_count()
        else:
            messagebox.showerror("Error", message)
            self.update_status(f"Registration Failed", COLORS['error'])
    
    def view_database(self):
        """View all registered faces"""
        names = self.face_recognition.get_all_names()
        
        if not names:
            messagebox.showinfo("Database", "No faces registered yet")
            return
        
        # Create popup
        popup = ctk.CTkToplevel(self.window)
        popup.title("👥 Registered Faces")
        popup.geometry("500x600")
        popup.configure(fg_color=COLORS['secondary_bg'])
        
        # Title
        title = ctk.CTkLabel(
            popup,
            text="👥 Registered Faces",
            font=FONTS['title'],
            text_color=COLORS['text_primary']
        )
        title.pack(pady=20)
        
        # Scrollable frame
        scroll_frame = ctk.CTkScrollableFrame(
            popup,
            fg_color=COLORS['primary_bg'],
            corner_radius=10
        )
        scroll_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        
        # List all names
        for i, name in enumerate(names, 1):
            name_frame = ctk.CTkFrame(scroll_frame, fg_color=COLORS['accent'], corner_radius=8)
            name_frame.pack(fill="x", padx=10, pady=5)
            
            name_label = ctk.CTkLabel(
                name_frame,
                text=f"{i}. {name}",
                font=FONTS['normal'],
                text_color=COLORS['text_primary']
            )
            name_label.pack(side="left", padx=15, pady=10)
            
            delete_button = ctk.CTkButton(
                name_frame,
                text="🗑️ Delete",
                command=lambda n=name: self.delete_face(n, popup),
                font=FONTS['normal'],
                fg_color=COLORS['error'],
                hover_color=COLORS['button_hover'],
                width=100,
                height=30,
                corner_radius=8
            )
            delete_button.pack(side="right", padx=10, pady=5)
    
    def delete_face(self, name, popup):
        """Delete a face"""
        if messagebox.askyesno("Confirm Delete", f"Delete '{name}'?"):
            success, message = self.face_recognition.remove_face(name)
            
            if success:
                messagebox.showinfo("Success", message)
                popup.destroy()
                self.update_db_count()
                self.update_status(f"Deleted: {name}", COLORS['success'])
            else:
                messagebox.showerror("Error", message)
    
    def update_db_count(self):
        """Update database count"""
        count = len(self.face_recognition.get_all_names())
        self.db_count_label.configure(text=f"Registered Faces: {count}")
    
    def update_status(self, message, color):
        """Update status"""
        self.status_label.configure(text=message, text_color=color)
    
    def run(self):
        """Run the application"""
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.window.mainloop()
    
    def on_closing(self):
        """Handle window closing"""
        self.stop_camera()
        self.window.destroy()

if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.run()