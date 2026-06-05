"""
Configuration file
"""

COLORS = {
    'primary_bg': '#1a1a2e',
    'secondary_bg': '#16213e',
    'accent': '#0f4c75',
    'button': '#3282b8',
    'button_hover': '#4a9fd8',
    'success': '#00ff88',
    'error': '#ff3366',
    'warning': '#ffaa00',
    'text_primary': '#ffffff',
    'text_secondary': '#e0e0e0',
}

FONTS = {
    'title': ('Helvetica', 28, 'bold'),
    'heading': ('Helvetica', 20, 'bold'),
    'subheading': ('Helvetica', 16, 'bold'),
    'normal': ('Helvetica', 14),
    'button': ('Helvetica', 14, 'bold'),
}

MODEL_CONFIG = {
    'detection_method': 'mtcnn',
    'num_jitters': 1,
    'tolerance': 0.5,
    'model_name': 'vgg',
}

GPU_CONFIG = {
    'use_gpu': True,
    'gpu_memory_fraction': 0.8,
}

APP_CONFIG = {
    'window_size': '1400x900',
    'min_window_size': (1200, 800),
    'fps': 15,
    'confidence_threshold': 0.6,
    'skip_frames': 2,
}