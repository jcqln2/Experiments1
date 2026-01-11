from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import torch
import torchvision.transforms as transforms
from torchvision.models import (
    efficientnet_b3, EfficientNet_B3_Weights,
    efficientnet_b4, EfficientNet_B4_Weights,
    resnet50, ResNet50_Weights
)
from PIL import Image
import io
import os
import json
import torch.nn.functional as F

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load EfficientNet-B4 model (even more accurate than B3)
# Note: ImageNet has 1000 classes but doesn't include many everyday items like
# "t-shirt", "jeans", etc. It focuses on objects, animals, vehicles, food, etc.
# For clothing items, the model may give the closest match from available classes.
print("Loading EfficientNet-B4 model (high accuracy)...")
model = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1)
model.eval()

# ImageNet class labels
with open('imagenet_classes.json', 'r') as f:
    imagenet_classes = json.load(f)

# Base image preprocessing (EfficientNet-B4 uses 380x380 input for better accuracy)
base_size = 456  # Resize to this
crop_size = 380  # Then crop to this

base_transform = transforms.Compose([
    transforms.Resize(base_size),
    transforms.CenterCrop(crop_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Enhanced test-time augmentation with more variations
def create_tta_transform(resize, crop, flip=False, rotation=0):
    """Create a TTA transform with specific parameters"""
    transform_list = [transforms.Resize(resize)]
    
    if rotation > 0:
        transform_list.append(transforms.RandomRotation(rotation))
    
    if flip:
        transform_list.append(transforms.RandomHorizontalFlip(p=1.0))
        transform_list.append(transforms.CenterCrop(crop))
    else:
        transform_list.append(transforms.CenterCrop(crop))
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transforms.Compose(transform_list)

# Multiple TTA transforms for better accuracy
tta_transforms = [
    create_tta_transform(base_size, crop_size, flip=False),  # Original
    create_tta_transform(base_size, crop_size, flip=True),   # Horizontal flip
    create_tta_transform(base_size, crop_size, flip=False),  # Center crop variant
    create_tta_transform(base_size + 20, crop_size, flip=False),  # Slightly larger
    create_tta_transform(base_size, crop_size, flip=True, rotation=5),  # Flip + slight rotation
]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def classify_image(image_bytes, use_tta=True):
    """Classify an image using test-time augmentation for better accuracy"""
    try:
        # Open image
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        if use_tta:
            # Test-Time Augmentation: Run inference on multiple augmented versions
            # and average the results for better accuracy
            all_outputs = []
            
            with torch.no_grad():
                for tta_transform in tta_transforms:
                    # Apply different augmentation
                    image_tensor = tta_transform(image).unsqueeze(0)
                    output = model(image_tensor)
                    all_outputs.append(output)
            
            # Average predictions from all augmentations
            # Stack outputs: [num_augmentations, num_classes]
            stacked = torch.stack([out.squeeze(0) for out in all_outputs])  # [5, 1000]
            avg_output = stacked.mean(dim=0)  # Average across augmentations: [1000]
            probabilities = F.softmax(avg_output, dim=0)
        else:
            # Single inference (faster but less accurate)
            image_tensor = base_transform(image).unsqueeze(0)
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = F.softmax(outputs[0], dim=0)
        
        # Get top 5 predictions
        top5_prob, top5_idx = torch.topk(probabilities, 5)
        
        predictions = []
        for prob, idx in zip(top5_prob, top5_idx):
            predictions.append({
                'class': imagenet_classes[idx.item()],
                'confidence': round(prob.item() * 100, 2)
            })
        
        return predictions
    except Exception as e:
        raise Exception(f"Error classifying image: {str(e)}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Read image bytes
            image_bytes = file.read()
            
            # Classify image
            predictions = classify_image(image_bytes)
            
            return jsonify({
                'success': True,
                'predictions': predictions
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    print("Starting Flask app...")
    app.run(debug=True, port=5000)
