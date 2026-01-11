# Image Classifier ML App

A beautiful web application that uses deep learning to classify images. Upload any image and discover what's in it using a high-accuracy EfficientNet-B3 model with test-time augmentation.

## Features

- 🖼️ **Image Upload**: Drag & drop or click to upload images
- 🤖 **AI Classification**: Uses EfficientNet-B3 (more accurate than ResNet50) with test-time augmentation
- 📊 **Top 5 Predictions**: Shows the top 5 most likely classifications with confidence scores
- 🎨 **Modern UI**: Beautiful, responsive interface with smooth animations
- ⚡ **High Accuracy**: Test-time augmentation improves prediction accuracy by averaging multiple augmented views

## Setup

1. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```
   (Make sure your virtual environment is activated)

4. **Open your browser:**
   Navigate to `http://localhost:5000`

## Usage

1. Click the upload area or drag & drop an image
2. Wait for the AI to analyze your image (first run may take a moment to load the model)
3. View the top 5 predictions with confidence percentages
4. Upload another image to try again!

## Supported Formats

- JPEG/JPG
- PNG
- GIF
- WEBP

Maximum file size: 16MB

## How It Works

The app uses a pre-trained EfficientNet-B3 model (more accurate than ResNet50) trained on the ImageNet dataset (over 1 million images across 1000 categories). When you upload an image, it:

1. Applies test-time augmentation (TTA): creates multiple augmented versions (original, flipped, different crops)
2. Runs inference on each augmented version
3. Averages the predictions for improved accuracy
4. Returns the top 5 most likely classifications with confidence scores

**Why TTA helps**: By averaging predictions from multiple views of the same image, the model becomes more robust to variations in angle, lighting, and cropping, leading to better accuracy.

## Technical Details

- **Backend**: Flask (Python)
- **ML Framework**: PyTorch with torchvision
- **Model**: EfficientNet-B3 with ImageNet weights (more accurate than ResNet50)
- **Technique**: Test-Time Augmentation (TTA) for improved accuracy
- **Frontend**: Vanilla HTML/CSS/JavaScript

## Notes

- The first time you run the app, PyTorch will download the pre-trained model weights (~75MB for EfficientNet-B4)
- Model inference runs on CPU by default (GPU support available if CUDA is installed)
- **Important**: ImageNet has 1000 classes but doesn't include many everyday items like "t-shirt", "jeans", or specific clothing items. It focuses on objects, animals, vehicles, food, etc. For items not in ImageNet, the model will give the closest match from available classes, which may seem incorrect.
- The app now uses 5 different augmentations (TTA) for each image, which improves accuracy but takes ~5x longer than single inference