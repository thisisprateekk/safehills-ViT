from transformers import ViTForImageClassification, ViTImageProcessor
from torchvision import transforms
from PIL import Image
import torch
import sys

# Load the trained model and processor
model = ViTForImageClassification.from_pretrained("./vit-terrain")
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model.eval()

# Define your class labels (must match training order)
labels = ['landslide', 'fog', 'damaged_road', 'normal']

# Image transformation pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

# Get image path from command-line or hardcode for now
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    image_path = "test2.jpg"  # Default test image

# Load and preprocess the image
img = Image.open(image_path).convert("RGB")
pixel_values = transform(img).unsqueeze(0)  # Add batch dimension

# Perform inference
with torch.no_grad():
    outputs = model(pixel_values)
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()

# Output
print("✅ Test image path:", image_path)
print("👉 Predicted class:", labels[predicted_class_idx])
