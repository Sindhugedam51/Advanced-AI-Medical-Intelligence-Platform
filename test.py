import torch
from PIL import Image
from torchvision import transforms
from models.model import get_model

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Model
model = get_model()
model.load_state_dict(torch.load("models/model.pth", map_location=device))
model.to(device)
model.eval()

# Image Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Path to a test image
image_path = "dataset/chest_xray/test/NORMAL/IM-0001-0001.jpeg"

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, 1).item()

classes = ["NORMAL", "PNEUMONIA"]

print("Prediction:", classes[prediction])