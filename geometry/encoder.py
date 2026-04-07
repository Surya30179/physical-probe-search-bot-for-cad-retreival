import torch
import cv2
import numpy as np

model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def get_model():
    global model
    if model is None:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        model.to(device)
        model.eval()
    return model

DIM = 384   # DINOv2 ViT-S14 output

def encode_sketch(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return np.zeros(DIM, dtype="float32")

    edges = cv2.Canny(img, 50, 150)

    mask = edges > 0
    if np.any(mask):
        coords = np.argwhere(mask)
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        edges = edges[y0:y1+1, x0:x1+1]

    img = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    img = cv2.resize(img, (224,224))

    img = img.astype("float32") / 255.0
    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = get_model()(img)

    v = feat.squeeze().cpu().numpy().astype("float32")

    # normalize
    n = np.linalg.norm(v)
    if n > 0:
        v /= n

    return v
