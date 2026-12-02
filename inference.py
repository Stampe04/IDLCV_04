from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from dataset import potholes, read_content
from regional_dataloader import TRANSFORM, CACHE_PATH
from model import build_model
from AP import average_precision, mean_average_precision
from NMS import non_max_suppression

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = potholes(None)
train_imgs, test_imgs, train_xmls, test_xmls = train_test_split(
    dataset.images_path, dataset.annotations_path,
    test_size=0.1, random_state=42,
)

model = build_model(pretrained=False).to(device)
model.load_state_dict(torch.load("model.pt", map_location=device))
model.eval()

predictions, ground_truth = [], {}

with torch.no_grad():
    for img_path, xml_path in zip(test_imgs, test_xmls):
        name = Path(img_path).stem
        image = Image.open(img_path).convert("RGB")
        boxes = np.load(CACHE_PATH / f"{name}.npy")     

        scores = []
        for i in range(0, len(boxes), 64):
            crops = torch.stack([
                TRANSFORM(image.crop(tuple(b.astype(int)))) for b in boxes[i:i + 64]
            ])
            scores.append(model(crops.to(device)).softmax(1)[:, 1].cpu())
        scores = torch.cat(scores).numpy()

        keep = non_max_suppression(boxes, scores, threshold=0.5)
        predictions += [
            {"image_id": name, "box": boxes[i].tolist(), "score": float(scores[i])}
            for i in keep
        ]
        ground_truth[name] = read_content(str(xml_path))[1]

ap50, precision, recall = average_precision(predictions, ground_truth, iou_threshold=0.5)
print(f"AP@0.50: {ap50:.4f}")
print(f"mAP@0.50:0.95: {mean_average_precision(predictions, ground_truth):.4f}")