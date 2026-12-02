from pathlib import Path
import json

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from dataset import potholes, read_content
from regional_dataloader import TRANSFORM, CACHE_PATH, NUM_PROPOSALS
from regional_proposals import RegionProposals
from model import build_model
from NMS import non_max_suppression
from AP import average_precision, mean_average_precision


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pt"

OUTPUT_PATH = ROOT / "results"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NMS_THRESHOLD = 0.5


def load_proposals(image_path, image_size, proposal_generator):
    cache_file = CACHE_PATH / f"{image_path.stem}.npy"

    if cache_file.exists():
        boxes = np.load(cache_file)
    else:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        boxes = proposal_generator.selective_search(image)
        CACHE_PATH.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, boxes)

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)[:NUM_PROPOSALS]
    width, height = image_size
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[valid].astype(np.int32)


def load_ground_truth(image_path, image_size):
    xml_path = image_path.parent.parent / "annotations" / f"{image_path.stem}.xml"
    _, gt_boxes = read_content(str(xml_path))
    boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)

    width, height = image_size
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[valid].tolist()


@torch.inference_mode()
def detect(image_path, model, proposal_generator):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image_size = image.size
        boxes = load_proposals(image_path, image_size, proposal_generator)

        if len(boxes) == 0:
            return [], image_size

        scores = []
        for start in range(0, len(boxes), BATCH_SIZE):
            batch_boxes = boxes[start:start + BATCH_SIZE]
            crops = torch.stack([
                TRANSFORM(image.crop(tuple(map(int, box))))
                for box in batch_boxes
            ]).to(DEVICE)

            logits = model(crops)
            scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    scores = np.concatenate(scores)
    keep = non_max_suppression(boxes, scores, threshold=NMS_THRESHOLD)

    detections = [
        {
            "image_id": image_path.stem,
            "box": boxes[i].tolist(),
            "score": float(scores[i]),
        }
        for i in keep
    ]
    return detections, image_size

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    original_dataset = potholes(None)
    _, test_paths = train_test_split(
        original_dataset.images_path,
        test_size=0.1,
        random_state=42,
    )

    model = build_model(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    proposal_generator = RegionProposals(top_n_props=NUM_PROPOSALS)
    predictions = []
    ground_truth = {}

    for n, path in enumerate(test_paths, start=1):
        image_path = Path(path)
        detections, image_size = detect(image_path, model, proposal_generator)
        predictions.extend(detections)
        ground_truth[image_path.stem] = load_ground_truth(image_path, image_size)
        print(f"{n}/{len(test_paths)}: {image_path.stem} ({len(detections)} boxes after NMS)")

    ap50, precision, recall = average_precision(
        predictions, ground_truth, iou_threshold=0.5
    )
    map5095 = mean_average_precision(predictions, ground_truth)

    print(f"\nAP@0.50: {ap50:.4f}")
    print(f"Mean AP over IoU 0.50-0.95: {map5095:.4f}")

    with (OUTPUT_PATH / "test_detections.json").open("w") as f:
        json.dump(predictions, f, indent=2)


if __name__ == "__main__":
    main()