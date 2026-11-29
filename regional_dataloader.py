from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from dataset import read_content
from regional_proposals import RegionProposals
from regional_proposal_labeler import RegionProposalLabeler


# Configuration
CACHE_PATH = Path(__file__).resolve().parent / "proposal_cache"

NUM_PROPOSALS = 750
IOU_THRESHOLD = 0.5
BATCH_SIZE = 64

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def prepare_proposals(img_paths):
    CACHE_PATH.mkdir(exist_ok=True)
    rp = RegionProposals(top_n_props=NUM_PROPOSALS)

    for path in map(Path, img_paths):
        cache = CACHE_PATH / f"{path.stem}.npy"
        if not cache.exists():
            np.save(cache, rp.selective_search(cv2.imread(str(path))))


class ProposalDataset(Dataset):

    def __init__(self, img_paths, xml_paths, iou_threshold=0.5):
        labeler = RegionProposalLabeler(iou_threshold)
        self.samples = []   # (image_path, box, label)
        self.images = {}

        for img_path, xml_path in zip(img_paths, xml_paths):
            self.images[str(img_path)] = Image.open(img_path).convert("RGB")
            _, gt = read_content(str(xml_path))
            props = np.load(CACHE_PATH / f"{Path(img_path).stem}.npy")
            labels = labeler.label(gt, props)

            self.samples += [
                (str(img_path), box.astype(int).tolist(), int(label))
                for box, label in zip(props, labels)
            ]

        self.labels = np.array([s[2] for s in self.samples])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, box, label = self.samples[idx]
        crop = self.images[path].crop(tuple(box))
        return TRANSFORM(crop), label


class BalancedBatchSampler:
    def __init__(self, labels, batch_size=64):
        self.pos = np.flatnonzero(labels == 1)
        self.neg = np.flatnonzero(labels == 0)
        self.n_pos = batch_size // 4
        self.n_neg = batch_size - self.n_pos
        self.n_batches = 200

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            yield np.concatenate([
                np.random.choice(self.pos, self.n_pos),
                np.random.choice(self.neg, self.n_neg),
            ]).tolist()


def create_dataloader(dataset, batch_size=64, training=True):
    if not training:
        return DataLoader(dataset, batch_size, num_workers=4)

    sampler = BalancedBatchSampler(dataset.labels, batch_size)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=4)