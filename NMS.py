import numpy as np
from regional_proposal_labeler import RegionProposalLabeler


def non_max_suppression(boxes, scores, threshold=0.5):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).ravel()

    if len(boxes) != len(scores):
        raise ValueError("Boxes and scores must have the same length")

    order = np.argsort(scores)[::-1]
    keep = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)

        remaining = order[1:]

        if len(remaining) == 0:
            break

        overlaps = RegionProposalLabeler.iou(
            boxes[i:i+1], boxes[remaining]
        ).ravel()

        order = remaining[overlaps <= threshold]

    return np.array(keep, dtype=np.int64)