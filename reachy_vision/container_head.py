"""Selective classifier on the same frozen YOLO features used during training."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

WEIGHTS = Path(__file__).resolve().parent / "models" / "container_head.npz"
MINIMUM = {
    "can": 0.55, "carton": 0.74, "cup": 0.66, "box": 0.70,
    "glass bottle": 0.73, "plastic bottle": 0.73,
}


class ContainerHead:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.classes = data["classes"].tolist()
            self.weights = data["weights"]
            self.bias = data["bias"]
        self.lock = Lock()

    def classify(self, frames, boxes):
        import torch
        from item_classifier import embed, item_crop

        paired = [item_crop(frame, box) for frame, box in zip(frames, boxes)]
        # A located crop and the center crop are two views of the same presenter area.
        center = [item_crop(frame, None) for frame in frames] if any(boxes) else []
        with self.lock, torch.inference_mode():
            previous = torch.get_num_threads()
            try:
                if previous > 4:
                    torch.set_num_threads(4)
                features = embed([*paired, *center])
            finally:
                if previous > 4:
                    torch.set_num_threads(previous)
        logits = features @ self.weights.T + self.bias
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
        results = [self._agreement(scores[:len(frames)])]
        if center:
            results.append(self._agreement(scores[len(frames):]))
        matches = [result for result in results if result is not None]
        if len({match[0] for match in matches}) != 1:
            return None
        return max(matches, key=lambda match: match[1])

    def _agreement(self, scores):
        order = np.argsort(scores, axis=1)
        labels = order[:, -1]
        index = labels[-1]
        if np.any(labels != index):
            return None
        label = self.classes[index]
        if label not in MINIMUM:
            return None
        confidence = scores[:, index]
        margin = confidence - np.take_along_axis(scores, order[:, -2:-1], axis=1)[:, 0]
        single = len(scores) == 1
        if min(confidence) < MINIMUM[label] + (0.10 if single else 0) or min(margin) < 0.18:
            return None
        return label, float(confidence.mean())


@lru_cache(maxsize=1)
def get_container_head():
    return ContainerHead(WEIGHTS) if WEIGHTS.is_file() else None
