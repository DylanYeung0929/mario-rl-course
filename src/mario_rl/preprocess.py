"""Observation preprocessing and frame stacking.

Pipeline (order matters and is recorded in the report):

    raw RGB 240x256x3 uint8
      -> OpenCV RGB->GRAY
      -> resize to 84x84 (INTER_AREA)
      -> uint8 grayscale frame
      -> stack of 4 frames, oldest first  (4, 84, 84) uint8

Normalisation to [0, 1] is performed inside the network (float()/255), so the
replay buffer and checkpoints keep uint8 observations.  Frame skipping is
handled by the training/evaluation loop because it must stop early when the
environment terminates; the stack is therefore advanced once per decision.
"""
from __future__ import annotations

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray, size: int = 84) -> np.ndarray:
    """Convert one RGB frame (H, W, 3) uint8 to an 84x84 uint8 grayscale frame."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected RGB frame (H,W,3), got {frame.shape}")
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


class FrameStack:
    """Fixed-length deque of preprocessed frames with an explicit reset.

    The stack never carries frames across an episode boundary: ``reset`` fills
    all slots with the first frame of the new episode.
    """

    def __init__(self, k: int = 4, size: int = 84):
        self.k = int(k)
        self.size = int(size)
        self._buf = np.zeros((self.k, self.size, self.size), dtype=np.uint8)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.uint8)
        for i in range(self.k):
            self._buf[i] = frame
        return self._buf

    def push(self, frame: np.ndarray) -> np.ndarray:
        self._buf[:-1] = self._buf[1:]
        self._buf[-1] = frame
        return self._buf

    def get(self) -> np.ndarray:
        return self._buf
