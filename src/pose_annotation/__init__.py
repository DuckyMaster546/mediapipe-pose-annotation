"""Paper-aligned benchmark of MediaPipe automated pose annotation against manual MPII annotations.

Modules
-------
data
    Load the processed manual (MPII / "MP2") and MediaPipe keypoint tables.
annotation_metrics
    Compare automated keypoints with manual keypoints (point variance, MSE, error rates).
models
    Dense, Transformer and "GAN" (feed-forward classifier) architectures from the study.
evaluation
    Weighted precision / recall / F1, Cohen's kappa, accuracy and loss.
training
    Train and evaluate one model on one annotation source.
annotate
    Optional MediaPipe re-annotation helpers (requires the `mediapipe` extra).
"""

__version__ = "1.0.0"
