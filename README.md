# MediaPipe Pose Annotation Benchmark

Code for the paper **"Viability of Automating Annotation Through MediaPipe's Effectiveness on Pose Points Model Accuracy"** by Dhruv Jena, Daksh Jain and Anthony Mauro (advisor), published in the *Journal of Student Research*, Volume 14, Issue 1 (2025). The study compares MediaPipe Pose keypoints with the manual annotations in the MPII Human Pose dataset, then trains activity-label classifiers on each set of keypoints.

This repository refactors the original notebook exploration, [TheDhruvJena/MP2_Research](https://github.com/TheDhruvJena/MP2_Research), into a typed Python package with a command-line interface and tests.

## Results

**Annotation comparison (MediaPipe vs. manual MPII, 15,790 people):**

| Metric | Reported in paper | Reproduced here |
| --- | --- | --- |
| Point Variance | 1,432,488.9476 | 1,432,488.9476 |
| Mean Squared Error | 46,209.3209 | 46,209.3209 |
| Error rate, 50 px threshold | 98.85% | 98.85% |

All three paper values are reproduced exactly from the processed tables ([results/annotation_metrics.json](results/annotation_metrics.json)).

The 98.85% figure is measured per person, not per joint: the original code sums the squared error over all coordinates of a person before comparing with 50 px. Measured per joint, **29.19%** of annotated joints are more than 50 px from the manual annotation, and the median joint is **25.88 px** away. The largest median errors are on the four MPII joints that MediaPipe does not track directly and that the study approximated with other landmarks: pelvis (left hip, 40.9 px), thorax (right shoulder, 51.0 px), upper neck (nose, 51.0 px) and head top (left ear, 65.3 px). Shoulders, elbows and wrists have median errors of 13.4 to 15.7 px. Per-joint numbers are in [results/per_joint_metrics.csv](results/per_joint_metrics.csv).

![Median MediaPipe error by joint](results/figures/median_error_by_joint.png)

**Activity classification (predicting the MPII activity ID from keypoints):**

| Model | Keypoints | Precision | Recall | F1 | Cohen's kappa | Test accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Dense, paper | MP2 (manual) | 0.3076 | 0.2831 | 0.2742 | 0.2810 | – |
| Dense, paper | MediaPipe | 0.3523 | 0.3277 | 0.3167 | 0.3258 | – |
| Dense, local rerun (500 epochs, CPU) | MP2 (manual) | 0.2971 | 0.2894 | 0.2671 | 0.2873 | 0.2894 |
| Dense, local rerun (500 epochs, CPU) | MediaPipe | 0.2846 | 0.2796 | 0.2544 | 0.2775 | 0.2796 |

Paper values are from Table 1, with dataset labels taken from the original notebook outputs: in the published table the Dense and Transformer rows list the two datasets the other way round from the notebook that produced them. The paper's "Accuracy" column for Dense and Transformer matches the final training-epoch accuracy rather than test accuracy, so it is left out here. Local reruns are in [results/local_benchmark/](results/local_benchmark/).

The local Dense rerun lands close to the notebook's precision, recall, F1 and kappa on the manual keypoints. On the MediaPipe keypoints it scores lower than the paper (F1 0.2544 vs. 0.3167), so the paper's finding that MediaPipe-trained models scored slightly higher is not reproduced in this rerun. Training was not seeded in the original notebooks, and TensorFlow versions differ, so exact agreement is not expected.

## Limitations and current status

* The annotation comparison is fully reproduced.
* The Dense classifier was rerun locally for 500 epochs on CPU on both keypoint sets.
* The Transformer and the model reported as "GAN" are implemented with the paper's architectures and training settings and can be run with `python -m pose_annotation benchmark`, but they were not rerun to completion here.
* The notebook cell behind the paper's "GAN" rows is a plain feed-forward classifier (Dense(128), 13 × Dense(64), softmax) with no generator or discriminator. The name is kept so results line up with Table 1.

## Method

1. **Data.** `data/MP2_Processed.csv` holds the manual MPII keypoints and `data/MediaPipe_MP2_Processed.csv` holds the MediaPipe keypoints for the same 15,790 people. Each row has 16 joints as `(x, y)` pixel coordinates and the activity ID. Where an image had several annotated people, the original notebook kept the person closest to the MediaPipe detection, and images where MediaPipe found no pose were dropped.
2. **Annotation comparison.** Point variance, MSE and error rate as computed in the original notebook, plus per-joint distances that skip manual joints stored as `(0, 0)` (not annotated).
3. **Classification.** An 80/20 split with `random_state=42`, then the Dense network (11 × Dense(128)), the Transformer (the same Dense stack followed by one multi-head attention layer) or the "GAN" classifier, evaluated with weighted precision, recall and F1, Cohen's kappa and accuracy.

Two more details of the original notebooks are kept for reproducibility and documented in the code: the saved CSV row index was passed to the models as a 33rd input feature, and the annotation metrics left out the right-ankle x column.

## Quickstart

```bash
git clone https://github.com/DuckyMaster546/mediapipe-pose-annotation.git
cd mediapipe-pose-annotation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
PYTHONPATH=src python -m pose_annotation compare --output-dir results     # annotation comparison, a few seconds
PYTHONPATH=src python -m pose_annotation train --model dense --dataset mp2  # one classifier, paper epoch count
PYTHONPATH=src python -m pose_annotation benchmark                          # all models on both keypoint sets
pytest -q                                                                   # 21 tests
```

[notebooks/annotation_analysis.ipynb](notebooks/annotation_analysis.ipynb) walks through the comparison. Rebuilding the MediaPipe annotations from raw MPII images needs `pip install -r requirements-annotation.txt` and the [MPII Human Pose dataset](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset), which is distributed for research use and is not included here.

## Repository layout

```
data/                  processed manual and MediaPipe keypoint tables, with schema notes
notebooks/             annotation_analysis.ipynb walkthrough
results/               reproduced annotation metrics, per-joint CSV, figures, local Dense reruns
src/pose_annotation/   data loading, annotation metrics, models, evaluation, training, CLI
tests/                 pytest suite
```

## Citation

```bibtex
@article{jena2025mediapipe,
  title   = {Viability of Automating Annotation Through MediaPipe's Effectiveness on Pose Points Model Accuracy},
  author  = {Jena, Dhruv and Jain, Daksh and Mauro, Anthony},
  journal = {Journal of Student Research},
  volume  = {14},
  number  = {1},
  year    = {2025},
  issn    = {2167-1907},
  url     = {https://www.jsr.org/hs}
}
```

## Credits

* Paper authors: Dhruv Jena, Daksh Jain and Anthony Mauro (advisor).
* Original notebooks and processed CSVs: [TheDhruvJena/MP2_Research](https://github.com/TheDhruvJena/MP2_Research) by Dhruv Jena.
* Manual annotations: MPII Human Pose dataset, Andriluka et al., CVPR 2014. Pose estimator: Google MediaPipe Pose.

## License

Code is released under the [Apache License 2.0](LICENSE). The MPII data remains under the MPII dataset's own terms.
