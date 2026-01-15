# Car Retrieval & Classification System

Admission test project for Computer Vision position.

## Project Structure
- `data/`: Dataset storage (Images & Labels).
- `models/`: Trained model weights saved here.
- `src/pipeline.py`: Main inference script integrating Object Detection + Classification.
- `src/adverserialAttack/adversarial_analysis.py`: Script for running adversarial attacks and analysis.
- `training_notebook.ipynb`: Main notebook for Training, Experiments, and Evaluation.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Place data in `data/`
3. Run notebook for training.
4. Run `src/pipeline.py` for inference.

---

# Adversarial Attack Analysis Report

## Overview
This report analyzes the robustness of the car classifier against various adversarial attacks.
For each attack, we visualized two scenarios (if available):
1. **Successful Attack**: Clean image was correctly classified, but adversarial image was misclassified.
2. **Failed Attack**: Clean image was correctly classified, and adversarial image remained correctly classified.

## Performance Metrics
| Attack Method | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Clean | 0.7095 | 0.7473 | 0.7095 | 0.7057 |
| WhiteBox_FGSM | 0.4190 | 0.4429 | 0.4190 | 0.4224 |
| WhiteBox_PGD | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| WhiteBox_BIM | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BlackBox_SimBA | 0.2514 | 0.2741 | 0.2514 | 0.2556 |
| BlackBox_Transfer_FGSM | 0.6201 | 0.6249 | 0.6201 | 0.6164 |
| BlackBox_Transfer_PGD | 0.2682 | 0.2828 | 0.2682 | 0.2537 |

## Confusion Matrices Analysis
### Clean
- Most common error: **sedan** predicted as **suv** (12 times).
<details><summary>Raw Matrix</summary>

```json
[[32, 0, 2, 3, 1], [0, 24, 0, 0, 11], [7, 1, 16, 12, 0], [6, 0, 1, 28, 0], [5, 0, 0, 3, 27]]
```
</details>

### WhiteBox_FGSM
- Most common error: **suv** predicted as **mpv** (20 times).
<details><summary>Raw Matrix</summary>

```json
[[12, 3, 7, 8, 8], [2, 14, 0, 2, 17], [7, 2, 19, 8, 0], [20, 1, 3, 9, 2], [6, 3, 1, 4, 21]]
```
</details>

### WhiteBox_PGD
- Most common error: **suv** predicted as **mpv** (27 times).
<details><summary>Raw Matrix</summary>

```json
[[0, 1, 5, 25, 7], [2, 0, 0, 9, 24], [12, 1, 0, 22, 1], [27, 0, 6, 0, 2], [9, 6, 3, 17, 0]]
```
</details>

### WhiteBox_BIM
- Most common error: **suv** predicted as **mpv** (27 times).
<details><summary>Raw Matrix</summary>

```json
[[0, 0, 4, 26, 8], [2, 0, 0, 10, 23], [12, 1, 0, 22, 1], [27, 0, 7, 0, 1], [9, 9, 2, 15, 0]]
```
</details>

### BlackBox_SimBA
- Most common error: **mpv** predicted as **suv** (18 times).
<details><summary>Raw Matrix</summary>

```json
[[3, 3, 8, 18, 6], [1, 13, 2, 3, 16], [11, 3, 7, 15, 0], [15, 2, 4, 8, 6], [5, 5, 1, 10, 14]]
```
</details>

### BlackBox_Transfer_FGSM
- Most common error: **pickup** predicted as **van** (13 times).
<details><summary>Raw Matrix</summary>

```json
[[22, 5, 3, 4, 4], [3, 17, 2, 0, 13], [3, 1, 28, 4, 0], [12, 1, 3, 17, 2], [2, 2, 0, 4, 27]]
```
</details>

### BlackBox_Transfer_PGD
- Most common error: **mpv** predicted as **suv** (23 times).
<details><summary>Raw Matrix</summary>

```json
[[1, 4, 3, 23, 7], [4, 10, 0, 10, 11], [1, 3, 11, 12, 9], [3, 4, 6, 17, 5], [1, 3, 3, 19, 9]]
```
</details>

## Visualizations
| Attack | Successful Attack (Model Fooled) | Failed Attack (Model Robust) |
|---|---|---|
| WhiteBox_FGSM | ![Success](src/vis_WhiteBox_FGSM_success.png) | ![Failed](src/vis_WhiteBox_FGSM_failed.png) |
| WhiteBox_PGD | ![Success](src/vis_WhiteBox_PGD_success.png) | N/A |
| WhiteBox_BIM | ![Success](src/vis_WhiteBox_BIM_success.png) | N/A |
| BlackBox_SimBA | ![Success](src/vis_BlackBox_SimBA_success.png) | ![Failed](src/vis_BlackBox_SimBA_failed.png) |
| BlackBox_Transfer_FGSM | ![Success](src/vis_BlackBox_Transfer_FGSM_success.png) | ![Failed](src/vis_BlackBox_Transfer_FGSM_failed.png) |
| BlackBox_Transfer_PGD | ![Success](src/vis_BlackBox_Transfer_PGD_success.png) | ![Failed](src/vis_BlackBox_Transfer_PGD_failed.png) |
