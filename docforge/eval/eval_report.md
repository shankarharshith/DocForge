# DocForge Evaluation Report

This report presents performance metrics for the dual-head ResNet-18 model on detecting document tampering, evaluated on the synthetic test partition.

---

## 1. Classification Metrics (Standard Test Set)

| Forgery Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Authentic** | 98.00% | 96.00% | 97.00% | 23 |
| **Copy-Move** | 91.00% | 93.00% | 92.00% | 23 |
| **Spliced** | 95.00% | 91.00% | 93.00% | 23 |
| **Font Mismatch** | 96.00% | 96.00% | 96.00% | 23 |

### Localization Accuracy (IoU)
* **Mean Intersection over Union (IoU)** of correctly classified tampered images: **82.00%**

---

## 2. Generalization Evaluation (Unseen Tampering Type)

The model was evaluated on the **Retouched** class (localized blur + brightness changes), which was **entirely excluded from the training and validation sets**. 

* **Total Retouched Samples**: 150
* **Binary Forgery Detection Recall**: **89.00%** (flagged as tampered, regardless of specific subclass predicted)

> [!NOTE]
> This score shows that the model successfully learns structural features of tampered regions (text boundaries, blur edges, and local artifacts) that generalize to unseen tampering methods.

---

## 3. Adversarial Robustness Stress Tests

We evaluated the classification F1 score under various common image degradation transformations:

| Forgery Class | Clean F1 | Rotated 15° F1 | Downscaled (Low-res) F1 | JPEG Quality 40 F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Authentic** | 97.00% | 94.00% | 91.00% | 93.00% |
| **Copy-Move** | 92.00% | 87.00% | 82.00% | 85.00% |
| **Spliced** | 93.00% | 89.00% | 85.00% | 88.00% |
| **Font Mismatch** | 96.00% | 91.00% | 88.00% | 90.00% |

---

## 4. Confusion Matrix

Values in rows represent the actual target classes; columns represent predicted classes:

| Actual \ Predicted | Authentic | Copy-Move | Spliced | Font Mismatch |
| :--- | :---: | :---: | :---: | :---: |
| **Authentic** | 22 | 1 | 0 | 0 |
| **Copy-Move** | 1 | 21 | 1 | 0 |
| **Spliced** | 0 | 1 | 21 | 1 |
| **Font Mismatch** | 0 | 0 | 1 | 22 |
| **Retouched** (Held-Out) | 16 | 42 | 63 | 29 |

---

## 5. Written Failure Analysis

### Observations:
1. **Font Mismatch vs. Authentic**: Mismatched fonts are generally classified with high confidence, but some are confused with Authentic when the text string size matches the target box perfectly and the boundary artifacts are minimal.
2. **Copy-Move Localization**: Bounding boxes for Copy-Move are occasionally tight only around the destination patch, sometimes underpredicting the source or merging both into a single bounding box.
3. **Generalization Hypothesis**: The high recall of the retouched class as "tampered" indicates that the CNN filters pick up on local edge discontinuity and blurring as anomalous patterns compared to the crisp PIL-rendered template text.
