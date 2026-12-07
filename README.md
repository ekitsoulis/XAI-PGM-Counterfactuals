# XAI-PGM-Counterfactuals

This repository contains the Python code developed as part of my MSc dissertation on Explainable Artificial Intelligence (XAI) for medical image classification.

Whilst a Convolutional Neural Network (CNN) can classify a chest X-ray as Normal or Pneumonia, the classification alone provides limited insight into the reasoning behind the prediction. What I wanted to investigate was whether the features extracted by a CNN could be used to construct a more structured explanation through probabilistic reasoning, rather than relying solely on visual explanations such as heatmaps.

The project combines three approaches:

1. CNN feature extraction
2. Region-based prototype similarity
3. Bayesian Network counterfactual analysis

The objective is to explore whether regional features extracted by a CNN can be incorporated into a probabilistic model, allowing us to examine counterfactual questions such as:

> How would the estimated probability of a class change if a specific image region were to move from medium to high similarity?

The purpose of this research is to investigate model explainability, not to develop or validate a clinical diagnostic tool.

---

## The problem

Deep learning models can perform well on image classification tasks, although the reasoning behind their predictions is not directly accessible. Established XAI methods, such as Grad-CAM, LIME and SHAP, provide useful visual explanations of the contribution of different image regions. However, these explanations do not, on their own, provide a structured probabilistic representation of the relationships between those regions.

The approach I wanted to explore was to use the CNN as a feature extractor and subsequently construct a Bayesian Network (BN) based on regional feature similarity states.

In essence, the CNN extracts visual features from the image, the Bayesian Network models the statistical dependencies between regional feature states, and the counterfactual analysis examines how changes in individual states affect the estimated class probability within the probabilistic model.

---

## The dataset

- **Dataset:** Chest X-Ray Images (Pneumonia), Kaggle
- **Classification task:** Binary classification (Normal vs Pneumonia)
- **Input image size:** 150 × 150 pixels
- **Regional division:** 3 × 3 grid

The nine regions correspond to spatial positions within the image rather than medically annotated anatomical regions of the lungs. I opted for this approach to ensure that the method remained automatic and did not depend on manual medical annotation.

| Region | Position |
|---|---|
| `region_0` | Upper-left |
| `region_1` | Upper-centre |
| `region_2` | Upper-right |
| `region_3` | Middle-left |
| `region_4` | Centre |
| `region_5` | Middle-right |
| `region_6` | Lower-left |
| `region_7` | Lower-centre |
| `region_8` | Lower-right |


---

## Methodology

### 1. CNN training

I trained a CNN to distinguish between Normal and Pneumonia chest X-ray images. The architecture was intentionally kept relatively simple:

```text
Input image
-> Conv2D + MaxPooling
-> Conv2D + MaxPooling
-> Conv2D + MaxPooling
-> Flatten
-> Dense
-> Dropout
-> Sigmoid output
```

The CNN remains the classification model, whilst the Bayesian Network is introduced at a subsequent stage for explanatory purposes, rather than as a replacement for the CNN.

### 2. Feature extraction

I selected the last convolutional layer for feature extraction, as it captures more abstract visual patterns than the earlier layers whilst retaining spatial information.

Given that the proposed method is based on regional analysis, retaining this spatial information is important for constructing a meaningful probabilistic representation of the regional evidence.

### 3. Image splitting

Each image is divided into a 3 × 3 grid. The CNN-derived features associated with each region are then extracted and converted into a more compact representation.

### 4. Regional prototypes

For each of the nine regions, the following process is applied:

```text
CNN features
-> Global average pooling
-> PCA dimensionality reduction
-> K-Means prototype
-> Cosine similarity to the prototype
```

The purpose of a prototype is to provide a learned reference point against which the extracted features of a particular region can be compared. It does not necessarily correspond to a medically identifiable pattern or anatomical characteristic.

### 5. Discretisation of similarity scores

The cosine similarity scores are discretised into three states:

```text
low, medium, high
```

The resulting regional similarity states are used to represent the regional variables in the Bayesian Network.

### 6. Bayesian Network

The Bayesian Network is constructed using the discretised regional similarity data and the class label.

- **Nodes:** `region_0` to `region_8`, and `label`
- **Structure learning:** Hill Climb Search with K2 Score
- **Parameter estimation:** Maximum Likelihood Estimation

By modelling the statistical dependencies between these variables, the BN provides a structured probabilistic representation of the regional evidence extracted from the CNN.

### 7. Counterfactual explanations

For each region, I examine how the estimated class probability changes when its similarity state is altered.

For instance:

```text
region_7: medium -> high
Original probability: 52.53%
New probability:      84.00%
Difference:           +31.47 percentage points
```

This allows the result to be expressed in a more interpretable, rule-based form:

> In this experiment, changing the similarity state of `region_7` from medium to high increased the estimated probability of the Pneumonia class within the Bayesian Network.

---

## Experimental results

### Counterfactual changes in regional states

| Changed region | Change | Original probability | New probability | Difference (pp) |
|---|---|---:|---:|---:|
| `region_7` | Medium → High | 52.53% | 84.00% | +31.47 |
| `region_7` | Medium → Low | 52.53% | 26.00% | −26.53 |
| `region_4` | Medium → Low | 52.53% | 29.00% | −23.53 |
| `region_0` | Low → Medium | 52.53% | 68.00% | +15.47 |
| `region_4` | Medium → High | 52.53% | 66.00% | +13.47 |

*Differences are calculated from the displayed probabilities and expressed in percentage points (pp).*

Of the regional changes presented above, `region_7` exhibited the largest change in estimated class probability. Whilst this finding is of interest from an explainability perspective, it should not, in isolation, be given a medical interpretation. It indicates that the lower-centre grid region had the strongest observed effect on the estimated class probability within this particular learned probabilistic model.

---

## Comparison with other XAI methods

To evaluate the extent to which the proposed method aligns with established XAI approaches, I compared the regional ranking derived from the Bayesian Network counterfactual analysis with the rankings obtained from Grad-CAM, LIME and SHAP.

| Method | Spearman's ρ | p-value | Weighted ranking score | p-value |
|---|---:|---:|---:|---:|
| LIME | 0.133 | 0.733 | 0.8973 | 0.001 |
| SHAP | 0.300 | 0.4328 | 0.9568 | 0.0001 |
| Grad-CAM | 0.7667 | 0.0159 | 0.9899 | 0.0001 |

Among the three methods examined, Grad-CAM exhibited the strongest agreement with the Probabilistic Graphical Model (PGM)-based counterfactual ranking, according to both ranking measures.

Whilst these findings provide some supporting evidence for the proposed approach, they should be interpreted with caution, taking into account the sample size, the discretisation method and the use of grid-based regions. Agreement between the methods does not, in itself, establish the validity of the explanations.

---


## Visual examples

### Bayesian Network

![Bayesian Network](images/BN.png)

### Training and validation curves

![Training and Validation](images/Training_Validation.png)

### 3 x 3 image grid

![Divided X-ray](images/Xray_divided.png)

### LIME

![LIME Explanation](images/LIME.png)

### SHAP

![SHAP Explanation](images/SHAP.png)

### Grad-CAM

![Grad-CAM Explanation](images/GradCAM.png)

---

## Repository structure

```text
.
├── Evangelos_Kitsoulis_Dissertation's_Python_Code.py
├── images/
│   ├── BN.png
│   ├── GradCAM.png
│   ├── LIME.png
│   ├── SHAP.png
│   ├── Training_Validation.png
│   └── Xray_divided.png
├── README.md
├── LICENCE
└── requirements.txt
```

---

## How to run

Clone the repository:

```bash
git clone https://github.com/ekitsoulis/XAI-PGM-Counterfactuals.git
cd XAI-PGM-Counterfactuals
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the Kaggle Chest X-Ray Images dataset and update the local path in the script:

```python
data_dir = "path/to/chest_xray"
```

The original code was developed locally on Windows, so the path must be changed before running it elsewhere.

---

## Future improvements

The code was developed primarily for research and experimentation rather than as a production-ready software package. There are, consequently, several aspects of its implementation that could be improved:

1. Reorganise the existing Python script into separate modules.
2. Move dataset paths and experimental parameters into a configuration file.
3. Develop a demonstration notebook using a limited sample of the dataset.
4. Store experimental outputs in a structured `results/` directory.
5. Introduce tests for image splitting, feature extraction, similarity calculations and counterfactual generation.
6. Evaluate the Bayesian Network on a larger sample, provided that sufficient memory is available.


---

## Limitations

The main limitations of the proposed approach are:

- Whilst the 3 × 3 grid allows for automatic regional analysis, it provides a relatively coarse representation of the image.
- The regions do not correspond to medically annotated anatomical areas.
- The Bayesian Network represents learned statistical dependencies rather than clinically validated causal relationships.
- The counterfactual results depend on the discretisation of similarity scores into low, medium and high states.
- The sample used for the Bayesian Network analysis was constrained by the available memory.

Taking these limitations into account, the project should be regarded as an investigation into the potential of probabilistic graphical models to explain CNN-based image classification, rather than as a clinically validated method for medical diagnosis.

