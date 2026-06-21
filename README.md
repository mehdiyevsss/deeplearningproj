# EEG Motor Imagery Classification

**Course:** Deep Learning and Big Data (AIN)
**Dataset:** EEG Motor Movement/Imagery Dataset (60 subjects, 7444 recordings)

---

## Project Goal

Given a short brain signal recording (500 time steps × 16 EEG channels), predict:

- **Task 1 – Multi-class:** Which exercise was the person doing? (14 classes: tasks 1–7 and task 8 sub-tasks 1–7)
- **Task 2 – Binary:** Was the person actually moving, or just imagining it? (M vs I)

---

## Two Models

| | Model 1 | Model 2 |
|---|---|---|
| **Name** | 1D CNN (from scratch) | EEGNet (published architecture) |
| **Approach** | Built and designed manually | Known EEG-specific architecture |
| **Framework** | PyTorch | PyTorch |

---

## Project Structure

```
deeplearning/
├── data/
│   ├── __init__.py
│   └── dataset.py       # Dataset loading & preprocessing
├── models/
│   ├── __init__.py
│   ├── cnn1d.py         # Model 1: 1D CNN from scratch
│   └── eegnet.py        # Model 2: EEGNet alternative
├── train.py             # Training loop
├── evaluate.py          # Evaluation & metrics
├── config.py            # All settings in one place
├── notebook.ipynb       # Full workflow notebook
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Open the notebook
```bash
jupyter notebook notebook.ipynb
```

Or run training directly:
```bash
python train.py --task multiclass --model cnn1d
python train.py --task binary --model eegnet
```

---

## Dataset Path

Update `config.py` to point to your dataset folder:
```python
DATA_ROOT = "/home/mehdiyev/Desktop/deeplearningdataset"
```
