# Membership Inference Attack on Text Classification Model

This project implements membership inference attacks against a DistilBERT text classification model trained on AG News dataset.

## Project Structure

```
.
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── run_attack.py                      # Main execution script
├── loss_threshold_attack.py           # Loss-threshold based attack
├── shadow_model_attack.py             # Shadow model based attack
├── ensemble_attack.py                 # Ensemble attack combining multiple strategies
├── report.pdf                         # Project report
├── mia_lm_results.txt                 # Generated predictions
├── victim_model_distilbert_agnews/    # Victim model directory
├── validation_samples.csv             # Validation dataset
├── validation_results.txt             # Ground truth for validation
└── sampled.csv                        # Shadow pool / evaluation dataset
```

## Setup

### 1. Environment Setup

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Files

Ensure the following files are present:
- `victim_model_distilbert_agnews/` - Pre-trained victim model
- `validation_samples.csv` - Validation data (1000 samples)
- `validation_results.txt` - Ground truth membership labels for validation
- `sampled.csv` - Shadow pool / evaluation data (10000 samples)

## Running the Attack

The project implements three attack strategies:

### 1. Loss-Threshold Attack (Recommended, Fast)

This attack uses the per-sample loss from the victim model to determine membership. Lower loss indicates training set membership.

```bash
python run_attack.py --method loss
```

**Advantages:**
- Fast (no shadow model training required)
- Simple and effective
- Good baseline performance

**Expected Runtime:** ~2-5 minutes on CPU, <1 minute on GPU

### 2. Ensemble Attack (Best Performance)

Combines multiple signals (loss, confidence, entropy) with optimized weights.

```bash
python run_attack.py --method ensemble
```

**Advantages:**
- Better performance than single-signal attacks
- Automatic weight optimization
- Multiple fallback strategies

**Expected Runtime:** ~3-7 minutes on CPU, ~1 minute on GPU

### 3. Shadow Model Attack (Most Sophisticated)

Trains shadow models and uses a meta-classifier to distinguish members from non-members.

```bash
# Without training shadow models (requires pre-trained models)
python run_attack.py --method shadow

# With shadow model training (slow, requires GPU)
python run_attack.py --method shadow --train-shadow-models \
    --num-shadow-models 3 --shadow-train-size 2000 --shadow-epochs 3
```

**Advantages:**
- Most sophisticated approach
- Can capture complex patterns
- Closer to state-of-the-art research

**Expected Runtime:**
- With pre-trained shadows: ~5-10 minutes
- With training: 2-4 hours (GPU recommended)

## Advanced Options

```bash
# Custom batch size
python run_attack.py --method ensemble --batch-size 64

# Custom output file
python run_attack.py --method loss --output my_predictions.txt

# Shadow model attack with custom parameters
python run_attack.py --method shadow --train-shadow-models \
    --num-shadow-models 5 \
    --shadow-train-size 3000 \
    --shadow-epochs 4 \
    --shadow-lr 3e-5 \
    --attack-classifier random_forest
```

### All Command Line Options

```
--method {loss,ensemble,shadow}    Attack method (default: ensemble)
--victim-model PATH                Path to victim model (default: victim_model_distilbert_agnews)
--validation-csv PATH              Validation samples CSV (default: validation_samples.csv)
--validation-results PATH          Validation ground truth (default: validation_results.txt)
--eval-csv PATH                    Evaluation data CSV (default: sampled.csv)
--output PATH                      Output predictions file (default: mia_lm_results.txt)
--batch-size N                     Inference batch size (default: 32)

Shadow Model Attack Options:
--num-shadow-models N              Number of shadow models (default: 3)
--train-shadow-models              Train shadow models from scratch
--shadow-model-dir PATH            Shadow models directory (default: shadow_models)
--shadow-train-size N              Samples per shadow model (default: 2000)
--shadow-epochs N                  Training epochs (default: 3)
--shadow-lr FLOAT                  Learning rate (default: 2e-5)
--attack-classifier TYPE           Classifier type: random_forest or logistic_regression
```

## Output Format

The script generates `mia_lm_results.txt` with the following format:

```
0 1
1 0
2 0
3 1
...
```

Each line contains:
- Column 1: Zero-based sample index (corresponding to `sampled.csv`)
- Column 2: Prediction (1 = member, 0 = non-member)

## Running Individual Attack Modules

Each attack module can be run standalone for testing:

```bash
# Test loss-threshold attack
python loss_threshold_attack.py

# Test ensemble attack
python ensemble_attack.py

# Test shadow model attack (requires shadow models)
python shadow_model_attack.py
```

## Implementation Details

### Loss-Threshold Attack
- Computes per-sample cross-entropy loss
- Calibrates threshold on validation set to maximize F1 score
- Predicts member if loss ≤ threshold

### Ensemble Attack
- Extracts multiple features: loss, confidence, entropy
- Calibrates separate thresholds for each feature
- Optimizes ensemble weights via grid search on validation set
- Supports three combination methods: loss_only, voting, weighted

### Shadow Model Attack
- Trains N shadow models on random subsets of shadow pool (with replacement)
- Extracts 8-dimensional feature vectors (loss, confidence, entropy, correctness, class probabilities)
- Trains Random Forest or Logistic Regression meta-classifier
- Uses victim model features + meta-classifier for final predictions

## Evaluation Metrics

The attack is evaluated using:
- **F1 Score (Primary)**: Harmonic mean of precision and recall
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **Accuracy**: (TP + TN) / Total

Where:
- TP = True Positives (correctly identified members)
- FP = False Positives (non-members predicted as members)
- TN = True Negatives (correctly identified non-members)
- FN = False Negatives (members predicted as non-members)

## Hardware Requirements

**Minimum:**
- CPU: 4 cores
- RAM: 8 GB
- Storage: 5 GB

**Recommended:**
- GPU: NVIDIA with 8GB+ VRAM (for shadow model training)
- CPU: 8+ cores
- RAM: 16 GB
- Storage: 10 GB

## Expected Performance

Based on validation set results:

| Method | F1 Score | Precision | Recall | Runtime |
|--------|----------|-----------|--------|---------|
| Loss-Threshold | ~0.60-0.70 | ~0.65-0.75 | ~0.55-0.65 | 2-5 min |
| Ensemble | ~0.65-0.75 | ~0.70-0.80 | ~0.60-0.70 | 3-7 min |
| Shadow Model | ~0.55-0.70 | ~0.60-0.75 | ~0.50-0.65 | 5+ min |

Note: Actual performance depends on the specific train/test split and model characteristics.

## Troubleshooting

### Out of Memory Error
```bash
# Reduce batch size
python run_attack.py --method ensemble --batch-size 8
```

### CUDA Not Available
```bash
# The code automatically falls back to CPU
# For faster execution on CPU, reduce batch size
python run_attack.py --method loss --batch-size 16
```

### Missing Dependencies
```bash
# Reinstall all requirements
pip install -r requirements.txt --upgrade
```

### File Not Found Errors
```bash
# Verify all required files exist
ls victim_model_distilbert_agnews/
ls validation_samples.csv validation_results.txt sampled.csv
```

## Citation

If you use this code, please cite:

```bibtex
@misc{mia_text_classification_2025,
  title={Membership Inference Attacks on Text Classification Models},
  author={Your Name},
  year={2025},
  howpublished={Course Project}
}
```

## References

1. Shokri et al. "Membership Inference Attacks Against Machine Learning Models" (2017)
2. Salem et al. "ML-Leaks: Model and Data Independent Membership Inference Attacks" (2019)
3. Yeom et al. "Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting" (2018)

## License

This project is for educational purposes only.

## Contact

For questions or issues, please create an issue in the repository or contact the project maintainer.