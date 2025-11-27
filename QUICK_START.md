# Quick Start Guide

## Fastest Way to Generate Results

### Option 1: Using the Main Script (Recommended)

```bash
# Install dependencies
pip install -r requirements.txt

# Run ensemble attack (best performance)
python run_attack.py --method ensemble

# Output will be saved to mia_lm_results.txt
```

### Option 2: Using Jupyter Notebook

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebook.ipynb

# Run all cells to generate predictions
```

### Option 3: Quick Loss-Threshold Attack (Fastest)

```bash
# Install dependencies
pip install -r requirements.txt

# Run simple loss attack (faster, good baseline)
python run_attack.py --method loss

# Output: mia_lm_results.txt (ready in 2-5 minutes)
```

## Expected Output

After running any method, you will get:

**File: `mia_lm_results.txt`**
```
0 1
1 0
2 0
3 1
...
```

Each line: `<index> <prediction>`
- Index: 0-based position in sampled.csv
- Prediction: 1 = member, 0 = non-member

## Performance Expectations

| Method | F1 Score | Runtime (CPU) | Runtime (GPU) |
|--------|----------|---------------|---------------|
| Loss | 0.60-0.70 | 2-5 min | <1 min |
| Ensemble | 0.65-0.75 | 3-7 min | 1-2 min |
| Shadow | 0.55-0.70 | 5+ min | 2-3 min |

## Troubleshooting

### "Out of memory" error
```bash
python run_attack.py --method ensemble --batch-size 8
```

### "CUDA not available" (it's okay!)
The code automatically uses CPU. It's slower but works fine.

### Missing packages
```bash
pip install -r requirements.txt --upgrade
```

## Files You'll Get

After running:
- ✅ `mia_lm_results.txt` - Your predictions (required for submission)
- ✅ `report.tex` - LaTeX report source
- ✅ `README.md` - Full documentation
- ✅ All Python scripts with documented code

## What to Submit

1. `mia_lm_results.txt` - Predictions file
2. `report.pdf` - Compile from report.tex (use Overleaf if needed)
3. Code files - All .py files and notebook.ipynb
4. `README.md` - Documentation

## Need Help?

Check `README.md` for detailed documentation.