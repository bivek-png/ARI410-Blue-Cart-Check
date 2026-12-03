# Blue Cart Check — Phase 2b

Course-only experiment. Obtain the original competition ZIP through authorized course access; the dataset is not redistributed here.

## Reproduction

Use Python 3.13 and install the pinned dependencies:

```bash
pip install -r requirements.txt
python run.py /path/to/blue-cart-check.zip
```

The script uses the provided train/val split, seed 42, RGB images padded to 96x96, HOG, channel histograms and 12x12 RGB pixel features. It fits standardization on training data only. The majority baseline, run1 (balanced logistic regression, C=0.1), and run2 (64-unit MLP, alpha=0.1, learning rate 0.001, 100 iterations) are evaluated using four-class macro-F1. Each model is then refitted on all 463 labeled images to predict the 154 test images. The output CSVs follow sample submission ordering. No test labels are used. The MLP reached its iteration limit without convergence. No hyperparameter sweep was performed. Public leaderboard scores are not available from local experiments; record actual Kaggle scores separately if submissions are permitted.

AI assistance: ChatGPT generated and executed the experiment code and assisted with interpretation and documentation. Review the code and results before submission.
