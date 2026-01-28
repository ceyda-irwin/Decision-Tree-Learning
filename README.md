# Decision Tree Learning Algorithm - Entropy vs Gini Comparison

This project implements a decision tree learning algorithm from scratch with support for both Entropy and Gini Index impurity metrics, and compares their performance on the Iris dataset.

## Files

- **`decision_tree.py`**: Main implementation file containing:
  - `DecisionTree` class with full implementation
  - Both Entropy and Gini Index metrics
  - Depth selection using validation set
  - Performance evaluation and comparison
  - Visualization generation

- **`report.md`**: Comprehensive report with:
  - Dataset details
  - Methodology explanation
  - Performance comparison
  - Analysis and discussion

- **`requirements.txt`**: Python dependencies

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the implementation:
```bash
python decision_tree.py
```

3. View results:
   - Console output will show detailed metrics
   - `decision_tree_comparison.png` will contain all comparison plots

## Features

- ✅ Decision tree implemented from scratch (no sklearn DecisionTreeClassifier used)
- ✅ Both Entropy and Gini Index metrics
- ✅ Automatic optimal depth selection
- ✅ Train/Validation/Test split (60%/20%/20%)
- ✅ Comprehensive performance metrics
- ✅ Beautiful comparison visualizations
- ✅ Detailed report with analysis

## Dataset

Uses the Iris dataset from UCI Machine Learning Repository:
- 150 samples
- 4 features (sepal length, sepal width, petal length, petal width)
- 3 classes (Iris-setosa, Iris-versicolor, Iris-virginica)

## Output

The script generates:
1. Console output with detailed metrics for both metrics
2. A comparison plot (`decision_tree_comparison.png`) showing:
   - Validation accuracy vs tree depth
   - Test accuracy comparison
   - Tree depth comparison
   - Confusion matrices
   - Classification metrics comparison

