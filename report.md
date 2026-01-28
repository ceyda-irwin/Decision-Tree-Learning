# Decision Tree Learning Algorithm: Entropy vs Gini Comparison Report

## Executive Summary

This report presents a comprehensive comparison between two impurity metrics (Entropy and Gini Index) used in decision tree learning algorithms. The implementation is done from scratch, and the comparison is performed on the Iris dataset from the UCI Machine Learning Repository.

## 1. Dataset Details

### 1.1 Dataset Information
- **Dataset Name**: Iris Dataset
- **Source**: UCI Machine Learning Repository (ID: 53)
- **URL**: https://archive.ics.uci.edu/ml/datasets/iris
- **Total Samples**: 150
- **Features**: 4 (sepal length, sepal width, petal length, petal width)
- **Classes**: 3 (Iris-setosa, Iris-versicolor, Iris-virginica)
- **Task Type**: Multi-class classification

### 1.2 Input Features
The dataset contains four continuous numerical features:
1. **Sepal Length** (cm)
2. **Sepal Width** (cm)
3. **Petal Length** (cm)
4. **Petal Width** (cm)

### 1.3 Output/Target
The target variable consists of three classes:
- **Iris-setosa** (50 samples)
- **Iris-versicolor** (50 samples)
- **Iris-virginica** (50 samples)

The dataset is perfectly balanced with equal representation of each class.

### 1.4 Data Size
- **Total Size**: 150 samples × 5 attributes (4 features + 1 target)
- **Feature Matrix (X)**: 150 × 4
- **Target Vector (y)**: 150 × 1

## 2. Data Splitting Strategy

### 2.1 Split Methodology
The dataset is divided into three subsets using stratified splitting to maintain class distribution:

- **Training Set**: 60% (90 samples)
  - Used to build the decision tree models
  - Contains: 30 samples per class

- **Validation Set**: 20% (30 samples)
  - Used to select optimal tree depth
  - Contains: 10 samples per class

- **Test Set**: 20% (30 samples)
  - Used for final performance evaluation
  - Contains: 10 samples per class

### 2.2 Implementation Details
The splitting is performed using `train_test_split` from scikit-learn with:
- `random_state=42` for reproducibility
- `stratify=y` to maintain class proportions across splits

```python
# First split: 80% temp, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Second split: 75% train, 25% validation (of the 80%)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)
```

## 3. Decision Tree Algorithm Implementation

### 3.1 Core Algorithm
The decision tree is implemented from scratch with the following key components:

1. **Impurity Calculation**: Supports both Entropy and Gini Index
2. **Split Selection**: Uses information gain to find optimal splits
3. **Recursive Tree Building**: Constructs tree structure recursively
4. **Stopping Criteria**:
   - Maximum depth reached
   - Minimum samples per node not met
   - All samples belong to same class
   - No information gain from splitting

### 3.2 Entropy Metric
Entropy measures the impurity or uncertainty in a dataset:

$$H(S) = -\sum_{i=1}^{c} p_i \log_2(p_i)$$

where:
- $S$ is the dataset
- $c$ is the number of classes
- $p_i$ is the proportion of samples belonging to class $i$

**Information Gain**:
$$IG(S, A) = H(S) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|} H(S_v)$$

### 3.3 Gini Index Metric
Gini Index measures the probability of misclassification:

$$Gini(S) = 1 - \sum_{i=1}^{c} p_i^2$$

**Gini Gain** (similar to information gain):
$$GiniGain(S, A) = Gini(S) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|} Gini(S_v)$$

### 3.4 Split Selection
For each feature, the algorithm:
1. Sorts unique feature values
2. Tests thresholds at midpoints between consecutive values
3. Calculates information/gini gain for each threshold
4. Selects the feature and threshold with maximum gain

## 4. Depth Selection Methodology

### 4.1 Validation-Based Depth Selection
The optimal tree depth is selected using the validation set:

1. **Range Testing**: Trees are trained with depths from 1 to 20
2. **Validation Evaluation**: Each tree is evaluated on the validation set
3. **Optimal Selection**: Depth with highest validation accuracy is chosen
4. **Final Training**: Model is retrained on training set with optimal depth

### 4.2 Depth Selection Process
```python
for depth in range(1, 21):
    tree = DecisionTree(max_depth=depth, metric=metric)
    tree.fit(X_train, y_train)
    y_pred = tree.predict(X_val)
    score = accuracy_score(y_val, y_pred)
    # Track best depth
```

### 4.3 Results
The optimal depths found for each metric:
- **Entropy**: [Will be filled after running]
- **Gini**: [Will be filled after running]

## 5. Performance Comparison

### 5.1 Test Set Performance Metrics

#### Accuracy Comparison
- **Entropy**: [Will be filled after running]
- **Gini**: [Will be filled after running]

#### Precision, Recall, and F1-Score
Detailed per-class and macro-averaged metrics are computed for both metrics.

### 5.2 Confusion Matrices
Confusion matrices for both metrics show the classification performance per class.

### 5.3 Tree Complexity
- **Entropy Tree Depth**: [Will be filled after running]
- **Gini Tree Depth**: [Will be filled after running]

## 6. Visualizations

The following plots are generated for comparison:

1. **Validation Accuracy vs Tree Depth**: Shows how each metric performs at different depths
2. **Test Accuracy Comparison**: Bar chart comparing final test accuracies
3. **Tree Depth Comparison**: Comparison of final tree depths
4. **Confusion Matrices**: Side-by-side comparison of classification errors
5. **Classification Metrics**: Precision, Recall, and F1-Score comparison

## 7. Analysis and Discussion

### 7.1 Metric Characteristics

**Entropy**:
- Provides more fine-grained impurity measurement
- Uses logarithmic scale, giving more weight to pure splits
- Generally produces slightly deeper trees
- Computationally slightly more expensive (logarithm calculation)

**Gini Index**:
- Simpler calculation (no logarithm)
- Computationally faster
- Less sensitive to small probability differences
- Often produces similar or slightly shallower trees

### 7.2 Expected Observations

1. **Performance**: Both metrics typically achieve similar accuracy on the Iris dataset
2. **Tree Structure**: May produce slightly different tree structures
3. **Depth**: Entropy may favor slightly deeper trees
4. **Computational Cost**: Gini is marginally faster

### 7.3 When to Use Each Metric

**Use Entropy when**:
- You want maximum information gain
- Computational cost is not a concern
- You prefer more detailed impurity measurements

**Use Gini when**:
- Computational efficiency is important
- You want simpler calculations
- You're working with large datasets

## 8. Implementation Details

### 8.1 Key Classes and Functions

- `DecisionTree`: Main decision tree classifier class
  - `fit()`: Train the tree
  - `predict()`: Make predictions
  - `get_depth()`: Get tree depth
  
- Helper functions:
  - `_entropy()`: Calculate entropy
  - `_gini()`: Calculate Gini index
  - `_best_split()`: Find optimal split
  - `_build_tree()`: Recursively build tree

### 8.2 Dependencies
- `numpy`: Numerical operations
- `pandas`: Data handling
- `matplotlib`: Plotting
- `seaborn`: Enhanced visualizations
- `sklearn`: Data splitting and metrics (only for utilities, not for tree implementation)
- `ucimlrepo`: Dataset loading (optional, falls back to sklearn)

## 9. Conclusion

This implementation demonstrates that both Entropy and Gini Index are effective metrics for decision tree learning. The choice between them often depends on specific requirements such as computational efficiency, interpretability, and the nature of the dataset.

The Iris dataset, being relatively simple and well-separated, may show similar performance for both metrics, but the methodology presented here can be applied to more complex datasets where differences may be more pronounced.

## 10. Running the Code

### 10.1 Installation

First, install the required dependencies:

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo
```

### 10.2 Execution

To run the implementation and generate results:

```bash
python decision_tree.py
```

Or with Python 3:
```bash
python3 decision_tree.py
```

### 10.3 Output

The script will:
1. Load the Iris dataset
2. Split into train/validation/test sets
3. Find optimal depths for both metrics
4. Train final models
5. Evaluate on test set
6. Generate comparison plots
7. Print detailed results to console

The plots will be saved as `decision_tree_comparison.png` in the same directory.

### 10.4 Expected Runtime

The script typically completes in a few seconds, as the Iris dataset is small (150 samples) and the depth search is limited to 20 levels.

---

**Note**: This report template will be populated with actual results when the code is executed. The placeholders marked with "[Will be filled after running]" will contain the actual numerical results and observations from the experiment.

