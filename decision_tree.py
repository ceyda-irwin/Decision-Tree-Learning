#Ceyda Irem Irwin
#2023400342

#Decision Tree Learning Algorithm Implementation with entropy and gini index metrics

import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


class DecisionTree:
    
    #initialize the decision tree
    #max_depth: maximum depth of the tree
    #min_split: minimum number of samples required to split a node
    #metric: impurity metric to use entropy or gini
    def __init__(self, max_depth=None, min_split=2, metric='entropy'):
        self.max_depth = max_depth
        self.min_split = min_split
        self.metric = metric
        self.tree = None
        
    #calculate entropy
    def calculate_entropy(self, y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y)
        probabilities = counts / len(y)
        probabilities = probabilities[probabilities > 0]  # Remove zeros
        return -np.sum(probabilities * np.log2(probabilities))
    
    #calculate gini metric
    def calculate_gini(self, y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y)
        probabilities = counts / len(y)
        calc = np.sum(probabilities ** 2)
        return 1 - calc
    
    #calculate impurity based on the metric
    def get_impurity(self, y):
        if self.metric == 'entropy':
            return self.calculate_entropy(y)
        #calculate gini
        else: 
            return self.calculate_gini(y)

    #calculate information gain 
    def calculate_info_gain(self, y, Y_left, Y_right):
        node_impurity = self.get_impurity(y)
        
        # Weighted average of child impurities
        #n: total number of samples
        #n_left: number of samples in the left child
        #n_right: number of samples in the right child
        sample_count = len(y)
        sample_count_left, sample_count_right = len(Y_left), len(Y_right)
        
        if sample_count == 0:
            return 0
        
        left_child_impurity = (sample_count_left / sample_count) * self.get_impurity(Y_left)
        right_child_impurity = (sample_count_right / sample_count) * self.get_impurity(Y_right)
        child_impurity = left_child_impurity + right_child_impurity
        
        gain = node_impurity - child_impurity
        return gain
    
    #find the best split for the data
    def find_best_split(self, X, y):
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        #n_features: number of features
        feature_count = X.shape[1]
        
        #iterate over each feature
        for feature_index in range(feature_count):
            # Get unique values for this feature
            feature_values = np.unique(X[:, feature_index])
            
            # Try each threshold for midpoint
            for i in range(len(feature_values) - 1):
                threshold = (feature_values[i] + feature_values[i + 1]) / 2
                
                # Split data into left and right child
                left_children = X[:, feature_index] <= threshold
                right_children = X[:, feature_index] > threshold
                
                if np.sum(left_children) == 0 or np.sum(right_children) == 0:
                    continue
                
                Y_left = y[left_children]
                Y_right = y[right_children]
                
                # Calculate information gain
                gain = self.calculate_info_gain(y, Y_left, Y_right)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_index
                    best_threshold = threshold
        
        return best_feature, best_threshold
    
    #build the decision tree
    def build_tree(self, X, Y, depth=0):
        number_of_samples = X.shape[0]
        number_of_classes = len(np.unique(Y))
        
        # Stop when max depth is reached, minimum samples per node is not met, or all samples belong to the same class
        if (self.max_depth is not None and depth >= self.max_depth) or number_of_samples < self.min_split or number_of_classes == 1:
            # Return the most common class as a leaf node
            most_common_class = Counter(Y).most_common(1)[0][0]
            return {'class': most_common_class, 'is_leaf': True}
        
        # Find the best split
        feature_index, threshold = self.find_best_split(X, Y)
        
        if feature_index is None:
            # No good split found
            most_common_class = Counter(Y).most_common(1)[0][0]
            return {'class': most_common_class, 'is_leaf': True}
        
        # Split data
        left_children = X[:, feature_index] <= threshold
        right_children = X[:, feature_index] > threshold
        
        if np.sum(left_children) == 0 or np.sum(right_children) == 0:
            most_common_class = Counter(Y).most_common(1)[0][0]
            return {'class': most_common_class, 'is_leaf': True}
        
        # Recursively build left and right subtrees
        left_subtree = self.build_tree(X[left_children], Y[left_children], depth + 1)
        right_subtree = self.build_tree(X[right_children], Y[right_children], depth + 1)
        
        return {
            'feature_index': feature_index,
            'threshold': threshold,
            'left': left_subtree,
            'right': right_subtree,
            'is_leaf': False
        }
    
    #train the decision tree
    def fit(self, X, Y):
        X = np.array(X)
        Y = np.array(Y)
        
        #Convert labels to integers 
        self.classes_ = np.unique(Y)
        
        #Label to integer mapping
        self.label_to_int = {}
        for idx, label in enumerate(self.classes_):
            self.label_to_int[label] = idx
        
        # Integer to label mapping
        self.int_to_label = {}
        for label, idx in self.label_to_int.items():
            self.int_to_label[idx] = label
        
        # Convert y to normalized integers
        Y_int = []
        for label in Y:
            Y_int.append(self.label_to_int[label])
        Y = np.array(Y_int)
        
        self.tree = self.build_tree(X, Y)
        return self
    
    #predict a single sample
    def predict_sample(self, x, node):
        if node['is_leaf']:
            return node['class']
        
        if x[node['feature_index']] <= node['threshold']:
            return self.predict_sample(x, node['left'])
        else:
            return self.predict_sample(x, node['right'])
    
    #predict the class for the samples
    def predict(self, X):
        X = np.array(X)
        predictions = []
        for sample in X:
            pred = self.predict_sample(sample, self.tree)
            predictions.append(self.int_to_label[pred])
        return np.array(predictions)

    #Calcuşate the depth of the tree
    def calculate_depth(self, node=None):
        if node is None:
            node = self.tree
        
        if node['is_leaf']:
            return 0
        
        # Calculate the depth of the left and right subtrees
        max_depth = max(self.calculate_depth(node['left']), self.calculate_depth(node['right']))
        return 1 + max_depth

#Load the iris dataset
def load_iris_data():
    # from the https://archive.ics.uci.edu/ml/datasets/iris import in python
    from ucimlrepo import fetch_ucirepo
    iris = fetch_ucirepo(id=53)
    X = iris.data.features.values
    Y = iris.data.targets.values.ravel()
    features = iris.data.features.columns.tolist()
    return X, Y, features


#Find the optimal depth for the tree
def find_optimal_depth(X_train, Y_train, X_val, Y_val, metric='entropy', max_depth_range=range(1, 21)):
    best_depth = 1
    best_score = 0
    depth_scores = []
    
    for depth in max_depth_range:
        tree = DecisionTree(max_depth=depth, metric=metric)
        tree.fit(X_train, Y_train)
        Y_pred = tree.predict(X_val)
        score = accuracy_score(Y_val, Y_pred)
        depth_scores.append((depth, score))
        
        if score > best_score:
            best_score = score
            best_depth = depth
    
    return best_depth, best_score, depth_scores

#Evaluate the model and return the results
def evaluate_model(tree, X_test, Y_test):
    Y_pred = tree.predict(X_test)
    accuracy = accuracy_score(Y_test, Y_pred)
    confusion = confusion_matrix(Y_test, Y_pred)
    report = classification_report(Y_test, Y_pred, output_dict=True)
    return accuracy, confusion, report, Y_pred



def main():
    # load data
    X, Y, feature_names = load_iris_data()
    print(f"Shape: {X.shape}, Classes: {np.unique(Y)}")
    
    # split data for training, validation and testing
    random = 50  # for reproducible results
    class_balance = Y  # keep same class distribution in each split
    
    X_temp, X_test, Y_temp, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=random, stratify=class_balance
    )
    X_train, X_val, Y_train, Y_val = train_test_split(
        X_temp, Y_temp, test_size=0.25, random_state=random, stratify=Y_temp
    )
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # find optimal depth
    results = {'depth_scores': {}, 'optimal_depths': {}, 'test_accuracy': {}, 
               'tree_depth': {}, 'confusion_matrices': {}, 'classification_reports': {}}
    
    for metric in ['entropy', 'gini']:
        best_depth, best_score, depth_scores = find_optimal_depth(X_train, Y_train, X_val, Y_val, metric=metric)
        results['depth_scores'][metric] = depth_scores
        results['optimal_depths'][metric] = best_depth
        print(f"Best depth: {best_depth} (val acc: {best_score:.4f})")
    
    # train final models
    final_models = {}
    for metric in ['entropy', 'gini']:
        tree = DecisionTree(max_depth=results['optimal_depths'][metric], metric=metric)
        tree.fit(X_train, Y_train)
        final_models[metric] = tree
        results['tree_depth'][metric] = tree.calculate_depth()
    
    # evaluate on test set
    for metric in ['entropy', 'gini']:
        acc, cm, report, _ = evaluate_model(final_models[metric], X_test, Y_test)
        results['test_accuracy'][metric] = acc
        results['confusion_matrices'][metric] = cm
        results['classification_reports'][metric] = report
        print()
        print(f"{metric.capitalize()} Results:")
        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {report['macro avg']['precision']:.4f}")
        print(f"F1-Score: {report['macro avg']['f1-score']:.4f}")
    
    # summary
    entropy_depth = results['optimal_depths']['entropy']
    entropy_accuracy = results['test_accuracy']['entropy']
    gini_depth = results['optimal_depths']['gini']
    gini_accuracy = results['test_accuracy']['gini']
    print(f"Entropy Depth: {entropy_depth}, Accuracy: {entropy_accuracy:.4f}")
    print(f"Gini Depth: {gini_depth}, Accuracy: {gini_accuracy:.4f}")
    
    # compare which metric performed better
    if entropy_accuracy > gini_accuracy:
        print("\nEntropy metric performed better!")
    elif gini_accuracy > entropy_accuracy:
        print("\nGini metric performed better!")
    else:
        print("\nBoth metrics performed equally!")
    
    return results, X_train, X_val, X_test, Y_train, Y_val, Y_test, feature_names


if __name__ == "__main__":
    results, X_train, X_val, X_test, Y_train, Y_val, Y_test, feature_names = main()
