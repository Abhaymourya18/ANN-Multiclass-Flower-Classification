
# Multiclass Flower Classification Using ANN

## Objective
To classify Iris flowers into three species using an Artificial Neural Network.

## Dataset
Iris dataset from Scikit-learn.
- Total samples: 150
- Input features: 4
- Classes: Setosa, Versicolor, Virginica

## Technologies
- Python
- TensorFlow / Keras
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn

## ANN Architecture
- Input layer: 4 features
- Hidden layer 1: 16 neurons, ReLU
- Hidden layer 2: 8 neurons, ReLU
- Output layer: 3 neurons, Softmax

## Training Configuration
- Optimizer: Adam
- Learning rate: 0.01
- Loss: Categorical Crossentropy
- Batch size: 8
- Epochs: 100
- Feature scaling: StandardScaler
- Target encoding: One-hot encoding

## Results

| Metric | Result |
|---|---:|
| Test Loss | 0.2326 |
| Test Accuracy | 93.33% |
| Setosa F1-score | 1.00 |
| Versicolor F1-score | 0.90 |
| Virginica F1-score | 0.90 |
| Macro Average F1 | 0.93 |
| Weighted Average F1 | 0.93 |

## Output Files
- accuracy_graph.png
- loss_graph.png
- confusion_matrix.png
- classification_report.txt
- metrics.txt
- sample_predictions.csv

## Saved Models
- iris_ann_model.keras
- standard_scaler.pkl

## Conclusion
The ANN model successfully classified Iris flowers into three species and achieved 93.33% test accuracy. The model performed particularly well on the Setosa class.
