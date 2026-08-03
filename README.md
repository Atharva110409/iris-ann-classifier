# Iris Species Classification using ANN 🌸

A machine learning project that classifies Iris flower species using both a **Perceptron** (baseline linear model) and a **small Artificial Neural Network (ANN)** built with Keras/TensorFlow.

## 📌 Overview

This project uses the classic **Iris dataset** to predict the species of a flower — *Iris-setosa*, *Iris-versicolor*, or *Iris-virginica* — based on four numeric features:
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

Two models are trained and compared on the same train/test split:

1. **Perceptron** (scikit-learn) — a simple linear baseline classifier
2. **ANN** (Keras Sequential model) — a feed-forward neural network:


Compiled with the `adam` optimizer and `categorical_crossentropy` loss, trained for 100 epochs (batch size 8, 20% validation split).

## 📊 Dataset

- **Source:** [Iris Dataset](https://www.kaggle.com/datasets/uciml/iris) (UCI Machine Learning Repository)
- **Samples:** 150 (50 per class)
- **Features:** 4 numeric + 1 target (`Species`)
- **File:** `data/Iris.csv`

## 🛠️ Tech Stack

- Python
- Pandas, NumPy — data handling
- Matplotlib, Seaborn — visualization (EDA pairplot, accuracy curves)
- Scikit-learn — preprocessing (`LabelEncoder`, `StandardScaler`), `train_test_split`, `Perceptron`
- TensorFlow / Keras — building and training the ANN

## 🔄 Workflow

1. Load and explore the dataset (`df.head()`, `df.info()`, Seaborn pairplot by species)
2. Drop `Id` and `Species` columns to create feature set `X`; encode `Species` labels to integers with `LabelEncoder`
3. Split data into train/test sets (80/20, stratified by class)
4. Scale features with `StandardScaler`
5. Train a **Perceptron** as a baseline and evaluate it
6. One-hot encode labels (`to_categorical`) for the ANN
7. Build, compile, and train the **Keras ANN** for 100 epochs
8. Evaluate on the test set and plot training vs. validation accuracy

## 📈 Results

| Model       | Test Accuracy |
|-------------|---------------|
| Perceptron  | **86.7%**     |
| ANN (Keras) | **96.7%**     |

**Perceptron classification report:**

| Class          | Precision | Recall | F1-score |
|----------------|-----------|--------|----------|
| 0 (Setosa)     | 0.83      | 1.00   | 0.91     |
| 1 (Versicolor) | 0.88      | 0.70   | 0.78     |
| 2 (Virginica)  | 0.90      | 0.90   | 0.90     |

The ANN clearly outperforms the linear Perceptron baseline, showing that a small non-linear network captures the class boundaries (especially between Versicolor and Virginica) better than a single-layer linear model.

A plot of training vs. validation accuracy over the 100 epochs is included at the end of the notebook, showing the model converging smoothly without significant overfitting.

## 📁 Project Structure

iris-ann-classifier/
├── data/
│ └── Iris.csv
├── notebook/
│ └── Iris_ANN_Classification.ipynb
├── README.md
├── requirements.txt
└── .gitignore

## 🚀 How to Run

1. Clone this repository
```bash
   git clone https://github.com/YOUR-USERNAME/iris-ann-classifier.git
   cd iris-ann-classifier
```

2. Install dependencies
```bash
   pip install -r requirements.txt
```

3. Open the notebook
```bash
   jupyter notebook notebook/Iris_ANN_Classification.ipynb
```

4. Run all cells to reproduce the training and evaluation.

## ⚠️ Known Issue

The test features are scaled using `scaler.fit_transform(x_test)` instead of `scaler.transform(x_test)`, which re-fits the scaler on the test set rather than reusing the training scaler. It doesn't cause major problems here since the Iris feature distributions are similar across splits, but it's a data leakage bug worth fixing in a future revision.

## 🔮 Future Improvements

- Fix the test-set scaling to use `scaler.transform()` instead of `fit_transform()`
- Add a confusion matrix for both models
- Tune ANN hyperparameters (layer sizes, epochs, learning rate)
- Add k-fold cross-validation for more robust accuracy estimates
- Deploy as a simple web app (Streamlit/Flask) for live predictions

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
