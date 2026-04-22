# SMS Spam Detector with Custom SVM from Scratch

This project implements a **Support Vector Machine (SVM) from scratch** using only NumPy, and applies it to the classic SMS Spam Collection dataset. The model is trained with Stochastic Gradient Descent (SGD), hinge loss, L2 regularization, and class weighting to handle the natural imbalance between ham (non-spam) and spam messages.

## Project Overview

The goal is to build a spam classifier that learns to distinguish between legitimate (ham) and spam text messages using a linear SVM. Instead of relying on scikit-learn’s built-in SVM, we implement the entire training and prediction logic manually to understand the inner workings of the algorithm.

**Key concepts demonstrated:**

- Custom SVM training with hinge loss and SGD
- Handling class imbalance via class weights
- Text preprocessing with TF-IDF vectorization
- Evaluation using accuracy, precision, recall, F1-score, and confusion matrix

## Features

### Custom `CustomSVM` class

- Linear kernel (dot product)
- Hinge loss: `max(0, 1 - y * (w·x + b))`
- Stochastic Gradient Descent (SGD) update
- L2 regularization (lambda parameter)
- Optional class weighting to give more importance to the minority (spam) class

### Data preprocessing

- Loads the SMS Spam Collection file (tab-separated)
- Removes duplicates and handles missing values
- Maps labels: `ham → -1`, `spam → +1`
- TF-IDF vectorization with `max_features=3000`, stop words removal, and frequency filtering

### Evaluation

- Accuracy, precision, recall, F1-score (focused on spam detection)
- Confusion matrix visualization (saved as `confusion_matrix.png`)
- Warnings if the model predicts only one class or has zero recall

## Dataset

The **SMSSpamCollection** dataset contains 5,574 SMS messages:

- 4,825 are **ham** (legitimate)
- 747 are **spam**

After cleaning (removing duplicates), the dataset shrinks to 5,169 messages.  
The data is split into 80% training and 20% testing, stratified by class to preserve the imbalance ratio.

## Custom SVM Implementation

The `CustomSVM` class implements the primal formulation of a linear SVM using hinge loss:

```python
Loss = regularization + weighted_hinge_loss
     = 0.5 * λ * ||w||² + mean(sample_weight * max(0, 1 - y * (w·x + b)))
```

Training is done with SGD:

- For each sample, if `y * (w·x + b) < 1`, update both weights and bias using the gradient of the hinge loss.
- Otherwise, only apply the regularization (weight decay) update.

Class weights are computed as:

```text
weight_class = total_samples / (n_classes * count_class)
```

This gives higher weight to the spam class (e.g., ~3.96 vs ~0.57 for ham), making the model more sensitive to spam messages.

## Results

After training for 1000 iterations with:

- `learning_rate = 0.001`
- `lambda = 0.01`

The model achieves:

- **Accuracy:** 96.32%
- **Precision (spam):** 91.89% – of messages predicted as spam, ~92% are actually spam
- **Recall (spam):** 77.86% – the model catches ~78% of all spam messages
- **F1-score (spam):** 84.30%

### Confusion Matrix (Test Set of 1034 Messages)

|                 | Predicted Ham | Predicted Spam |
| --------------- | ------------- | -------------- |
| **Actual Ham**  | 894           | 9              |
| **Actual Spam** | 29            | 102            |

The model successfully detects both classes and produces a meaningful confusion matrix. While recall is not perfect, the high precision ensures that few ham messages are mistakenly flagged as spam.

## Dependencies

The code is written in Python and requires:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn (only for TF-IDF, train/test split, and evaluation metrics)

Install them with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Usage

1. Place the `SMSSpamCollection.csv` file in the same directory as the notebook.
2. Run all cells in the notebook sequentially.

The output will include:

- Dataset statistics and class weights
- Training loss every 100 iterations
- Test set performance metrics
- Confusion matrix plot saved as `confusion_matrix.png`

You can modify hyperparameters inside the `CustomSVM` constructor (learning rate, lambda, iterations, class weights) to experiment with different trade-offs.

## Files

- `spam_detector_custom_svm.ipynb` – Main Jupyter Notebook containing all code
- `SMSSpamCollection.csv` – Dataset (must be downloaded separately)
- `confusion_matrix.png` – Generated confusion matrix visualization

## Author

This project was created as an educational implementation of a linear SVM for spam detection, showcasing fundamental machine learning concepts from scratch.
