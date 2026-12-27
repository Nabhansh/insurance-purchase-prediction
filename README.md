# Insurance Purchase Prediction

Predicts whether a customer will buy insurance from age and estimated salary,
comparing Logistic Regression, KNN, SVM, Decision Tree, Random Forest and a
Neural Network.

## Run

    pip install -r requirements.txt
    python main.py

The script prints the metrics and scenario predictions, and saves
`decision_boundaries.png`.

## Result

The RBF SVM was selected: 92% cross-validation, training and test accuracy.

![Decision boundaries](decision_boundaries.png)

Predictions outside ages 18-60 and salaries 15,000-150,000 are extrapolations
and are not reliable.

## Author

Nabhansh Rishi Gaur
