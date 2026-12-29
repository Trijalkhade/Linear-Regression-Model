# ML Models from Scratch

Simple, from-scratch notebook implementations of linear regression, logistic regression, and a multi-layer perceptron (MLP) using NumPy, with manual training loops and backpropagation.

## Files

### Notebooks
- `CreateDataForReg.ipynb` — generates synthetic noisy datasets for linear and logistic regression (`y = 0.3*x1 + 0.2*x2 + 0.4 + noise`, with `noise ~ Uniform(-0.05, 0.05)`).
- `LinearRegression.ipynb` — trains a 2-feature linear regression model from scratch with adaptive learning rate decay and evaluates MSE on `test_model.csv`.
- `LogisticRegression.ipynb` — trains a binary logistic regression model from scratch with sigmoid activation, binary cross-entropy loss, and decision boundary plot.
- `CreateDataForMLP.ipynb` — generates the synthetic `students.csv` dataset (`hours`, `attendance`, `branch`, `marks`, `result`).
- `Multi-LayerPerceptron.ipynb` — trains a 2-hidden-layer MLP (`tanh` → `relu` → `linear`/`sigmoid`) from scratch for both regression (marks, MSE) and classification (pass/fail, binary cross-entropy), compared against `scikit-learn`'s `MLPRegressor` and `MLPClassifier`.

### Datasets
- `linear_regression_dataset.csv`, `test_model.csv` — train/test data for linear regression.
- `logistic_regression_dataset.csv`, `test_logistic_model.csv` — train/test data for logistic regression.
- `students.csv` — dataset for the MLP notebook.

## Running

All datasets are already committed as `.csv` files, so each model notebook can be run directly from a fresh clone:

```bash
git clone https://github.com/Trijalkhade/Linear-Regression-Model.git
cd Linear-Regression-Model
pip install numpy pandas matplotlib seaborn scikit-learn
```

To regenerate the datasets, run `CreateDataForReg.ipynb` and `CreateDataForMLP.ipynb`.

## License

Apache-2.0 (see `LICENSE`).
