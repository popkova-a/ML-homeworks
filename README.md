# ML-homeworks

Course homeworks for the Machine Learning course at the University of Bern (UniBE). Each assignment consists of a **theory** notebook (derivations, proofs) and a **practice** notebook (from-scratch implementations and experiments in Python). Notebooks are self-contained Jupyter notebooks with code, plots, and written discussion in markdown cells.

---

## Repository Structure

```
.
├── Assignment 1/
│   ├── ML_HW01_theory.ipynb       # LWR closed-form, Naive Bayes
│   └── ML_HW01_practice.ipynb     # Least Mean Squares & Logistic Regression
├── Assignment 2/
│   ├── ML_HW02_theory.ipynb       # Kernels, SVM, decision trees
│   ├── ML_HW02_practice.ipynb     # Linear & RBF-kernel SVM (Pegasos)
│   └── ML_HW02_competition.ipynb  # Kaggle competition: market movement prediction
└── Assignment 3/
    ├── ML_HW03_theory.ipynb       # Ensembling, boosting, EM
    └── ML_HW03_practice.ipynb     # Bagging, AdaBoost, gradient boosting, clustering
```

---

## Assignments

### Assignment 1 — Linear & Logistic Regression

**Theory:**
- Closed-form solution for Locally Weighted Regression (LWR).
- Multiclass Naive Bayes classifier.

**Practice — Least Mean Squares & Logistic Regression:**
- Custom `Regressor` class and closed-form least-squares fit.
- Implementation of Locally Weighted Regression (LWR) with hyperparameter tuning.
- Logistic regression built from scratch: sigmoid, log-likelihood, and gradient descent.
- Decision rule, feature engineering, and applying the classifier to face classification with model tuning.

---

### Assignment 2 — Support Vector Machines

**Theory:**
- Kernel theory: squared Euclidean distance in feature space expressed via the kernel.
- Leave-one-out cross-validation error bound for separable SVMs.
- Decision tree leaves.

**Practice — Linear & Kernel SVM:**
- Linear SVM for face detection trained via the **Pegasos** primal optimization algorithm (loss, gradient, solver implemented from scratch).
- Multiclass SVM classification on **FashionMNIST**, tuning `C` to exceed 80% test accuracy.
- SVM with **RBF kernel**, compared against the linear kernel.

**Competition:**
- Kaggle task: predict daily market movement (up/down) from top news headlines.
- No external data, no pretrained or deep-learning models — feature engineering (TF-IDF), hyperparameter tuning, and model ensembling.

---

### Assignment 3 — Ensemble Methods & Clustering

**Theory:**
- Variance of an average of correlated random variables (ensembling).
- Gradient boosting and AdaBoost weight updates.
- Expectation Maximization (EM).

**Practice — Ensembles, Boosting & Clustering:**
- Feature engineering and bagging ensembles of regressors/classifiers (Student Stress Factors dataset).
- **AdaBoost** and **gradient boosting** with feature selection, implemented and analyzed.
- **K-Means** and **Gaussian Mixture Models** with grid search (bonus).
- A modified K-Means and **Expectation Maximization** (bonus).
- K-Means for **image compression** across different numbers of clusters.

---

## Dependencies

Notebooks run on a standard scientific Python stack:

```
numpy
pandas
matplotlib
scikit-learn
```

---

## Notes

- Notebooks are designed to be **reproducible** — random seeds / `random_state` are fixed so re-running reproduces the reported outputs and plots.
- Algorithms (LWR, logistic regression, Pegasos SVM, AdaBoost, K-Means, EM, etc.) are implemented from scratch rather than only called from libraries, with built-in methods used where appropriate.
