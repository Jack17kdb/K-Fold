import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LogisticRegression

data = load_iris()
x = data.data
y = data.target

model = LogisticRegression(max_iter=200)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(model, x, y, cv=kf, scoring='accuracy')

print(f"Mean CV Accuracy: {np.mean(cv_scores):.4f}")
