"""Portable inference for frozen DINO logistic heads, without sklearn pickle loading."""
import numpy as np


class LinearHead:
    def __init__(self, state):
        self.mean = np.asarray(state['mean'])
        self.scale = np.asarray(state['scale'])
        self.coef = np.asarray(state['coef'], dtype=state['coef_dtype'])
        self.intercept = np.asarray(state['intercept'], dtype=state['coef_dtype'])
        self.classes_ = np.asarray(state['classes'])

    def predict_proba(self, x):
        x = np.array(x, copy=True)
        x -= self.mean
        x /= self.scale
        score = x @ self.coef.T + self.intercept
        score -= score.max(axis=1, keepdims=True)
        probability = np.exp(score)
        return probability / probability.sum(axis=1, keepdims=True)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
