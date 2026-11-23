"""Bayesian logistic regression with a Gaussian prior on the coefficients.
We find the MAP coefficients, then use a Laplace approximation (a normal
distribution around the MAP) to get posterior uncertainty.
Run from the repo root: python bayesian_logreg.py
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from utils import load_split, scores, save_predictions, OUTPUT_DIR

# prior standard deviations to try, picked using validation log loss
PRIOR_SDS = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]


def add_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def fit_map(X, y, prior_sd):
    """Maximizes the log posterior = log likelihood + log N(0, prior_sd^2) prior."""
    precision = np.ones(X.shape[1]) / prior_sd ** 2
    precision[0] = 0  # flat prior on the intercept

    def neg_log_posterior(beta):
        z = X @ beta
        loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(precision * beta ** 2)
        grad = X.T @ (expit(z) - y) + precision * beta
        return loss, grad

    result = minimize(neg_log_posterior, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B')
    beta = result.x

    # Laplace approximation: covariance = inverse Hessian of the negative log posterior at the MAP
    p = expit(X @ beta)
    hessian = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(precision)
    covariance = np.linalg.inv(hessian)
    return beta, covariance


def predict(X, beta, covariance):
    """Posterior predictive P(y=1), using the probit approximation
    E[sigmoid(a)] ~ sigmoid(mean / sqrt(1 + pi * var / 8))."""
    mean = X @ beta
    var = np.einsum('ij,jk,ik->i', X, covariance, X)
    return expit(mean / np.sqrt(1 + np.pi * var / 8))


X_train, y_train, book_train, _, features = load_split('train')
X_val, y_val, book_val, _, _ = load_split('validation')
X_test, y_test, book_test, test_ids, _ = load_split('test')
X_train, X_val, X_test = add_intercept(X_train), add_intercept(X_val), add_intercept(X_test)
print(f'Features: {len(features)} | train={len(y_train):,} val={len(y_val):,} test={len(y_test):,}')

# pick the prior strength on the validation set
val_results = {}
for sd in PRIOR_SDS:
    beta, cov = fit_map(X_train, y_train, sd)
    val_results[sd] = scores(y_val, predict(X_val, beta, cov))
    print(f'prior_sd={sd:<5} val:', val_results[sd])
best_sd = min(val_results, key=lambda sd: val_results[sd]['log_loss'])
print('Best prior sd:', best_sd)

beta, cov = fit_map(X_train, y_train, best_sd)
p_val = predict(X_val, beta, cov)
p_test = predict(X_test, beta, cov)
print('\nVALIDATION bookmaker:', scores(y_val, book_val))
print('VALIDATION Bayesian: ', scores(y_val, p_val))
print('TEST bookmaker:      ', scores(y_test, book_test))
print('TEST Bayesian:       ', scores(y_test, p_test))

save_predictions('bayesian', test_ids, y_test, book_test, p_test)

# coefficients with 95% credible intervals
sd = np.sqrt(np.diag(cov))
coefs = pd.DataFrame({'feature': ['intercept'] + features, 'mean': beta, 'sd': sd,
                      'lower_95': beta - 1.96 * sd, 'upper_95': beta + 1.96 * sd})
coefs.to_csv(OUTPUT_DIR / 'bayesian_coefficients.csv', index=False)
print('\nLargest coefficients:')
print(coefs.reindex(coefs['mean'].abs().sort_values(ascending=False).index).head(8).round(4).to_string(index=False))

with open(OUTPUT_DIR / 'bayesian_prior_search.json', 'w') as f:
    json.dump({str(k): v for k, v in val_results.items()}, f, indent=2)
print('Saved predictions, coefficients and prior search to model-results/')
