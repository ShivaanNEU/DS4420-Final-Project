"""Bayesian logistic regression for pre-match tennis winner prediction.

Uses a Gaussian coefficient prior and a Laplace approximation around the
maximum a posteriori (MAP) solution. Run from the repository root.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

DATA_DIR = Path('cleaned-data')
OUTPUT_DIR = Path('model-results')
TARGET = 'winner_player1'
BASELINE = 'baseline_opening_prob_player1'
EXCLUDE = {'match_id', TARGET, BASELINE, 'baseline_closing_prob_player1'}
PRIOR_SD = 2.0


def load_data(split):
    df = pd.read_csv(DATA_DIR / f'{split}_model_matrix.csv')
    columns = [c for c in df.columns if c not in EXCLUDE]
    return df, columns


def scores(y, p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return {
        'brier': float(np.mean((p-y)**2)),
        'log_loss': float(np.mean(-y*np.log(p) - (1-y)*np.log1p(-p))),
        'accuracy': float(np.mean((p >= 0.5) == y)),
    }


def main():
    train, features = load_data('train')
    val, val_features = load_data('validation')
    test, test_features = load_data('test')
    if features != val_features or features != test_features:
        raise ValueError('Feature columns differ between data splits.')

    # Prepared numeric features are already standardized by the cleaning notebook.
    X = np.column_stack([np.ones(len(train)), train[features].to_numpy(dtype=float)])
    X_val = np.column_stack([np.ones(len(val)), val[features].to_numpy(dtype=float)])
    X_test = np.column_stack([np.ones(len(test)), test[features].to_numpy(dtype=float)])
    y = train[TARGET].to_numpy(dtype=float)
    y_val = val[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (X, X_val, X_test)):
        raise ValueError('Non-finite model features detected.')

    # N(0, PRIOR_SD^2) priors on slopes; intercept is left unpenalized.
    prior_precision = np.ones(X.shape[1]) / PRIOR_SD**2
    prior_precision[0] = 0

    def objective(beta):
        z = X @ beta
        loss = np.sum(np.logaddexp(0, z) - y*z)
        loss += 0.5 * np.dot(prior_precision * beta, beta)
        gradient = X.T @ (expit(z) - y) + prior_precision * beta
        return loss, gradient

    result = minimize(objective, np.zeros(X.shape[1]), jac=True,
                      method='L-BFGS-B', options={'maxiter': 300, 'ftol': 1e-10})
    if not result.success:
        print('Optimization warning:', result.message)
    beta = result.x

    # Laplace posterior: approximate beta | data by a normal distribution.
    fitted = expit(X @ beta)
    w = fitted * (1 - fitted)
    hessian = X.T @ (X * w[:, None]) + np.diag(prior_precision)
    covariance = np.linalg.inv(hessian)
    standard_errors = np.sqrt(np.diag(covariance))

    def predict(X_new):
        mean = X_new @ beta
        variance = np.einsum('ij,jk,ik->i', X_new, covariance, X_new)
        # Approximation to E[sigmoid(X beta)] over posterior uncertainty.
        return expit(mean / np.sqrt(1 + np.pi*np.maximum(variance, 0)/8))

    p_val = predict(X_val)
    p_test = predict(X_test)
    base_val = val[BASELINE].to_numpy(dtype=float)
    base_test = test[BASELINE].to_numpy(dtype=float)

    print(f'Features: {len(features)} | train={len(train):,}, val={len(val):,}, test={len(test):,}')
    print('MAP optimization:', result.message)
    print('VALIDATION bookmaker:', scores(y_val, base_val))
    print('VALIDATION Bayesian:', scores(y_val, p_val))
    print('TEST bookmaker:', scores(y_test, base_test))
    print('TEST Bayesian:', scores(y_test, p_test))

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame({'match_id': test['match_id'], 'actual': y_test.astype(int),
                  'bookmaker_probability': base_test,
                  'bayesian_probability': p_test}).to_csv(
                      OUTPUT_DIR / 'bayesian_test_predictions.csv', index=False)
    pd.DataFrame({'feature': ['intercept'] + features,
                  'map_coefficient': beta,
                  'posterior_sd': standard_errors}).to_csv(
                      OUTPUT_DIR / 'bayesian_coefficients.csv', index=False)
    np.savez(OUTPUT_DIR / 'bayesian_posterior.npz',
             coefficients=beta, covariance=covariance)
    with open(OUTPUT_DIR / 'bayesian_metrics.json', 'w') as f:
        json.dump({'validation': {'bookmaker': scores(y_val, base_val),
                                  'bayesian': scores(y_val, p_val)},
                   'test': {'bookmaker': scores(y_test, base_test),
                            'bayesian': scores(y_test, p_test)},
                   'prior_sd': PRIOR_SD}, f, indent=2)
    print('Saved Bayesian predictions, coefficients, posterior, and metrics to model-results/')


if __name__ == '__main__':
    main()
