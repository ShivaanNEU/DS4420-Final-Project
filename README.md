# Tennis Match Prediction Using Machine Learning

## Research Question

**Can machine learning models improve the accuracy of bookmaker-implied probabilities for professional tennis matches?**

We aim to compare different machine learning methods against historical bookmaker odds to see whether ML can produce more accurate match-win predictions.

## Dataset

We use historical tennis match data from [Valuebetennis](https://www.valuebetennis.com/en/donnees.htm), covering 2021–2026.

The dataset includes:
- Match results and player information
- Tournament level and court surface
- Opening and closing bookmaker odds
- Historical match dates

After cleaning and removing matches with missing or invalid opening odds, we have approximately **235,000 matches**.

## ML Methods

1. **Multilayer Perceptron (MLP)**: written from scratch in NumPy (backprop, SGD with momentum and L2 by hand)
2. **Bayesian Logistic Regression**: Gaussian prior, MAP fit, Laplace approximation for the posterior. Prior strength picked on validation
3. **1D Convolutional Neural Network (CNN)**: PyTorch, convolves over each player's last 10 matches and combines that with the tabular features

Features: bookmaker opening odds (as log-odds), overall and surface Elo ratings, prior win rates, recent form, rest days, tournament level, gender and surface. Everything only uses matches from before the match date.

The MLP and CNN learn a correction on top of the bookmaker's log-odds (the bookmaker is added to the output before the sigmoid), so they start from the bookmaker's prediction and only have to learn where it's wrong. This worked a lot better than predicting from scratch.

All models use opening odds only, since closing odds aren't known before the match.
Train: 2021–2024, validation: 2025, test: 2026.

## Evaluation

We compare our models against bookmaker-implied probabilities using:
- Brier score
- Log loss
- Prediction accuracy

`compare_models.py` also bootstraps the difference between each model and the bookmaker, so we can tell if a difference is real or just noise.

## Project Structure

- `data/`: original tennis datasets
- `cleaned-data/`: processed train/validation/test datasets, plus `player_history.csv` for the CNN
- `Tennis_Data_Cleaning_Simplified_Verified.ipynb`: data cleaning and feature preparation
- `utils.py`: shared loading and scoring
- `mlp_from_scratch.py`, `bayesian_logreg.py`, `cnn.py`: the three models
- `compare_models.py`: results table, bootstrap and calibration plot
- `model-results/`: outputs (not tracked in git, created when you run the scripts)

## Running the Project

1. Install the libraries: `pip install -r requirements.txt` (or use Anaconda, which already has everything except torch)
2. (Optional) Run `Tennis_Data_Cleaning_Simplified_Verified.ipynb` to regenerate `cleaned-data/`. The cleaned files are already committed
3. From the repo root, run each model, then the comparison:
   ```
   python mlp_from_scratch.py
   python bayesian_logreg.py
   python cnn.py
   python compare_models.py
   ```

In VS Code: install the Python and Jupyter extensions, then pick your Anaconda Python as the interpreter/kernel.

## Team

DS 4420 — Advanced Machine Learning  
Northeastern University, Fall 2026
