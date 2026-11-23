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

We plan to compare three approaches:

1. **Multilayer Perceptron (MLP)**
2. **Bayesian Logistic Regression**
3. **1D Convolutional Neural Network (CNN)**

At least one model will be implemented from scratch using NumPy.

## Evaluation

We will compare our models against bookmaker-implied probabilities using:
- Brier score
- Log loss
- Prediction accuracy

## Project Structure

- `data/` — Original tennis datasets
- `cleaned-data/` — Processed training, validation, and testing datasets
- `Tennis_Data_Cleaning_Simplified_Verified.ipynb` — Data cleaning and feature preparation

## Running the Project

1. Install the required Python libraries.
2. Place the original CSV files in `data/`.
3. Run `Tennis_Data_Cleaning_Simplified_Verified.ipynb` to generate the cleaned datasets.
4. Use the generated training, validation, and testing files to train and evaluate the models.

## Team

DS 4420 — Advanced Machine Learning  
Northeastern University, Fall 2026
