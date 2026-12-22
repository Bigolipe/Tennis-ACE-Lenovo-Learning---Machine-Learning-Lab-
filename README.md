# Tennis-ACE-Lenovo-Learning---Machine-Learning-Lab-
Lab from the Machine Learning course offered by Grow Lenovo! The idea is to test and train my skills using libraries for Machine Learning. This lab focus on linear regression models and its applications.
I used microsoft Copilot to help me with coding and learning, down below is the summary of the whole Lab and activities. The AI created the text below based on our conversation during the project:

# Tennis Ace: Learning Linear Regression with ATP Data

## Project Overview

**Tennis Ace** is a Codecademy machine learning project that uses professional men's tennis statistics from the Association of Tennis Professionals (ATP) to explore how playing statistics relate to match wins and yearly prize earnings.

I approached this project as a hands-on learning exercise rather than simply trying to produce the highest possible score. My goal was to understand each step: inspecting data, forming hypotheses, visualizing relationships, preparing training and test sets, fitting regression models, and interpreting their performance.

The dataset contains **1,721 player-year records**, **24 columns**, and observations spanning **2009–2017**. A player can appear in more than one year.

## Tools and Libraries

- Python
- pandas for data exploration and filtering
- Matplotlib for scatter plots
- scikit-learn for `train_test_split`, `LinearRegression`, and evaluation
- Codecademy learning environment

## My Learning Process

### 1. Getting familiar with the dataset

I loaded `tennis_stats.csv` with pandas and explored its structure using `head()`, `info()`, `describe()`, and `shape`. This helped me identify numerical features, outcomes such as `Wins` and `Winnings`, and the absence of null values reported by pandas.

One of my first challenges was understanding the difference between a **Series** and a **DataFrame**. I learned that `df['Aces']` is one-dimensional, while `df[['Aces']]` remains a two-dimensional table with one feature column. This distinction matters because scikit-learn expects a two-dimensional feature matrix `X`.

### 2. Exploring relationships before modeling

I created scatter plots and calculated Pearson correlations to investigate how different statistics relate to `Wins`.

| Feature | Correlation with Wins |
| --- | ---: |
| FirstServe | 0.0648 |
| Aces | 0.8253 |
| ServiceGamesWon | 0.3850 |
| ReturnGamesWon | 0.2929 |
| TotalPointsWon | 0.4594 |

My initial visual impressions did not always match the correlations. For example, `Aces` looked scattered in a plot but had a strong positive correlation with `Wins`. This taught me to combine visual inspection with numerical evidence.

I also noticed that many `TotalPointsWon` values clustered near 0.50. After filtering the dataset, I found **1,439 of 1,721 records (about 83.6%)** between 0.45 and 0.55. I learned that a concentrated distribution does not automatically mean the data are biased or unsuitable for regression.

### 3. Building single-feature regression models

I trained three simple linear regression models to predict `Wins`, using one feature at a time. Each used an **80/20 train-test split** with `random_state=42`.

| Feature | Train R² | Test R² | Test MAE (wins) |
| --- | ---: | ---: | ---: |
| Aces | 0.6912 | 0.6237 | 3.62 |
| ReturnGamesWon | 0.0847 | 0.0849 | 7.17 |
| TotalPointsWon | 0.2049 | 0.2340 | 6.70 |

`Aces` performed best among these three features. I examined its learned slope and intercept, generated predictions on the test set, and plotted predicted wins against actual wins.

The plot showed a general diagonal trend but also larger prediction errors for some players with many wins. This prompted me to think about model residuals, generalization, and the limitations of a single-feature model.

An important lesson: **a good predictive feature is not necessarily a causal explanation of success**. Players who play more matches may accumulate both more aces and more wins.

### 4. Predicting yearly earnings

Next, I changed the target from `Wins` to `Winnings` and explored the relationships between `Wins`, `Ranking`, and `Winnings`.

| Pair | Pearson correlation |
| --- | ---: |
| Wins and Winnings | 0.9133 |
| Ranking and Winnings | -0.3598 |
| Wins and Ranking | -0.2870 |

I initially expected all correlations to be positive. I then realized that a **larger numerical ranking means a worse ranking position**, so negative relationships were reasonable.

I trained a two-feature model with `Wins` and `Ranking`, then compared it with a simpler model using `Wins` alone.

| Features | Target | Train R² | Test R² | Test MAE (earnings units) |
| --- | --- | ---: | ---: | ---: |
| Wins | Winnings | 0.8322 | 0.8418 | 65,521.58 |
| Wins + Ranking | Winnings | 0.8420 | **0.8552** | **63,268.45** |

Adding `Ranking` improved the test R² by **0.0134** and reduced the MAE by approximately **2,253** earnings units. The improvement was real in this split, but modest. I learned that adding a feature should be evaluated rather than assumed to help.

## How I Used Microsoft Copilot

I used **Microsoft Copilot as a learning tutor**, not as a replacement for doing the lab. At the start, I explicitly asked for a step-by-step approach that would let me think through the problems myself, with suggestions and hints rather than complete answers unless I requested them.

During the project, Copilot helped me:

- Understand pandas `Series`, `DataFrame`, `.shape`, and `.ndim`.
- Fix syntax and column-selection errors.
- Learn how to use `train_test_split()`, `.fit()`, `.predict()`, and `.score()`.
- Interpret scatter plots, correlations, coefficients, intercepts, MAE, and R².
- Question my assumptions before choosing features and compare results after training.
- Identify when I accidentally reversed the features and target in the earnings model.
- Organize a readable summary of model results for the terminal.

I chose features, proposed hypotheses, ran the experiments, inspected the output, and discussed what the results meant. The back-and-forth process was especially useful because mistakes became opportunities to understand *why* the code or interpretation needed correction.

## Key Takeaways

1. **Understand the data first.** Data types, shapes, distributions, and missing values matter before modeling.
2. **Correlation is useful but not causation.** `Aces` was predictive of wins, but match volume may influence both quantities.
3. **Visualizations and metrics complement each other.** A respectable R² can coexist with large errors for individual players.
4. **Use unseen data for evaluation.** I compared training and test performance rather than judging models only on training results.
5. **More features are not automatically better.** Adding `Ranking` improved earnings predictions only modestly.
6. **Learning through experimentation works.** Forming a hypothesis, testing it, and explaining the outcome helped me understand regression more deeply than copying a finished solution.

## Limitations and Future Work

This repository documents the **five models I actually tested**. It does not claim to exhaust every combination requested in the open-ended Codecademy lab.

Potential next steps include:

- Testing more two-feature and three-or-more-feature models for `Winnings`.
- Comparing against simple baseline predictions and using cross-validation.
- Examining residual plots, unusual observations, and prediction errors by player performance level.
- Accounting for repeated player-year records when designing evaluation splits.
- Investigating match volume and rate-based statistics to distinguish playing opportunity from playing efficiency.
- Keeping a final untouched test set when selecting among many feature combinations.

## Running the Project

The main analysis is in `script.py`, which expects `tennis_stats.csv` in the same directory. It was developed in the Codecademy environment and contains the Codecademy-specific import `codecademylib3_seaborn`; this may need to be removed for execution in a standard local Python environment.

A local environment needs pandas, Matplotlib, and scikit-learn. Check the dataset's redistribution terms before publishing the CSV publicly.

## Acknowledgments

- **Codecademy** for the Tennis Ace project and learning material.
- **Microsoft Copilot** for interactive explanations, debugging guidance, and feedback throughout my learning process.

---

*This project reflects my learning process, including the questions, mistakes, experiments, and conclusions that helped me build confidence with Python and linear regression.*
