# Vaccination Status Prediction using ML Classifiers

A machine learning classification project that predicts whether a person is **vaccinated or not** using four classifiers, with a **5% overfitting threshold** to evaluate model reliability.

## Project Overview

This project trains and compares four classification algorithms on a vaccination survey dataset. Features include demographics (age, sex, education, income), health factors (insurance, chronic conditions, health worker status), and opinions (vaccine effectiveness, risk perception, doctor recommendation).

A key evaluation criterion: if the gap between training and testing accuracy exceeds **5%**, the model is flagged for overfitting.

## Tech Stack

- **Python 3.x**
- **NumPy** — numerical computations
- **Pandas** — data manipulation & analysis
- **Matplotlib & Seaborn** — data visualization
- **Scikit-learn** — model training, evaluation & preprocessing

## Project Structure

```
vaccination-prediction/
├── data/
│   └── vaccination_data.csv                      # Dataset (3000 rows)
├── results/
│   ├── target_distribution.png                   # Class balance visualization
│   ├── correlation_heatmap.png                   # Feature correlations
│   ├── boxplots.png                              # Outlier visualization
│   ├── confusion_matrix_decision_tree.png        # Decision Tree CM
│   ├── confusion_matrix_adaboost.png             # AdaBoost CM
│   ├── confusion_matrix_gradient_boosting.png    # Gradient Boosting CM
│   ├── confusion_matrix_random_forest.png        # Random Forest CM
│   ├── classifier_comparison.png                 # Side-by-side bar chart
│   └── results_summary.txt                       # Full results text
├── vaccination_prediction.py                      # Standalone Python script
├── vaccination_prediction.ipynb                   # Jupyter Notebook (with outputs)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

```bash
git clone https://github.com/<your-username>/vaccination-prediction.git
cd vaccination-prediction
pip install -r requirements.txt
```

**Run the script:**
```bash
python vaccination_prediction.py
```

**Or open the notebook:**
```bash
jupyter notebook vaccination_prediction.ipynb
```

## Dataset

| Feature | Type | Description |
|---------|------|-------------|
| `age` | int | Age of the person (18-84) |
| `sex` | cat | Male / Female |
| `education` | cat | < 12 Years, 12 Years, College, Graduate |
| `income_level` | cat | Below Poverty, <= $75k, > $75k |
| `health_insurance` | bin | Has health insurance (0/1) |
| `chronic_condition` | bin | Has chronic health condition (0/1) |
| `health_worker` | bin | Is a health worker (0/1) |
| `opinion_effectiveness` | int | Belief in vaccine effectiveness (1-5) |
| `opinion_risk` | int | Perceived risk of vaccine (1-5) |
| `doctor_recommendation` | bin | Doctor recommended vaccine (0/1) |
| `vaccinated` | bin | **Target** — vaccinated or not (0/1) |

- **Raw size:** 3000 rows
- **After cleaning:** 2907 rows

## Results

| Classifier | Train Accuracy | Test Accuracy | Difference | Overfit? |
|------------|---------------|--------------|------------|----------|
| **Decision Tree** | 99.91% | 54.98% | 44.93% | Yes ⚠️ |
| **AdaBoost** | 65.29% | 65.12% | 0.17% | **No ✅** |
| **Gradient Boosting** | 69.85% | 64.60% | 5.24% | Yes ⚠️ |
| **Random Forest** | 99.91% | 59.79% | 40.12% | Yes ⚠️ |

### Classifier Comparison

![Classifier Comparison](results/classifier_comparison.png)

### Confusion Matrices

| Decision Tree | AdaBoost |
|:---:|:---:|
| ![DT](results/confusion_matrix_decision_tree.png) | ![Ada](results/confusion_matrix_adaboost.png) |

| Gradient Boosting | Random Forest |
|:---:|:---:|
| ![GB](results/confusion_matrix_gradient_boosting.png) | ![RF](results/confusion_matrix_random_forest.png) |

## Key Findings

- **Decision Tree** and **Random Forest** achieved ~99.9% training accuracy but only ~55-60% on testing — severe overfitting.
- **AdaBoost** generalized best with only **0.17%** gap between train and test — well within the 5% threshold.
- **Gradient Boosting** was borderline at **5.24%** difference.
- The 5% threshold criterion successfully identified unreliable models.

## Overfitting Criterion

| Condition | Interpretation |
|-----------|---------------|
| Train-Test difference ≤ 5% | Good generalization ✅ |
| Train-Test difference > 5% | Potential overfitting ⚠️ |

## Future Improvements

- Hyperparameter tuning (max_depth, min_samples_split) to reduce Decision Tree / Random Forest overfitting
- Cross-validation for more robust evaluation
- Feature importance analysis and feature selection
- Try XGBoost, SVM, or Logistic Regression
- Apply SMOTE for class imbalance

## License

MIT License — see [LICENSE](LICENSE) for details.
