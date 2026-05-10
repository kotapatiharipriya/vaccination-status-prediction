"""
Vaccination Status Prediction using ML Classifiers
====================================================
Dataset: Simulated H1N1-style vaccination survey data
Classifiers: Decision Tree, AdaBoost, Gradient Boosting, Random Forest
Evaluation: 5% overfitting threshold between train/test accuracy
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. GENERATE / LOAD DATASET
# ============================================================
DATA_PATH = 'data/vaccination_data.csv'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs('data', exist_ok=True)

def generate_dataset(n=3000, seed=42):
    """Generate a realistic vaccination prediction dataset."""
    np.random.seed(seed)
    
    age = np.random.randint(18, 85, n)
    sex = np.random.choice(['Male', 'Female'], n)
    education = np.random.choice(['< 12 Years', '12 Years', 'College', 'Graduate'], n, p=[0.15, 0.30, 0.35, 0.20])
    income = np.random.choice(['Below Poverty', '<= $75k', '> $75k'], n, p=[0.20, 0.50, 0.30])
    health_insurance = np.random.choice([0, 1], n, p=[0.15, 0.85])
    chronic_condition = np.random.choice([0, 1], n, p=[0.65, 0.35])
    health_worker = np.random.choice([0, 1], n, p=[0.88, 0.12])
    opinion_effectiveness = np.random.randint(1, 6, n)  # 1-5 scale
    opinion_risk = np.random.randint(1, 6, n)
    doctor_recommendation = np.random.choice([0, 1], n, p=[0.45, 0.55])
    
    # Generate target with realistic correlations
    prob = (
        0.05 +
        0.08 * (age > 50).astype(float) +
        0.12 * (education == 'Graduate').astype(float) +
        0.06 * (education == 'College').astype(float) +
        0.10 * (income == '> $75k').astype(float) +
        0.08 * health_insurance +
        0.05 * chronic_condition +
        0.15 * health_worker +
        0.06 * (opinion_effectiveness >= 4).astype(float) +
        -0.04 * (opinion_risk >= 4).astype(float) +
        0.18 * doctor_recommendation +
        np.random.normal(0, 0.08, n)
    )
    prob = np.clip(prob, 0.02, 0.98)
    vaccinated = (np.random.random(n) < prob).astype(int)
    
    df = pd.DataFrame({
        'age': age,
        'sex': sex,
        'education': education,
        'income_level': income,
        'health_insurance': health_insurance,
        'chronic_condition': chronic_condition,
        'health_worker': health_worker,
        'opinion_effectiveness': opinion_effectiveness,
        'opinion_risk': opinion_risk,
        'doctor_recommendation': doctor_recommendation,
        'vaccinated': vaccinated
    })
    
    # Inject missing values
    missing_idx = np.random.choice(n, size=80, replace=False)
    df.loc[missing_idx[:20], 'age'] = np.nan
    df.loc[missing_idx[20:40], 'opinion_effectiveness'] = np.nan
    df.loc[missing_idx[40:60], 'income_level'] = np.nan
    df.loc[missing_idx[60:], 'education'] = np.nan
    
    df.to_csv(DATA_PATH, index=False)
    print(f"Dataset saved to {DATA_PATH} ({n} rows)")
    return df

if not os.path.exists(DATA_PATH):
    df = generate_dataset()
else:
    df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")

# ============================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("  EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nStatistical Summary:")
print(df.describe())

print(f"\nTarget distribution:")
print(df['vaccinated'].value_counts())
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ============================================================
# 3. DATA CLEANING
# ============================================================
print("\n" + "=" * 60)
print("  DATA CLEANING")
print("=" * 60)

print(f"Shape before cleaning: {df.shape}")

df.dropna(inplace=True)
print(f"After dropping NaN: {df.shape}")

df.drop_duplicates(inplace=True)
print(f"After dropping duplicates: {df.shape}")

# Encode categorical variables
le = LabelEncoder()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nEncoding categorical columns: {categorical_cols}")

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("Encoding complete.")

# Outlier removal (numerical features only, skip binary cols)
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    if IQR == 0:
        return dataframe
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower) & (dataframe[column] <= upper)]

outlier_cols = ['age', 'opinion_effectiveness', 'opinion_risk']
for col in outlier_cols:
    df = remove_outliers_iqr(df, col)

print(f"After outlier removal: {df.shape}")

# ============================================================
# 4. VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("  GENERATING VISUALIZATIONS")
print("=" * 60)

# Target distribution
plt.figure(figsize=(6, 4))
df['vaccinated'].value_counts().plot(kind='bar', color=['#4A90D9', '#E8744F'], edgecolor='black')
plt.title('Target Variable Distribution', fontsize=14)
plt.xlabel('Vaccinated (0=No, 1=Yes)')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: target_distribution.png")

# Correlation heatmap
plt.figure(figsize=(12, 9))
sns.heatmap(df.corr(), annot=True, cmap='RdBu_r', fmt='.2f', linewidths=0.5, center=0)
plt.title('Correlation Heatmap', fontsize=16)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: correlation_heatmap.png")

# Box plots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, col in enumerate(['age', 'opinion_effectiveness', 'opinion_risk']):
    sns.boxplot(y=df[col], ax=axes[i], color='lightcoral')
    axes[i].set_title(f'Boxplot: {col}', fontsize=12)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: boxplots.png")

# ============================================================
# 5. MODEL TRAINING & EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("  MODEL TRAINING & EVALUATION")
print("=" * 60)

X = df.drop(columns=['vaccinated'])
y = df['vaccinated']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Features: {list(X.columns)}")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

# Define classifiers
classifiers = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
cmap_choices = {'Decision Tree': 'Blues', 'AdaBoost': 'Oranges', 
                'Gradient Boosting': 'Greens', 'Random Forest': 'Purples'}

for name, model in classifiers.items():
    print(f"\n{'=' * 55}")
    print(f"  {name}")
    print(f"{'=' * 55}")
    
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train) * 100
    test_score = model.score(X_test, y_test) * 100
    diff = abs(train_score - test_score)
    
    y_pred = model.predict(X_test)
    
    results[name] = {
        'train_score': train_score,
        'test_score': test_score,
        'difference': diff,
        'y_pred': y_pred
    }
    
    print(f"  Training Accuracy:  {train_score:.2f}%")
    print(f"  Testing Accuracy:   {test_score:.2f}%")
    print(f"  Difference:         {diff:.2f}%")
    
    if diff > 5:
        print(f"  ⚠️  Difference exceeds 5% — potential overfitting!")
    else:
        print(f"  ✅ Difference within 5% — good generalization!")
    
    print(f"\n  Classification Report:")
    report = classification_report(y_test, y_pred)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap_choices[name],
                xticklabels=['Not Vaccinated', 'Vaccinated'],
                yticklabels=['Not Vaccinated', 'Vaccinated'])
    plt.title(f'{name} - Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    fname = name.lower().replace(' ', '_')
    plt.savefig(f'{RESULTS_DIR}/confusion_matrix_{fname}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: confusion_matrix_{fname}.png")

# ============================================================
# 6. CLASSIFIER COMPARISON
# ============================================================
print("\n" + "=" * 60)
print("  CLASSIFIER COMPARISON")
print("=" * 60)

comparison = pd.DataFrame({
    'Classifier': list(results.keys()),
    'Train Accuracy (%)': [results[k]['train_score'] for k in results],
    'Test Accuracy (%)': [results[k]['test_score'] for k in results],
    'Difference (%)': [results[k]['difference'] for k in results],
    'Overfit?': ['Yes ⚠️' if results[k]['difference'] > 5 else 'No ✅' for k in results]
})

print(comparison.to_string(index=False))

# Bar chart comparison
classifier_names = list(results.keys())
train_scores = [results[k]['train_score'] for k in classifier_names]
test_scores = [results[k]['test_score'] for k in classifier_names]

x = np.arange(len(classifier_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, train_scores, width, label='Training Accuracy', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, test_scores, width, label='Testing Accuracy', color='coral', edgecolor='black')

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Classifier Performance Comparison', fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(classifier_names, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(0, 110)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/classifier_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved: classifier_comparison.png")

# ============================================================
# 7. SAVE RESULTS SUMMARY
# ============================================================
results_text = f"""
VACCINATION STATUS PREDICTION - RESULTS SUMMARY
=================================================

Dataset: {df.shape[0]} samples after cleaning
Features: {list(X.columns)}
Classifiers: Decision Tree, AdaBoost, Gradient Boosting, Random Forest
Overfitting Threshold: 5%

COMPARISON TABLE:
-----------------
{comparison.to_string(index=False)}

EVALUATION CRITERION:
---------------------
- If Train-Test difference <= 5%: Good generalization ✅
- If Train-Test difference >  5%: Potential overfitting ⚠️
"""

with open(f'{RESULTS_DIR}/results_summary.txt', 'w') as f:
    f.write(results_text)
print("  Saved: results_summary.txt")

print("\n" + "=" * 60)
print("  ALL DONE! Check the results/ folder for outputs.")
print("=" * 60)
