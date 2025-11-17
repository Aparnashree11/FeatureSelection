# Feature Selection on Stroke Prediction Dataset (Lab 5 MLOps)

## Overview
This project implements and compares various feature selection techniques on a stroke prediction dataset to identify the most relevant features for predicting stroke occurrence while reducing model complexity and computational requirements.

## Dataset
**Stroke Prediction Dataset**
- **Features**: 11 input features including demographic, health, and lifestyle variables
- **Target**: Binary classification (stroke/no stroke)
- **Challenge**: Highly imbalanced dataset (stroke cases are rare)

### Features:
- `gender` - Patient's gender
- `age` - Patient's age
- `hypertension` - Hypertension status (0/1)
- `heart_disease` - Heart disease status (0/1)
- `ever_married` - Marital status
- `work_type` - Type of occupation
- `Residence_type` - Urban/Rural residence
- `avg_glucose_level` - Average blood glucose level
- `bmi` - Body Mass Index
- `smoking_status` - Smoking history
- `stroke` - Target variable (0=No, 1=Yes)

## Methodology

### 1. Data Preprocessing
- Handle missing values (BMI imputation with median)
- Remove irrelevant features (ID column)
- Encode categorical variables using Label Encoding
- Address class imbalance using `class_weight='balanced'`

### 2. Feature Selection Techniques

#### **Filter Methods** (Statistical, model-independent)
- **Correlation with Target**: Select features highly correlated with stroke (threshold > 0.05)
- **Correlation Between Features**: Remove redundant highly correlated features
- **SelectKBest (ANOVA F-test)**: Select top K features based on F-statistics

#### **Wrapper Methods** (Model-dependent, iterative)
- **Recursive Feature Elimination (RFE)**: Iteratively remove least important features using RandomForest

#### **Embedded Methods** (Built into model training)
- **Feature Importance**: Extract importance scores from trained Random Forest
- **L1 Regularization (Lasso)**: Use LinearSVC with L1 penalty to eliminate features

### 3. Handling Class Imbalance
**Class Weights** (`class_weight='balanced'`) 

## Evaluation Metrics
- **Accuracy**: Overall correctness
- **ROC AUC**: Area under ROC curve
- **Precision**: Positive predictive value
- **Recall**: Sensitivity (critical for medical applications)
- **F1 Score**: Harmonic mean of precision and recall

## Future Improvements

1. **Hyperparameter Tuning**: Optimize Random Forest parameters
2. **Cross-Validation**: Use k-fold CV for robust evaluation
3. **Ensemble Methods**: Combine multiple models
4. **Feature Engineering**: Create interaction terms
5. **Deep Learning**: Try neural networks for complex patterns
