# Fraud Detection System

A comprehensive data science project for detecting fraudulent transactions using various classification algorithms and deployed as an interactive web application.

## 🎯 Project Overview

This project demonstrates a complete data science workflow for fraud detection, from initial data exploration to model deployment. The system analyzes transaction data to identify potentially fraudulent activities using advanced machine learning techniques.

## 🔍 Data Exploration & Preparation

### 1. Data Exploration & Initial Observations
- Conducted thorough exploratory data analysis to understand the dataset structure
- Identified key patterns and characteristics in the fraud detection dataset
- Analyzed data distribution, and potential anomalies

### 2. Hypothesis Formation
- Developed data-driven hypotheses about factors contributing to fraudulent transactions
- Formulated testable assumptions based on initial observations

### 3. Feature Engineering & Hypothesis Testing
- Engineered relevant features to improve model performance
- Validated initial hypotheses through comprehensive exploratory data analysis
- Created visualizations to support findings and insights

### 4. Data Preprocessing
- Ensured proper handling of both categorical and numerical data types
- Prepared dataset for machine learning model training

## 🤖 Machine Learning Pipeline

### Model Selection & Training
Implemented and compared multiple classification algorithms:

- **DummyClassifier** (Baseline model)
- **Logistic Regression**
- **K-Nearest Neighbors (KNN)**
- **Support Vector Machine (SVM)**
- **Random Forest**
- **XGBoost**
- **LightGBM**

### Model Evaluation
- Conducted initial performance comparison across all models
- Applied **Cross-Validation** for robust model assessment
- Compared performance metrics to identify the best-performing algorithm

### Hyperparameter Optimization
- Selected **XGBoost** as the final model based on performance results
- Implemented hyperparameter tuning with flexibility for:
  - **RandomizedSearchCV** for efficient parameter space exploration
  - **GridSearchCV** for comprehensive parameter optimization

## 🚀 Deployment

The fraud detection system is deployed as an interactive web application using **Streamlit**.

### Running the Application
```bash
streamlit run deploy.py
```

The web interface allows users to:
- Input transaction details
- Get real-time fraud predictions