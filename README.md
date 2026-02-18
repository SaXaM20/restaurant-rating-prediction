 Restaurant Rating Prediction System

End-to-End Machine Learning Regression Project
 Executive Summary

This project develops a production-oriented machine learning pipeline to predict restaurant aggregate ratings using structured restaurant metadata.

The system performs:

Data preprocessing & cleaning

Feature engineering

Regression modeling

Model evaluation

Feature importance analysis

Business interpretation

The final deployed model (Random Forest Regressor) achieved:

R² Score: 0.6127
RMSE: 0.3460

This demonstrates strong predictive capability on real-world restaurant data.

 Dataset Overview

Dataset Size: 9,551 rows × 21 columns

Source: Zomato Restaurants Dataset (Kaggle)

Target Variable: Aggregate rating

Key Features
Feature	Description
Votes	Total customer votes
Cuisines	Type of cuisines offered
Average Cost for Two	Pricing indicator
City	Location of restaurant
Price Range	Cost tier (1–4)
Has Online Delivery	Binary service feature
Has Table Booking	Reservation availability
 Technology Stack

Python 3.x

Pandas

NumPy

Scikit-learn

Matplotlib

Seaborn

 Installation Guide
1️ Clone Repository
git clone https://github.com/yourusername/restaurant-rating-prediction.git
cd restaurant-rating-prediction

2️ Create Virtual Environment (Recommended)
python -m venv venv


Activate:

Windows

venv\Scripts\activate


Mac/Linux

source venv/bin/activate

3️ Install Required Dependencies
pip install pandas numpy matplotlib seaborn scikit-learn


Or create a requirements.txt:

pandas
numpy
matplotlib
seaborn
scikit-learn


Install via:

pip install -r requirements.txt

 How to Run

Place:

zomato.csv


inside the project directory.

Then run:

python restaurant_model.py

 Machine Learning Pipeline
1️ Data Cleaning

Removed irrelevant features (ID, Address, Coordinates)

Removed unrated restaurants (rating = 0)

Handled missing cuisines

Converted binary Yes/No features to 1/0

Encoded categorical variables

2️ Model Training

Three regression models were implemented:

Linear Regression (Baseline)

Decision Tree Regressor

Random Forest Regressor (Final Model)

 Model Performance Results (Your Actual Output)
 Linear Regression
MSE  : 0.1891758154335768
RMSE : 0.43494346234145975
R2   : 0.38833579310215927


Interpretation:
Moderate predictive capability. Limited due to linear assumptions.

 Decision Tree
MSE  : 0.2286248030699484
RMSE : 0.4781472608527574
R2   : 0.2607849554078996


Interpretation:
Overfitting likely. Poor generalization compared to baseline.

 Random Forest (Best Model)
MSE  : 0.11978162998372138
RMSE : 0.3460948280222075
R2   : 0.61270876228548

 Final Selected Model: Random Forest Regressor

Reason:

Highest R²

Lowest RMSE

Better bias-variance tradeoff

Handles nonlinear relationships

 Feature Importance Analysis

Top Influential Features:

Feature	Importance
Votes	0.551089
Cuisines	0.150895
Average Cost for Two	0.097860
Country Code	0.085653
City	0.070110
Interpretation:

 Votes alone contribute 55% importance → Social proof dominates rating.

 Cuisine diversity strongly impacts perception.

 Pricing strategy influences rating behavior.

 Location contributes measurable variance.

Business Insight:
Restaurants should focus on increasing customer engagement (votes/reviews) as it heavily influences perceived rating.

 Feature Importance Visualization

(Include your generated bar plot screenshot here)

This graph confirms that Votes is the dominant predictive feature, significantly outweighing service-based features.

 Model Architecture Summary
Raw Data
   ↓
Data Cleaning
   ↓
Encoding & Feature Engineering
   ↓
Train-Test Split (80-20)
   ↓
Model Training
   ↓
Evaluation (MSE, RMSE, R²)
   ↓
Feature Importance Analysis

 Business Applications

This system can be used for:

Restaurant success prediction

Strategic pricing analysis

Location-based performance modeling

Delivery optimization decisions

Investor decision-making models

 Future Enhancements (Industry-Level Improvements)

Cross-validation (K-Fold)

Hyperparameter tuning (GridSearchCV)

Gradient Boosting / XGBoost

Model deployment using:

Flask API

FastAPI

Streamlit dashboard

Real-time prediction endpoint

Feature scaling pipeline using ColumnTransformer

SHAP value interpretability analysis

 Limitations

Label Encoding may introduce ordinal bias

No hyperparameter optimization applied

Limited feature engineering on text data (Cuisines)

 Key Learning Outcomes

End-to-end ML workflow

Regression model comparison

Bias-variance tradeoff understanding

Feature importance interpretation

Business-driven ML analysis

 Author

Shaksham Jain
B.Tech – AI & Data Analytics
Skills: Python | ML | SQL | Power BI | Predictive Modeling