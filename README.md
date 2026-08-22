# 📊 Customer Churn Analysis & Retention Strategy

<p align="center">

<strong>Data Analysis | Exploratory Data Analysis | Statistical Analysis | Machine Learning | Customer Retention</strong>

</p>

<p align="center">

An end-to-end customer churn analysis project focused on understanding churn behavior, identifying high-risk and high-value customers, quantifying revenue at risk, and developing data-driven retention strategies.

</p>

---

## 📌 Project Overview

Customer retention is one of the most important levers for subscription-based businesses.

Acquiring a new customer can cost significantly more than retaining an existing customer. Therefore, understanding **why customers churn, which customers are most likely to leave, and where retention efforts should be prioritized** can directly support better business decisions.

This project analyzes customer-level data containing demographic information, engagement behavior, billing-related characteristics, subscription information, and customer churn status.

Rather than treating churn prediction as the final objective, this project focuses on a broader business question:

> **Where should the business spend its retention budget, and what result should it expect if it does?**

The analysis combines exploratory data analysis, statistical analysis, customer segmentation, predictive modeling, revenue-at-risk analysis, and actionable retention recommendations.

---

## 🎯 Business Objectives

The project aims to:

* Understand customer behaviors and account characteristics associated with churn.
* Identify the factors most strongly associated with customer churn.
* Analyze customer engagement and subscription behavior.
* Quantify the potential revenue at risk from customer churn.
* Identify **high-risk and high-value customer segments**.
* Build a predictive model to estimate customer churn likelihood.
* Use model results to validate important churn-related factors.
* Develop specific and actionable customer retention strategies.
* Help businesses prioritize limited retention resources.

---

## ❓ Key Business Question

The central question of this project is not simply:

> **"Who is going to churn?"**

Instead, the project asks:

> **"Where should this business spend its retention budget, and what result should it expect if it does?"**

This shifts the analysis from a purely technical prediction problem toward a **business-focused customer retention strategy**.

---

## 📂 Dataset

### Source

**Kaggle — Customer Churn Dataset**

The notebook identifies the dataset as a Kaggle Customer Churn Dataset and uses customer-level records from a subscription-style business.

### Dataset Size

* **64,374 customer records**
* **12 columns**

The notebook's loaded dataset contains 64,374 rows and 12 columns.

### Features

| Feature             | Description                                             |
| ------------------- | ------------------------------------------------------- |
| `CustomerID`        | Unique customer identifier                              |
| `Age`               | Customer age                                            |
| `Gender`            | Customer gender                                         |
| `Tenure`            | Customer tenure                                         |
| `Usage Frequency`   | Customer usage frequency                                |
| `Support Calls`     | Number of support calls                                 |
| `Payment Delay`     | Payment delay measure                                   |
| `Subscription Type` | Customer subscription category                          |
| `Contract Length`   | Contract duration                                       |
| `Total Spend`       | Customer total spending                                 |
| `Last Interaction`  | Number of days since the customer's last interaction    |
| `Churn`             | Target variable indicating whether the customer churned |

The notebook shows the target variable `Churn` as a binary value, with `1` representing churn and `0` representing non-churn in the displayed data.

---

## 🛠️ Technologies & Tools

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Statistical Analysis

* SciPy

### Machine Learning

* Scikit-learn

### Development Environment

* Google Colab
* Jupyter Notebook

The notebook imports Pandas, NumPy, Matplotlib, Seaborn, SciPy, and Scikit-learn preprocessing tools.

---

## 🔄 Project Workflow

```text
Business Understanding
        ↓
Dataset Understanding
        ↓
Data Loading
        ↓
Data Exploration
        ↓
Data Cleaning
        ↓
Data Quality Analysis
        ↓
Exploratory Data Analysis
        ↓
Statistical Analysis
        ↓
Feature Engineering
        ↓
Feature Encoding
        ↓
Feature Scaling
        ↓
Predictive Modeling
        ↓
Model Evaluation
        ↓
Churn Risk Analysis
        ↓
Revenue-at-Risk Analysis
        ↓
Customer Segmentation
        ↓
Retention Strategy
        ↓
Business Recommendations
```

---

# 🔍 1. Business Understanding

The project begins by defining the business problem before applying machine learning.

Subscription businesses depend heavily on customer retention because even relatively small improvements in churn can have a meaningful effect on customer lifetime value and revenue.

Therefore, the objective is to understand:

* Who is churning?
* What customer behaviors are associated with churn?
* Which customer groups represent the greatest risk?
* Which customers have high financial value?
* Where should retention resources be focused?

---

# 📥 2. Data Loading

The customer dataset is loaded using Pandas.

```python
import pandas as pd

customer = pd.read_csv(
    'customer_churn_dataset-testing-master.csv'
)
```

The notebook currently loads the dataset from a Google Colab file path.

For GitHub users, the dataset path should be updated to a local/relative path or the dataset should be obtained separately from the original source.

---

# 🔎 3. Data Exploration

The initial exploration focuses on understanding:

* Dataset dimensions
* Available columns
* Data types
* Customer attributes
* Target variable
* Numerical and categorical features
* General customer behavior

The dataset contains customer demographic, engagement, subscription, payment, spending, interaction, and churn information.

---

# 🧹 4. Data Cleaning

The data preparation stage is designed to ensure that the dataset is suitable for analysis and machine learning.

Typical checks include:

* Missing values
* Duplicate records
* Incorrect data types
* Invalid values
* Outliers
* Inconsistent categorical values
* Target-variable consistency

---

# 📊 5. Exploratory Data Analysis

Exploratory Data Analysis is used to understand relationships between customer characteristics and churn.

The analysis focuses on factors such as:

### 👤 Customer Demographics

* Age
* Gender

### 📱 Customer Engagement

* Usage Frequency
* Last Interaction
* Support Calls

### 💳 Payment Behavior

* Payment Delay
* Total Spend

### 📦 Subscription Characteristics

* Subscription Type
* Contract Length

### 🎯 Churn

* Churn distribution
* Customer characteristics associated with churn

---

# 📈 6. Statistical Analysis

Statistical analysis is used to investigate relationships between customer characteristics and churn.

The project uses:

```python
from scipy import stats
```

Statistical analysis helps move the project beyond simple visual observations and provides additional evidence for identifying potentially important churn-related factors.

---

# 🚨 7. Outlier Analysis

Numerical customer attributes can contain unusually high or low observations.

Outlier analysis helps identify unusual customer behavior and determine whether extreme observations require further investigation before modeling.

Potential numerical variables include:

* Age
* Tenure
* Usage Frequency
* Support Calls
* Payment Delay
* Total Spend
* Last Interaction

---

# ⚙️ 8. Feature Engineering

Customer attributes are prepared for analysis and predictive modeling.

Feature engineering focuses on transforming the available customer information into a format that can be effectively used by machine learning algorithms.

The project considers:

* Numerical features
* Categorical features
* Customer behavior variables
* Subscription characteristics
* Payment behavior
* Customer spending

---

# 🔤 9. Categorical Encoding

Categorical variables such as:

* Gender
* Subscription Type
* Contract Length

need to be converted into numerical representations before being used by many machine learning algorithms.

The notebook imports:

```python
from sklearn.preprocessing import LabelEncoder
```

for preprocessing categorical data.

---

# 📏 10. Feature Scaling

Numerical features can exist on different scales.

For example:

* Age
* Tenure
* Usage Frequency
* Support Calls
* Payment Delay
* Total Spend

Feature scaling helps ensure that variables with larger numerical ranges do not disproportionately influence algorithms that are sensitive to feature magnitude.

The notebook imports:

```python
from sklearn.preprocessing import StandardScaler
```

for feature scaling.

---

# 🤖 11. Predictive Modeling

A predictive modeling stage is included to estimate the likelihood of customer churn.

The model is intended primarily as a tool for:

* Estimating churn likelihood
* Identifying important factors
* Supporting customer risk analysis
* Validating findings from the exploratory analysis

The project therefore treats machine learning as one component of a broader business analysis rather than the final objective.

---

# 📏 12. Model Evaluation

The predictive model should be evaluated using appropriate classification metrics.

Relevant evaluation measures include:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

Where appropriate, additional classification evaluation can be used to understand the model's ability to distinguish churned and retained customers.

> **Note:** Specific model names, scores, and performance metrics should only be added here after they are confirmed from the final executed notebook.

---

# 💰 13. Revenue-at-Risk Analysis

A key component of this project is moving beyond churn percentages and considering the financial impact of churn.

Customer spending is used as a proxy for customer value.

The analysis therefore considers:

```text
Customer Churn
      +
Customer Value
      ↓
Revenue at Risk
```

This allows the business to distinguish between:

* High-risk, low-value customers
* Low-risk, high-value customers
* High-risk, high-value customers

The last group can represent an especially important target for retention efforts.

---

# 🎯 14. Customer Risk Segmentation

Instead of treating every churn-risk customer equally, the project focuses on identifying customers based on both:

**Churn Risk + Customer Value**

This creates a more actionable retention framework.

### Example Strategic Segments

| Segment                | Risk | Value | Priority     |
| ---------------------- | ---- | ----- | ------------ |
| High Risk + High Value | High | High  | 🔴 Very High |
| High Risk + Low Value  | High | Low   | 🟠 Medium    |
| Low Risk + High Value  | Low  | High  | 🟢 Monitor   |
| Low Risk + Low Value   | Low  | Low   | ⚪ Low        |

The notebook explicitly defines the goal of identifying customers who are **high risk and high value**, rather than simply labeling customers as high risk.

---

# 💡 15. Retention Strategy

The purpose of the analysis is to translate data findings into practical retention actions.

Potential strategy areas should be connected to the actual patterns identified in the analysis.

Examples include:

### 📞 Support-Related Risk

Customers showing elevated support activity may require proactive customer-success intervention.

### 💳 Payment-Related Risk

Customers showing payment delays may benefit from:

* Payment reminders
* Billing support
* Flexible payment options

### 📉 Engagement Risk

Customers with weaker usage or reduced interaction may benefit from:

* Re-engagement campaigns
* Product education
* Personalized usage recommendations

### 💎 High-Value Customers

High-value customers with elevated churn risk should receive prioritized retention attention.

---

# 📌 16. Business Recommendations

The project is designed to produce recommendations that are:

* Data-driven
* Customer-specific
* Financially informed
* Actionable
* Prioritized according to business value

Rather than making generic recommendations such as:

> "Improve customer service."

the project aims to answer:

> **Which customers should receive retention efforts, why should they receive them, and what is the potential business value of retaining them?**

---

# 📊 Key Analytical Areas

The project investigates the relationship between churn and:

```text
Age
Gender
Tenure
Usage Frequency
Support Calls
Payment Delay
Subscription Type
Contract Length
Total Spend
Last Interaction
```

with:

```text
Churn
```

as the primary target variable.

---

# 🧠 Business Insights Framework

The analysis follows this framework:

```text
Customer Data
     ↓
Customer Behavior
     ↓
Churn Drivers
     ↓
Churn Probability
     ↓
Customer Value
     ↓
Revenue at Risk
     ↓
Priority Segments
     ↓
Retention Actions
     ↓
Business Impact
```

This approach makes the project more than a basic classification exercise.

---

# 📁 Repository Structure

```text
Customer-Churn-Analysis-Retention-Strategy/
│
├── 📓 Customer_Churn_Analysis_Retention_Strategy.ipynb
│
├── 📄 README.md
│
├── 📄 requirements.txt
│
├── 📄 .gitignore
│
├── 📁 data/
│   └── README.md
│
└── 📁 images/
    ├── churn_distribution.png
    ├── correlation_heatmap.png
    ├── churn_analysis.png
    └── dashboard.png
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Analysis-Retention-Strategy.git
```

Navigate to the project:

```bash
cd Customer-Churn-Analysis-Retention-Strategy
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

# ▶️ How to Run

## Option 1 — Google Colab

Upload the notebook to Google Colab and execute the cells sequentially.

Make sure the required dataset is available at the expected path.

## Option 2 — Jupyter Notebook

Install Jupyter:

```bash
pip install notebook
```

Start Jupyter:

```bash
jupyter notebook
```

Open:

```text
Customer_Churn_Analysis_Retention_Strategy.ipynb
```

and execute the notebook cells sequentially.

---

# 📦 Required Python Libraries

```text
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
```

---

# 🔐 Dataset & Reproducibility Note

The original notebook references a Kaggle Customer Churn Dataset.

The dataset should be downloaded from its original source and placed in the appropriate local data directory before running the notebook.

For responsible repository management, large raw datasets should generally **not be committed directly to GitHub**.

Instead, provide:

* Dataset source
* Dataset download instructions
* Expected filename
* Expected folder location

---

# 📚 Dataset Source

The notebook identifies the dataset source as:

**Kaggle — Customer Churn Dataset**

Dataset reference:

https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset

---

# 🎓 Skills Demonstrated

This project demonstrates practical experience in:

* Python
* Pandas
* NumPy
* Data Cleaning
* Exploratory Data Analysis
* Statistical Analysis
* Data Visualization
* Feature Engineering
* Categorical Encoding
* Feature Scaling
* Machine Learning
* Classification
* Model Evaluation
* Customer Segmentation
* Churn Analysis
* Revenue-at-Risk Analysis
* Business Analytics
* Customer Retention Strategy
* Data-Driven Decision Making

---

# 💼 Business Value

Customer churn is not only a machine learning problem.

A useful churn analysis should help a business understand:

```text
Who is leaving?
      ↓
Why are they leaving?
      ↓
How valuable are they?
      ↓
How much revenue is at risk?
      ↓
Who should we prioritize?
      ↓
What retention action should we take?
```

This project is structured around that complete decision-making process.

---

# 🚀 Future Improvements

Potential extensions for this project include:

* Hyperparameter tuning
* Cross-validation
* Additional classification algorithms
* ROC-AUC analysis
* Precision-Recall analysis
* SHAP-based model explainability
* Automated customer risk scoring
* Customer lifetime value modeling
* Retention campaign simulation
* Cost-benefit analysis of retention campaigns
* Deployment as a web application
* Interactive Power BI dashboard
* Automated churn monitoring pipeline

---

# 📌 Project Limitations

The analysis is based on the available customer-level dataset and the variables provided within it.

Customer churn is influenced by many factors, and the available dataset may not capture every real-world driver of customer behavior.

Therefore, model predictions should be interpreted as **decision-support information**, not certainty about whether an individual customer will churn.

---

# 🏆 Conclusion

This project demonstrates an end-to-end approach to customer churn analysis that connects **data analysis and machine learning with business decision-making**.

The analysis begins with understanding customer behavior and churn patterns, then moves toward identifying financially important customer segments and developing targeted retention strategies.

The ultimate goal is not simply to predict churn.

It is to help answer:

> **Where should the business focus its limited retention resources to achieve the greatest potential impact?**

---

## 👨‍💻 Author

**SREEHARI.P**

Data Science | Data Analytics | Machine Learning

---

## ⭐ If You Find This Project Useful

If you find this project helpful or interesting, consider giving the repository a ⭐ on GitHub.

---

## 🔖 Topics

```text
#Python
#DataScience
#DataAnalytics
#MachineLearning
#CustomerChurn
#ChurnPrediction
#CustomerRetention
#EDA
#Pandas
#ScikitLearn
#BusinessAnalytics
#Classification
```

