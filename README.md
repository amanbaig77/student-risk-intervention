# 🎓 Student Risk & Intervention System

An end-to-end Machine Learning project that predicts student academic risk and provides intervention recommendations based on academic performance, attendance, engagement, and behavioral indicators.

## 📌 Project Overview

Students who are struggling academically are often identified only after their performance has already declined significantly.

This project implements an early-warning Machine Learning system that analyzes student academic, attendance, engagement, and behavioral information to predict whether a student may be academically at risk.

The system also provides intervention recommendations based on the identified risk factors.

The project demonstrates a complete Machine Learning workflow from data preparation and model training to prediction and deployment through a Streamlit application.

## 🎯 Problem Statement

Educational institutions collect large amounts of student academic and behavioral data, but identifying students who need support at an early stage can be difficult.

The objective of this project is to develop a Machine Learning-based early-warning system that can:

1. Analyze student academic and behavioral information.
2. Identify students who may be at academic risk.
3. Estimate their risk probability.
4. Compare multiple Machine Learning algorithms.
5. Select an effective model based on evaluation metrics.
6. Provide targeted intervention recommendations.

## 🚀 Key Features

- End-to-end Machine Learning pipeline
- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Feature engineering
- Train-test split
- Feature scaling
- Multiple classification algorithms
- Cross-validation
- Model comparison
- Confusion matrix
- Accuracy, Precision, Recall and F1-score evaluation
- Saved trained model
- Student risk prediction
- Risk probability estimation
- Rule-based intervention recommendations
- Interactive Streamlit dashboard

## 🏗️ System Workflow

Student Data
     ↓
Data Preprocessing
     ↓
Exploratory Data Analysis
     ↓
Feature Engineering
     ↓
Train/Test Split
     ↓
Feature Scaling
     ↓
Machine Learning Models
     ↓
Cross-Validation
     ↓
Model Comparison
     ↓
Best Model
     ↓
Risk Prediction
     ↓
Intervention Recommendation
     ↓
Streamlit Application

## 📊 Dataset

The project uses student academic, attendance, engagement, and behavioral features.

The dataset contains features such as:

| Feature | Description |
|---|---|
| Attendance | Student attendance percentage |
| Assignment Average | Average assignment performance |
| Quiz Average | Average quiz performance |
| Internal Marks | Internal assessment performance |
| Previous CGPA | Previous academic performance |
| Previous Semester Marks | Previous semester performance |
| Study Hours | Average daily study hours |
| Class Participation | Classroom engagement level |
| Late Submissions | Number of late assignments |
| Backlogs | Number of academic backlogs |
| Subjects Failed | Number of failed subjects |
| Recent Test Score | Recent academic performance |
| Performance Trend | Recent performance direction |
| At Risk | Target variable |

The project uses generated/demo student data for development and demonstration purposes.

## 🧠 Feature Engineering

Feature engineering is used to transform raw student information into more meaningful Machine Learning features.

The project considers relationships between:

- Academic performance
- Attendance
- Recent performance
- Previous academic history
- Student engagement
- Study behavior
- Assignment submission behavior
- Backlogs and failed subjects

The purpose of feature engineering is to provide the models with useful signals that can help distinguish between students who are at risk and students who are not at risk.

## 🤖 Machine Learning Models

The project compares multiple classification algorithms.

### 1. Logistic Regression

Used as a baseline classification algorithm for predicting the probability of academic risk.

### 2. Decision Tree

Uses a series of decision rules to classify students based on their features.

### 3. Random Forest

Combines multiple decision trees to improve generalization and reduce dependence on a single decision tree.

### 4. K-Nearest Neighbors

Classifies a student based on the similarity between that student and nearby training examples.

### 5. Support Vector Machine

Attempts to find an effective decision boundary between different classes in the feature space.

## 🔬 Model Training

The dataset is divided into training and testing data.

Complete Dataset
       |
       +---- Training Data
       |
       +---- Testing Data

The training data is used for model development and cross-validation.

The test data is kept separate and is used for final evaluation.

Cross-validation is used to obtain a more reliable estimate of model performance and reduce dependence on a single train/validation split.

## ⚙️ Preprocessing

The Machine Learning pipeline performs preprocessing before model training.

Important preprocessing steps include:

- Data cleaning
- Handling missing values where required
- Feature selection
- Feature transformation
- Feature scaling where appropriate

Feature scaling is particularly useful for algorithms such as:

- Logistic Regression
- KNN
- SVM

Tree-based algorithms such as Decision Tree and Random Forest are generally less sensitive to feature scale.

## 📈 Evaluation Metrics

The models are evaluated using multiple classification metrics.

### Accuracy

Measures the percentage of total predictions that are correct.

### Precision

Measures how many of the students predicted as at-risk were actually at-risk.

### Recall

Measures how many of the truly at-risk students were successfully identified.

Recall is particularly important for an early-warning system because failing to identify a genuinely at-risk student can be more problematic than generating an additional false alert.

### F1-Score

Provides a balance between precision and recall.

### ROC-AUC

Measures how effectively the model distinguishes between different classes across probability thresholds.

### Confusion Matrix

The project also analyzes:

- True Positive
- True Negative
- False Positive
- False Negative

## 📊 Exploratory Data Analysis

Exploratory Data Analysis is performed to understand the dataset and identify relationships between student characteristics and academic risk.

The project generates reports and visualizations including:

- Risk distribution
- Correlation matrix
- Risk vs attendance
- Risk vs internal marks
- Risk vs performance trend
- Risk vs previous CGPA
- Risk vs quiz average
- Outlier analysis

Generated reports are available inside the reports/ directory.

## 🎯 Student Risk Prediction

The trained Machine Learning model can be used to predict the academic risk of a new student.

The application processes the student's input features and generates a prediction.

The output can include:

- Risk Probability
- Risk Level
- Intervention Recommendations

Example:

Risk Probability: 78%
Risk Level: HIGH

The actual prediction depends on the trained model and the student's input data.

## 🛠️ Intervention System

The project goes beyond simple risk prediction by providing intervention recommendations based on identified risk factors.

### Attendance Risk

Possible recommendations:

- Attendance monitoring
- Faculty/advisor follow-up
- Attendance improvement plan

### Academic Performance Risk

Possible recommendations:

- Remedial support
- Targeted practice
- Academic mentoring

### Declining Performance

Possible recommendations:

- Early faculty intervention
- Regular performance monitoring
- Additional assessments

### Backlogs

Possible recommendations:

- Backlog-clearing study plan
- Subject-specific academic support

### Late Submissions

Possible recommendations:

- Assignment reminders
- Progress checkpoints
- Time-management support

### Low Engagement

Possible recommendations:

- Faculty mentoring
- Study planning
- Increased classroom participation

The intervention layer converts the ML prediction into actionable decision-support information.

## 🖥️ Streamlit Application

The project includes an interactive Streamlit web application.

Users can enter student information such as:

- Attendance
- Assignment performance
- Quiz performance
- Internal marks
- Previous CGPA
- Previous academic performance
- Recent test score
- Performance trend
- Study hours
- Class participation
- Late submissions
- Backlogs
- Failed subjects

The application then displays the predicted risk and intervention recommendations.

## 📁 Project Structure

student-risk-intervention/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│
├── models/
│
├── notebooks/
│
├── reports/
│
└── src/
    ├── generate_data.py
    ├── preprocess.py
    ├── feature_engineering.py
    ├── eda.py
    ├── train.py
    ├── predict.py
    └── intervention.py

## ⚡ Installation

### 1. Clone the repository

git clone https://github.com/amanbaig77/student-risk-intervention.git

### 2. Move into the project directory

cd student-risk-intervention

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the virtual environment

For macOS/Linux:

source venv/bin/activate

For Windows:

venv\Scripts\activate

### 5. Install dependencies

pip install -r requirements.txt

## ▶️ Running the Project

Run the Streamlit application:

python -m streamlit run app.py

The application will open in your browser.

If you want to reproduce the Machine Learning pipeline, run the project scripts according to the workflow:

python src/generate_data.py
python src/preprocess.py
python src/feature_engineering.py
python src/eda.py
python src/train.py

Then start the application:

python -m streamlit run app.py

## 📂 Reports and Outputs

Generated analysis and model reports are stored inside the reports/ directory.

Important outputs include:

- correlation_matrix.png
- model_comparison.csv
- outlier_report.csv
- risk_distribution.png
- risk_vs_attendance.png
- risk_vs_internal_marks.png
- risk_vs_performance_trend.png
- risk_vs_previous_cgpa.png
- risk_vs_quiz_avg.png

The trained model and related files are stored inside the models/ directory.

## 🔐 Data Privacy

This project is intended for educational and demonstration purposes.

The repository should not contain real personally identifiable student information.

For real-world deployment, student data would require appropriate privacy, security, access-control, and institutional policies.

## ⚠️ Limitations

- The project uses generated/demo data for development and demonstration.
- Predictions should not be treated as definitive judgments about students.
- Intervention recommendations are rule-based.
- Real-world deployment would require validated institutional data.
- Model performance depends on the quality and representativeness of the training data.
- Additional fairness and bias analysis would be required before real-world deployment.
- The system should support human decision-making rather than automatically making high-impact decisions about students.

## 🔮 Future Improvements

Possible future improvements include:

- Integration with real educational databases
- Explainable AI using SHAP
- Student performance time-series analysis
- Automated faculty notifications
- Personalized intervention plans
- Model monitoring
- Fairness and bias evaluation
- Database integration
- Authentication and role-based access
- Cloud deployment
- Real-time student dashboards
- Automated intervention tracking
- Model retraining using new student data

## 💻 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Git
- GitHub

## 🎓 Learning Outcomes

This project demonstrates practical understanding of:

- Supervised Machine Learning
- Classification
- Data preprocessing
- Exploratory Data Analysis
- Feature engineering
- Feature scaling
- Train-test splitting
- Cross-validation
- Model comparison
- Classification evaluation metrics
- Confusion matrix
- Model persistence
- Prediction pipelines
- Decision-support systems
- Streamlit application development
- Git and GitHub

## 🎯 Project Objective

The main objective of this project is to demonstrate how Machine Learning can be used to build an early-warning system that identifies students who may require additional academic support and converts model predictions into actionable intervention recommendations.

Student Data
     ↓
Data Processing
     ↓
Machine Learning
     ↓
Risk Prediction
     ↓
Risk Analysis
     ↓
Intervention Recommendation
     ↓
Decision Support

## 📜 License

This project is intended for educational and demonstration purposes.