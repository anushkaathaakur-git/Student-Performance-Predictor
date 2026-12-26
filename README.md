# Student Performance Predictor

A machine learning web application that predicts a student's average academic score based on selected background, educational, and test-preparation details. Built using Python, Scikit-learn, and Streamlit.
# Student Performance Predictor

Live Demo:[Click here to try the Student Performance Predictor](https://studennt-performance-predictor.streamlit.app/)

## 1. Project Overview

The **Student Performance Predictor** is a regression-based machine learning project developed to explore how different student-related factors are associated with academic performance.

The application takes five input features and estimates a student's average score out of 100. Users can enter the student's details through an interactive Streamlit interface and receive an instant prediction.

The project covers the complete machine learning workflow, including:

- Exploratory Data Analysis (EDA)
- Data preprocessing
- Feature engineering
- Model training and evaluation
- Model comparison and hyperparameter tuning
- Model saving and loading
- Building an interactive web application

### Project Workflow

```mermaid
flowchart TD
    A[("StudentsPerformance.csv<br/>1,000 records")] --> B["EDA and data checks"]
    B --> C["Target: average of math,<br/>reading and writing scores"]
    C --> D["80:20 train-test split"]
    D --> E["One-Hot Encoding<br/>ColumnTransformer + Pipeline"]
    E --> F["Compare models: Dummy, Linear Regression,<br/>Random Forest, Tuned Random Forest"]
    F --> G["Select Linear Regression<br/>Test MAE 10.49, R² 0.162"]
    G --> H["Retrain on all data and<br/>save as student_model.pkl"]
    H --> J["predict.py"]
    I["User inputs in Streamlit app"] --> J
    J --> K["Predicted average score"]
```

## 2. Motivation

Academic performance can be influenced by several factors, including educational background, available resources, and preparation.

The motivation behind this project is to explore whether these factors can help estimate student performance and potentially support the early identification of students who may benefit from additional academic support.

The application is intended for educational exploration and awareness. Its predictions should not be treated as definitive measures of a student's ability or used as the sole basis for academic decisions.

## 3. Dataset

The project uses the **Students Performance in Exams** dataset, stored as `StudentsPerformance.csv`.

The dataset contains 1,000 student records and the following original features:

| Feature | Description |
|---|---|
| gender | Gender of the student |
| race/ethnicity | Student's race/ethnicity group |
| parental level of education | Highest education level of the student's parents |
| lunch | Type of lunch received |
| test preparation course | Whether the student completed the preparation course |
| math score | Mathematics examination score |
| reading score | Reading examination score |
| writing score | Writing examination score |

The three subject scores are used to construct the target variable.

## 4. Target Variable and Feature Selection

Instead of predicting an individual subject score, this project predicts the student's **average academic score**.

The target variable is created using:

\[
\text{average\_score} =
\frac{\text{math score}+\text{reading score}+\text{writing score}}{3}
\]

The five categorical features used as model inputs are:

- Gender
- Race/ethnicity
- Parental level of education
- Lunch
- Test preparation course

The original mathematics, reading, and writing scores are excluded from the input features because they are used to calculate the target variable. This prevents target leakage.

## 5. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset before training the models.

The analysis included:

- Understanding the dataset structure and data types.
- Checking for missing values and duplicate records.
- Examining descriptive statistics.
- Exploring categorical feature distributions.
- Visualizing the distributions of mathematics, reading, and writing scores.
- Studying relationships between student-related features and academic scores.

These steps helped identify the structure and characteristics of the data before preprocessing and model development.

## 6. Data Preprocessing

The preprocessing stage prepared the dataset for machine learning.

The following steps were performed:

1. Loaded the dataset using Pandas.
2. Checked for missing values and duplicate records.
3. Created the `average_score` target variable.
4. Separated the independent variables (X) and target variable (y).
5. Excluded the original subject scores from the input features.
6. Split the dataset into training and testing sets using an 80:20 ratio.
7. Applied One-Hot Encoding to categorical features.
8. Used a Scikit-learn `ColumnTransformer` and `Pipeline` to combine preprocessing and model training.

The train-test split used `random_state=42` to make the experiment reproducible.

## 7. Model Training and Evaluation

Multiple regression models were trained and evaluated to identify the most suitable model for this dataset.

The models explored were:

- Linear Regression
- Random Forest Regressor
- Tuned Random Forest Regressor
- Dummy Regressor (baseline)

### Evaluation Metrics

The models were evaluated using the following metrics:

| Metric | Meaning |
|---|---|
| MAE | Mean Absolute Error — average absolute difference between actual and predicted scores |
| RMSE | Root Mean Squared Error — gives greater weight to larger prediction errors |
| R² | Indicates how much variation in the target variable is explained by the model |

### Model Comparison

The final test-set results were:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Regressor | 11.63 | 14.78 | -0.019 |
| Linear Regression | **10.49** | **13.40** | **0.162** |
| Random Forest | 11.49 | 14.82 | -0.025 |
| Tuned Random Forest | 10.86 | 13.85 | 0.106 |

### Model Selection

Linear Regression was selected as the final model because it achieved the lowest MAE and RMSE and the highest R² among the evaluated models.

The final model achieved:

- **MAE:** 10.49
- **RMSE:** 13.40
- **R²:** 0.162

Cross-validation and RandomizedSearchCV were also used during model improvement to examine model performance and tune the Random Forest Regressor.

Although the tuned Random Forest performed better than the original Random Forest, it did not outperform Linear Regression on the final test-set comparison.

The selected Linear Regression pipeline was subsequently trained on the complete dataset and saved for use in the application.

## 8. Streamlit Web Application

The trained model is integrated into an interactive web application built using Streamlit.

### Application Features

- Student information input form.
- Selection of five categorical input features.
- Instant prediction of the estimated average score.
- Result slip displaying the predicted score out of 100.
- Illustrative score range based on the model's MAE.
- Expandable model accuracy explanation.
- Custom light theme configured through `.streamlit/config.toml`.

### Input Features

Users provide the following details:

1. Gender
2. Race/ethnicity
3. Parents' level of education
4. Lunch type
5. Test preparation course status

The application passes these inputs to the saved machine learning pipeline and displays the predicted average score.

### Model Performance Information

The application displays the final model's evaluation metrics:

- MAE: 10.49
- RMSE: 13.40
- R²: 0.162

The displayed score range is based on the model's MAE and should be interpreted as an approximate illustration of typical prediction error, not a guaranteed interval.

## 9. Project Structure

```text
Student-Performance-Predictor/
│
├── .streamlit/
│   └── config.toml
│
├── dataset/
│   └── StudentsPerformance.csv
│
├── models/
│   └── student_model.pkl
│
├── notebooks/
│   ├── univariateanalysis.ipynb
│   ├── bivariateanalysis.ipynb
│   ├── multivariateanalysis.ipynb
│   ├── datapreprocessing.ipynb
│   ├── modeltrainingeval.ipynb
│   └── modelimprovement.ipynb
│
├── src/
│   ├── __init__.py
│   └── predict.py
│
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 10. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Preprocessing, model training, and evaluation |
| Joblib | Saving and loading the trained model |
| Streamlit | Building the interactive web application |
| Jupyter Notebook | Exploratory analysis and model development |

## 11. Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd Student-Score-Predictor
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

From the project's root directory, execute:

```bash
streamlit run app.py
```

Streamlit will start the application and provide a local URL in the terminal. Open that URL in your browser.

## 12. Limitations

Although the project demonstrates a complete machine learning workflow, there are some limitations:

- The model was trained on a dataset containing 1,000 records.
- The final R² score of 0.162 indicates that the model explains only a limited proportion of the variation in student average scores.
- The selected input features do not capture every factor that can influence academic performance.
- Predictions may not generalize to students from different populations or educational settings.
- Some input features, particularly demographic characteristics, may introduce fairness and bias concerns.

Therefore, predictions should be treated as rough estimates for educational exploration, not as definitive assessments or high-stakes decision-making tools.

## 13. Future Improvements

Possible future improvements include:

- Experimenting with additional relevant academic and learning-related features.
- Exploring other regression algorithms.
- Improving model performance through more representative data and feature engineering.
- Evaluating fairness across different student groups.
- Adding visual insights and prediction history to the application.
- Deploying the application online for public access.

## 14. Conclusion

The Student Performance Predictor demonstrates the end-to-end process of developing and deploying a machine learning regression application.

Starting from exploratory data analysis and preprocessing, the project progresses through model training, evaluation, model selection, and integration into a Streamlit web application.

Linear Regression was selected as the final model based on its comparative performance against the other evaluated models.

The project also highlights an important aspect of machine learning: a working prediction application does not necessarily imply highly accurate predictions. Model performance, limitations, and responsible interpretation are equally important.

---

Developed using Python, Scikit-learn, and Streamlit.