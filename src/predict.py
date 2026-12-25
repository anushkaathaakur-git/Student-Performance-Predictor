
import joblib
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the saved model
MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"
model = joblib.load(MODEL_PATH)


def predict_student_performance(
    gender,
    race_ethnicity,
    parental_level_of_education,
    lunch,
    test_preparation_course
):
    # Create input DataFrame
    input_data = pd.DataFrame({
        "gender": [gender],
        "race/ethnicity": [race_ethnicity],
        "parental level of education": [parental_level_of_education],
        "lunch": [lunch],
        "test preparation course": [test_preparation_course]
    })

    # Generate prediction
    prediction = model.predict(input_data)

    return round(float(prediction[0]), 2)
