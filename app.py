
import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "Attendance",
    "Study_hrs",
    "Previous_marks",
    "assignment_score",
    "Sleep_hrs",
    "Revision_hrs",
    "Class_participation",
]

CATEGORICAL_FEATURES = [
    "Internet_access",
    "Extracurricular",
    "Stress_level",
]

TARGET_COLUMN = "Final_marks_advanced"

# Page Configuration: Dashboard setting
st.set_page_config(
    page_title = "Student Performance AI",
    page_icon = "🎓",
    layout = "wide"
)


def train_model_from_csv(data_path: Path) -> Pipeline:
    df = pd.read_csv(data_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    x_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestRegressor(random_state=42)),
    ])
    pipeline.fit(x_train, y_train)
    return pipeline


# Load trained model, or rebuild cleanly from CSV if sklearn versions differ
@st.cache_resource
def load_model():
    app_dir = Path(__file__).parent
    model_path = app_dir / "student_performance_model_v2.pkl"
    data_path = app_dir / "advance_student_performance.csv"

    if model_path.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                return joblib.load(model_path)
        except (
            InconsistentVersionWarning,
            TypeError,
            ValueError,
            AttributeError,
            ModuleNotFoundError,
            EOFError,
        ):
            pass

    if data_path.exists():
        return train_model_from_csv(data_path)

    raise FileNotFoundError(
        "Neither a compatible student_performance_model_v2.pkl nor "
        "advance_student_performance.csv was found."
    )


model = load_model()

#Dashboard heading
st.title("🎓 Student Performance Analytics")
st.subheader("AI-Based Student Performance Prediction")

st.write("Analyze student information and estimate academic performance using a trained ml model")

st.info("Educational demonstration project using a synthetic dataset. Predictions are estimates, not guaranteed academic outcomes.")

st.divider()

# Student input form
st.header("Enter Student Information")

with st.form("student_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        attendance = st.number_input(
            "Attendance (%)", 0, 100, 85
        )

        study_hours = st.number_input(
            "Study Hours per Day", 0, 24, 4
        )

        previous_marks = st.number_input(
            "Previous Marks", 0, 100, 70
        )

        assignment_score = st.number_input(
            "Assignment Score", 0, 100, 80
        )

        sleep_hours = st.number_input(
            "Sleep Hours", 0, 24, 7
        )

    with col2:
      revision_hours = st.number_input(
          "Revision Hours per Week", 0, 24, 2
          )

      participation = st.number_input(
          "Class Participation", 0, 10, 8
          )

      internet_access = st.selectbox(
          "Internet Access",
          ["Yes", "No"]
      )

      extracurricular = st.selectbox(
          "Extracurricular Activity",
          ["Yes", "No"]
      )

      stress_level = st.selectbox(
          "Stress Level",
          ["Low", "Medium", "High"]
      )

    submitted = st.form_submit_button("Predict Student Performance")

# Prediction (outside st.form so st.download_button works)
if submitted:
    new_student = pd.DataFrame([{
        "Attendance": attendance,
        "Study_hrs": study_hours,
        "Previous_marks": previous_marks,
        "assignment_score": assignment_score,
        "Sleep_hrs": sleep_hours,
        "Revision_hrs": revision_hours,
        "Class_participation": participation,
        "Internet_access": internet_access,
        "Extracurricular": extracurricular,
        "Stress_level": stress_level
    }])

    prediction = float(model.predict(new_student)[0])

    st.divider()
    st.header("Prediction Results")

    st.metric("Estimated Final Marks", f"{prediction:.2f}")

    # Illustrative rule-based category
    if prediction >= 85:
        category = "Excellent"
    elif prediction >= 70:
        category = "Good"
    elif prediction >= 50:
        category = "Average"
    else:
        category = "Needs Improvement"

    st.success(f"Illustrative Performance Category: {category}")

    st.caption(
        "This category is based on example thresholds, "
        "not a separately trained classification model."
    )

    # Rule based recommendations
    suggestions = []

    if attendance < 75:
        suggestions.append("Improve attendance.")

    if study_hours < 2:
        suggestions.append("Increase daily study time.")

    if revision_hours < 1:
        suggestions.append("Practice regular revision.")

    if stress_level == "High":
        suggestions.append("Consider appropriate stress support.")

    if sleep_hours < 6:
        suggestions.append("Improve sleep routine.")

    st.subheader("Student Recommendations")

    if suggestions:
        for suggestion in suggestions:
            st.warning(suggestion)
    else:
        st.success("Maintain your current study routine.")

    # Input summary
    st.subheader("Student Information Summary")
    st.dataframe(new_student, width="stretch")

    # Download report
    report = new_student.copy()
    report["Predicted_Final_Marks"] = prediction
    report["Illustrative_Category"] = category
    report["Suggestions"] = ", ".join(suggestions)

    st.download_button(
        label="Download Student Report",
        data=report.to_csv(index=False),
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Student Performance Analytics | Machine Learning Project"
)
