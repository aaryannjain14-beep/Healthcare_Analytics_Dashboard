"""
data_generator.py
------------------
Generates a synthetic (fake) healthcare dataset so the dashboard works
immediately without needing a real hospital database.

Includes:
  - Patient demographics
  - Diagnoses / departments
  - Treatment cost & outcome
  - Length of stay
  - Free-text patient feedback (used later for TextBlob sentiment analysis)
"""

import numpy as np
import pandas as pd


def generate_healthcare_data(n_records: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic healthcare dataset with n_records rows."""
    rng = np.random.default_rng(seed)

    departments = [
        "Cardiology", "Orthopedics", "Neurology", "Pediatrics",
        "Oncology", "General Medicine", "Emergency", "Dermatology"
    ]
    diagnoses = {
        "Cardiology": ["Hypertension", "Arrhythmia", "Coronary Artery Disease"],
        "Orthopedics": ["Fracture", "Arthritis", "Sports Injury"],
        "Neurology": ["Migraine", "Epilepsy", "Stroke"],
        "Pediatrics": ["Flu", "Asthma", "Chickenpox"],
        "Oncology": ["Breast Cancer", "Lung Cancer", "Leukemia"],
        "General Medicine": ["Diabetes", "Common Cold", "Anemia"],
        "Emergency": ["Trauma", "Poisoning", "Cardiac Arrest"],
        "Dermatology": ["Eczema", "Psoriasis", "Acne"],
    }
    genders = ["Male", "Female", "Other"]
    outcomes = ["Recovered", "Improved", "Stable", "Referred", "Deceased"]
    outcome_weights = [0.45, 0.25, 0.18, 0.10, 0.02]
    insurance_types = ["Private", "Government", "Self-Pay", "Corporate"]

    positive_feedback = [
        "The doctors were amazing and very caring throughout my treatment.",
        "Excellent service, the nursing staff was extremely attentive.",
        "I had a wonderful experience, the facility was clean and modern.",
        "Great communication from the medical team, I felt well informed.",
        "The treatment was effective and the staff was very supportive.",
        "Outstanding care, I would highly recommend this hospital.",
        "Very professional and friendly staff, quick recovery process.",
        "The doctor explained everything clearly and put me at ease.",
    ]
    neutral_feedback = [
        "The treatment was okay, nothing exceptional but got the job done.",
        "Average experience, waiting time was a bit long.",
        "The hospital was fine, standard service as expected.",
        "It was an ordinary visit, no complaints but nothing special either.",
        "Service was acceptable, could be improved in some areas.",
    ]
    negative_feedback = [
        "The waiting time was too long and staff seemed disorganized.",
        "I was disappointed with the lack of communication from doctors.",
        "The facility was not clean and the service was slow.",
        "Poor experience overall, I would not recommend this hospital.",
        "The billing process was confusing and staff were unhelpful.",
        "I had to wait for hours despite having an appointment.",
        "The room was noisy and uncomfortable during my stay.",
    ]

    records = []
    start_date = pd.Timestamp("2024-01-01")

    for i in range(n_records):
        dept = rng.choice(departments)
        diagnosis = rng.choice(diagnoses[dept])
        gender = rng.choice(genders, p=[0.48, 0.48, 0.04])
        age = int(rng.normal(45, 20))
        age = max(1, min(age, 95))
        outcome = rng.choice(outcomes, p=outcome_weights)
        los = max(1, int(rng.exponential(4)))  # length of stay in days
        cost = round(max(200, rng.normal(3500, 1800)) + los * 150, 2)
        admit_date = start_date + pd.Timedelta(days=int(rng.integers(0, 545)))
        insurance = rng.choice(insurance_types, p=[0.4, 0.3, 0.2, 0.1])
        satisfaction_bucket = rng.choice(
            ["positive", "neutral", "negative"], p=[0.55, 0.25, 0.20]
        )
        if satisfaction_bucket == "positive":
            feedback = rng.choice(positive_feedback)
        elif satisfaction_bucket == "neutral":
            feedback = rng.choice(neutral_feedback)
        else:
            feedback = rng.choice(negative_feedback)

        records.append({
            "patient_id": f"P{1000 + i}",
            "age": age,
            "gender": gender,
            "department": dept,
            "diagnosis": diagnosis,
            "admit_date": admit_date,
            "length_of_stay": los,
            "treatment_cost": cost,
            "outcome": outcome,
            "insurance_type": insurance,
            "feedback": feedback,
        })

    df = pd.DataFrame(records)
    df["admit_month"] = df["admit_date"].dt.to_period("M").astype(str)
    return df


if __name__ == "__main__":
    # Allows generating a static CSV file for inspection/reuse:
    # python utils/data_generator.py
    df = generate_healthcare_data()
    df.to_csv("../data/sample_healthcare_data.csv", index=False)
    print("Sample data written to data/sample_healthcare_data.csv")
