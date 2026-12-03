"""Create the deterministic, synthetic CSV used by Health Lens's sample button."""
import csv
import random
from pathlib import Path


SEED = 20261203
ROWS = 180
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "health_lens_test_dataset.csv"


def bounded(value, low, high):
    return max(low, min(high, value))


def main():
    rng = random.Random(SEED)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "record_id", "age_years", "sex", "bmi_kg_m2",
        "heart_rate_bpm", "systolic_bp_mmhg", "diastolic_bp_mmhg",
        "sleep_hours", "daily_steps", "activity_level", "smoking_status",
        "stress_score_1_10", "fasting_glucose_mg_dl", "total_cholesterol_mg_dl",
        "family_history_diabetes", "self_reported_hypertension", "medication_status",
    ]
    rows = []
    for i in range(ROWS):
        age = rng.randint(18, 79)
        sex = rng.choice(["Female", "Male", "Non-binary"])
        activity = rng.choices(["Low", "Moderate", "High"], weights=[0.34, 0.43, 0.23])[0]
        activity_shift = {"Low": 0, "Moderate": 1, "High": 2}[activity]
        smoking = rng.choices(["Never", "Former", "Current"], weights=[0.67, 0.20, 0.13])[0]
        family_history = rng.choices(["No", "Yes"], weights=[0.72, 0.28])[0]
        bmi = bounded(rng.gauss(25.5 + 0.025 * (age - 40) - 0.65 * activity_shift, 4.2), 17.2, 39.5)
        stress = int(round(bounded(rng.gauss(5.6 - 0.55 * activity_shift, 2.0), 1, 10)))
        sleep = round(bounded(rng.gauss(7.05 - 0.13 * (stress - 5) + 0.12 * activity_shift, 0.85), 4.2, 9.4), 1)
        steps = int(round(bounded(rng.gauss({"Low": 3900, "Moderate": 7400, "High": 11200}[activity], 1900), 900, 17000) / 100) * 100)
        resting_hr = int(round(bounded(rng.gauss(78 - 2.5 * activity_shift + 0.12 * stress, 9), 52, 112)))
        systolic = int(round(bounded(rng.gauss(108 + 0.42 * age + 0.52 * (bmi - 25), 11), 88, 174)))
        diastolic = int(round(bounded(rng.gauss(67 + 0.16 * age + 0.30 * (bmi - 25), 8), 48, 108)))
        glucose = int(round(bounded(rng.gauss(91 + 0.55 * max(0, bmi - 25) + 0.20 * (age - 40)
                                               + (7 if family_history == "Yes" else 0), 12), 68, 176)))
        cholesterol = int(round(bounded(rng.gauss(182 + 0.60 * (age - 40) + 1.1 * (bmi - 25), 24), 122, 292)))
        reported_history_chance = bounded(0.08 + max(0, systolic - 125) * 0.012
                                          + max(0, age - 45) * 0.002, 0.05, 0.65)
        hypertension = "Yes" if rng.random() < reported_history_chance else "No"
        medication_chance = 0.62 if hypertension == "Yes" else 0.06
        medication = "Yes" if rng.random() < medication_chance else "No"
        rows.append({
            "record_id": f"HL{i + 1:03d}", "age_years": age, "sex": sex,
            "bmi_kg_m2": round(bmi, 1), "heart_rate_bpm": resting_hr,
            "systolic_bp_mmhg": systolic, "diastolic_bp_mmhg": diastolic,
            "sleep_hours": sleep, "daily_steps": steps, "activity_level": activity,
            "smoking_status": smoking, "stress_score_1_10": stress,
            "fasting_glucose_mg_dl": glucose, "total_cholesterol_mg_dl": cholesterol,
            "family_history_diabetes": family_history,
            "self_reported_hypertension": hypertension, "medication_status": medication,
        })

    # Missingness is intentional so the app can demonstrate complete-case handling.
    for index in (8, 21, 37, 54, 73, 91, 109, 126, 147, 166):
        rows[index]["sleep_hours"] = ""
    for index in (17, 64, 118, 159):
        rows[index]["fasting_glucose_mg_dl"] = ""
    for index in (32, 99, 142):
        rows[index]["total_cholesterol_mg_dl"] = ""

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic records and {len(columns)} columns to {OUTPUT}")


if __name__ == "__main__":
    main()
