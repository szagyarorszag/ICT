import sys
import os
sys.path.append(os.path.dirname(__file__))

from main import (
    predict_sleep_quality,
    predict_sleep_stage,
    predict_lifestyle,
    predict_next_day_activity,
    predict_health_risk
)

sleep_input = {
    'time_in_bed_hours_scaled': None,
    'sleep_duration_hours_scaled': None,
    'time_asleep_hours_scaled': None,
    'time_before_sleep_minutes_scaled': None,
    'sleep_efficiency_scaled': None,
    'sleep_regularity_scaled': None,
    'movements_per_hour_scaled': None,
    'snore_time_scaled': None,
    'restlessness_score_scaled': None,
    'sleep_debt_scaled': None,
    'lifestyle_factor_count_scaled': None,
    'heart_rate_scaled': None,
    'day_of_week': 3,
    'month': 6,
    'hour_started': 22,
    'wake_up_mood': 1,
    'note_coffee': 0,
    'note_tea': 0,
    'note_workout': 1,
    'note_stress': 0,
    'note_ate_late': 0,
    'is_weekend': 0,
    'is_late_start': 0,
    'is_early_start': 1,
    'did_snore': 0,
}

sleep_quality = predict_sleep_quality(sleep_input)
sleep_stage = predict_sleep_stage(sleep_input)

print(f"Sleep Quality: {sleep_quality:.1f}/100")
print(f"Sleep Stage: {sleep_stage}")

lifestyle_input = {
    'Age_scaled': None,
    'Weight (kg)_scaled': None,
    'Height (m)_scaled': None,
    'BMI_scaled': None,
    'Fat_Percentage_scaled': None,
    'lean_body_mass_scaled': None,
    'fat_mass_scaled': None,
    'Max_BPM_scaled': None,
    'Avg_BPM_scaled': None,
    'Resting_BPM_scaled': None,
    'heart_rate_reserve_scaled': None,
    'Session_Duration (hours)_scaled': None,
    'Calories_Burned_scaled': None,
    'Workout_Frequency (days/week)_scaled': None,
    'workout_intensity': 2,
    'training_intensity_scaled': None,
    'calories_per_hour_scaled': None,
    'weekly_activity_load_scaled': None,
    'Carbs_scaled': None,
    'Proteins_scaled': None,
    'Fats_scaled': None,
    'Calories_scaled': None,
    'Water_Intake (liters)_scaled': None,
    'protein_per_kg_scaled': None,
    'water_per_kg_scaled': None,
    'caloric_balance_scaled': None,
    'Experience_Level': 2,
    'Daily meals frequency': 3,
    'Physical exercise': 1,
}

lifestyle_category = predict_lifestyle(lifestyle_input)
next_day_calories = predict_next_day_activity(lifestyle_input)
health_risk = predict_health_risk(lifestyle_input)

print(f"Lifestyle: {lifestyle_category}")
print(f"Next Day Calories: {next_day_calories:.1f}")
print(f"Health Risk: {health_risk:.1f}/100")
