import pandas as pd
import numpy as np

sleep_df = pd.read_csv('processed/sleep_processed.csv')
lifestyle_df = pd.read_csv('processed/lifestyle_processed.csv')

print("SLEEP FEATURES")

sleep_features = [
    'time_in_bed_hours_scaled', 'sleep_duration_hours_scaled', 'heart_rate_scaled',
    'sleep_regularity_scaled', 'time_asleep_hours_scaled', 'time_before_sleep_minutes_scaled',
    'movements_per_hour_scaled', 'snore_time_scaled', 'sleep_efficiency_scaled',
    'lifestyle_factor_count_scaled', 'sleep_debt_scaled', 'restlessness_score_scaled',
    'day_of_week', 'month', 'hour_started', 'wake_up_mood',
    'note_coffee', 'note_tea', 'note_workout', 'note_stress', 'note_ate_late',
    'is_weekend', 'is_late_start', 'is_early_start', 'did_snore'
]

for feat in sleep_features:
    if feat in sleep_df.columns:
        mean_val = sleep_df[feat].mean()
        std_val = sleep_df[feat].std()
        print(f"{feat:40s} | Mean: {mean_val:8.3f} | Std: {std_val:8.3f}")

print("\nLIFESTYLE FEATURES")

lifestyle_features = [
    'Age_scaled', 'Weight (kg)_scaled', 'Height (m)_scaled', 'BMI_scaled',
    'Fat_Percentage_scaled', 'lean_body_mass_scaled', 'fat_mass_scaled',
    'Max_BPM_scaled', 'Avg_BPM_scaled', 'Resting_BPM_scaled',
    'Session_Duration (hours)_scaled', 'Calories_Burned_scaled',
    'Workout_Frequency (days/week)_scaled', 'workout_intensity',
    'Carbs_scaled', 'Proteins_scaled', 'Fats_scaled', 'Calories_scaled',
    'Water_Intake (liters)_scaled', 'protein_per_kg_scaled',
    'heart_rate_reserve_scaled', 'training_intensity_scaled',
    'calories_per_hour_scaled', 'water_per_kg_scaled',
    'caloric_balance_scaled', 'weekly_activity_load_scaled',
    'Experience_Level', 'Daily meals frequency', 'Physical exercise'
]

for feat in lifestyle_features:
    if feat in lifestyle_df.columns:
        mean_val = lifestyle_df[feat].mean()
        std_val = lifestyle_df[feat].std()
        print(f"{feat:45s} | Mean: {mean_val:8.3f} | Std: {std_val:8.3f}")

print("\nORIGINAL VALUE RANGES")
print("Sleep Metrics:")

original_sleep = {
    'time_in_bed_hours': 'time_in_bed_hours',
    'sleep_duration_hours': 'sleep_duration_hours',
    'heart_rate': 'heart_rate',
    'sleep_regularity': 'sleep_regularity',
    'time_asleep_hours': 'time_asleep_hours',
    'movements_per_hour': 'movements_per_hour',
    'sleep_efficiency': 'sleep_efficiency'
}

for display_name, col_name in original_sleep.items():
    if col_name in sleep_df.columns:
        mean_val = sleep_df[col_name].mean()
        min_val = sleep_df[col_name].min()
        max_val = sleep_df[col_name].max()
        print(f"{display_name:30s} | Range: [{min_val:7.2f}, {max_val:7.2f}] | Mean: {mean_val:7.2f}")

print("\nLifestyle Metrics:")

original_lifestyle = {
    'Age (years)': 'Age',
    'Weight (kg)': 'Weight (kg)',
    'Height (m)': 'Height (m)',
    'BMI': 'BMI',
    'Fat Percentage (%)': 'Fat_Percentage',
    'Max BPM': 'Max_BPM',
    'Avg BPM': 'Avg_BPM',
    'Resting BPM': 'Resting_BPM',
    'Session Duration (hours)': 'Session_Duration (hours)',
    'Calories Burned': 'Calories_Burned',
    'Workout Frequency (days/week)': 'Workout_Frequency (days/week)',
    'Water Intake (liters)': 'Water_Intake (liters)'
}

for display_name, col_name in original_lifestyle.items():
    if col_name in lifestyle_df.columns:
        mean_val = lifestyle_df[col_name].mean()
        min_val = lifestyle_df[col_name].min()
        max_val = lifestyle_df[col_name].max()
        print(f"{display_name:35s} | Range: [{min_val:7.2f}, {max_val:7.2f}] | Mean: {mean_val:7.2f}")
