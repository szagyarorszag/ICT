# ICT Project

## Structure
- data/ - Raw and processed datasets
- models/ - Trained MindSpore models and prediction scripts
- notebooks/ - Preprocessing and training notebooks

## Models
1. Model 1A: Sleep Quality Scorer (Regression)
2. Model 1B: Sleep Stage Classifier (Classification)
3. Model 2A: Lifestyle Classifier (Classification)
4. Model 2B: Activity Predictor (Regression)
5. Model 2C: Health Risk Scorer (Regression)

## Usage
Run predictions: `python models/main.py`






# Advanced INFO

# Model Prediction System

This directory contains all trained models and prediction scripts.

## Files

- `model_1A_sleep_quality_scorer.ckpt` - Sleep Quality Scorer (Regression)
- `model_1B_sleep_stage_classifier.ckpt` - Sleep Stage Classifier (Classification)
- `model_2A_lifestyle_classifier.ckpt` - Lifestyle Classifier (Classification)
- `model_2B_activity_predictor.ckpt` - Activity Predictor (Regression)
- `model_2C_health_risk_scorer.ckpt` - Health Risk Scorer (Regression)
- `*_metadata.json` - Model configuration and metrics
- `main.py` - Main prediction script
- `feature_means.py` - Helper to view feature statistics

## Quick Start

### 1. View Feature Statistics

```bash
cd /home/bakit/ICT/models
python feature_means.py
```

This shows mean values and ranges for all features. Use this as reference!

### 2. Make Predictions

```bash
python main.py
```

This runs example predictions for all 5 models.

### 3. Custom Predictions

Edit `main.py` and modify the input dictionaries:

```python
sleep_input = {
    'time_in_bed_hours_scaled': 0.5,  # Above average
    'sleep_duration_hours_scaled': None,  # Will use mean
    'heart_rate_scaled': -0.2,  # Below average (good)
    # ... more features
}
```

## Feature Input Guide

### Sleep Features (Models 1A & 1B)

All **scaled features** are z-score normalized:
- `0.0` = average
- `1.0` = 1 std deviation above average
- `-1.0` = 1 std deviation below average

**Time Features:**
- `time_in_bed_hours_scaled` - Total time in bed (hours, scaled)
- `sleep_duration_hours_scaled` - Actual sleep duration (hours, scaled)
- `time_asleep_hours_scaled` - Time spent sleeping (hours, scaled)
- `time_before_sleep_minutes_scaled` - Minutes to fall asleep (scaled)

**Quality Features:**
- `sleep_efficiency_scaled` - Sleep efficiency percentage (scaled)
- `sleep_regularity_scaled` - Sleep regularity 0-100% (scaled)
- `movements_per_hour_scaled` - Restlessness (scaled)
- `snore_time_scaled` - Time spent snoring in seconds (scaled)
- `restlessness_score_scaled` - Overall restlessness (scaled)
- `sleep_debt_scaled` - Hours of sleep debt (scaled)

**Physiological:**
- `heart_rate_scaled` - Heart rate in bpm (scaled)

**Temporal:**
- `day_of_week` - 0=Monday, 6=Sunday
- `month` - 1-12
- `hour_started` - 0-23 (hour when sleep started)

**Mood & Notes:**
- `wake_up_mood` - -1=bad, 0=neutral, 1=good, -999=no data
- `note_coffee` - Had coffee? 0 or 1
- `note_tea` - Had tea? 0 or 1
- `note_workout` - Worked out? 0 or 1
- `note_stress` - Stressful day? 0 or 1
- `note_ate_late` - Ate late? 0 or 1

**Binary:**
- `is_weekend` - 0 or 1
- `is_late_start` - Started after 11 PM? 0 or 1
- `is_early_start` - Started before 9 PM? 0 or 1
- `did_snore` - Snored? 0 or 1
- `lifestyle_factor_count_scaled` - Count of lifestyle factors (scaled)

### Lifestyle Features (Models 2A, 2B, 2C)

**Physical Metrics (all scaled):**
- `Age_scaled` - Age in years
- `Weight (kg)_scaled` - Weight in kilograms
- `Height (m)_scaled` - Height in meters
- `BMI_scaled` - Body Mass Index
- `Fat_Percentage_scaled` - Body fat percentage
- `lean_body_mass_scaled` - Lean mass in kg
- `fat_mass_scaled` - Fat mass in kg

**Heart Rate Metrics (all scaled):**
- `Max_BPM_scaled` - Maximum heart rate (bpm)
- `Avg_BPM_scaled` - Average heart rate (bpm)
- `Resting_BPM_scaled` - Resting heart rate (bpm)
- `heart_rate_reserve_scaled` - Max - Resting BPM

**Workout Metrics (all scaled except intensity):**
- `Session_Duration (hours)_scaled` - Workout duration
- `Calories_Burned_scaled` - Calories per session
- `Workout_Frequency (days/week)_scaled` - Days per week
- `weekly_activity_load_scaled` - Frequency × duration
- `calories_per_hour_scaled` - Burn rate
- `training_intensity_scaled` - Training intensity %
- `workout_intensity` - 1=Yoga, 2=Cardio/Strength, 3=HIIT

**Nutrition Metrics (all scaled):**
- `Carbs_scaled` - Carbohydrates in grams
- `Proteins_scaled` - Protein in grams
- `Fats_scaled` - Fats in grams
- `Calories_scaled` - Total calories consumed
- `Water_Intake (liters)_scaled` - Water intake
- `protein_per_kg_scaled` - Protein per kg body weight
- `water_per_kg_scaled` - Water per kg body weight
- `caloric_balance_scaled` - Calories in - calories out

**Categorical:**
- `Experience_Level` - 1=Beginner, 2=Intermediate, 3=Advanced
- `Daily meals frequency` - Number of meals (1-5)
- `Physical exercise` - 0=No, 1=Yes

## Model Outputs

### Model 1A: Sleep Quality Scorer
- **Output**: Float (0-100)
- **Interpretation**: Higher = better sleep quality

### Model 1B: Sleep Stage Classifier
- **Output**: String (deep/light/rem/restless)
- **Interpretation**: Predicted sleep stage

### Model 2A: Lifestyle Classifier
- **Output**: String (sedentary/active/athletic)
- **Interpretation**: Lifestyle category

### Model 2B: Activity Predictor
- **Output**: Float (calories)
- **Interpretation**: Predicted next day calories burned

### Model 2C: Health Risk Scorer
- **Output**: Float (0-100)
- **Interpretation**: Health risk score (higher = more risk)

## Important Notes

1. **Missing Values**: Set any feature to `None` to use the training mean
2. **Scaled Features**: Use values typically between -3.0 and 3.0
3. **Binary Features**: Use only 0 or 1
4. **Categorical Features**: Use specified integer ranges

## Example Usage

```python
from main import predict_sleep_quality, predict_lifestyle

# Minimal input (other features will use means)
sleep_data = {
    'sleep_duration_hours_scaled': 0.5,  # Good sleep duration
    'heart_rate_scaled': -0.3,  # Low heart rate (good)
}

score = predict_sleep_quality(sleep_data)
print(f"Sleep Quality: {score:.1f}/100")
```

## Troubleshooting

**Issue**: Model not found
- **Solution**: Make sure you're in the `/models/` directory

**Issue**: Feature names not recognized
- **Solution**: Check feature names match exactly (case-sensitive, including spaces)

**Issue**: Unexpected predictions
- **Solution**: Run `python feature_means.py` to verify your input values are reasonable

## Support

For questions or issues, refer to:
- Training notebooks in `/notebooks/`
- Preprocessing summary in `/PREPROCESSING_SUMMARY.md`
- Model metadata JSON files

Model	Output Type	Range	Higher 
1A: Sleep Quality	Float	0-100	Better sleep
1B: Sleep Stage	Category	4 classes	N/A (categorical)
2A: Lifestyle	Category	3 classes	N/A (categorical)
2B: Next Day Activity	Float	Calories	More active
2C: Health Risk	Float	0-100	Worse health
