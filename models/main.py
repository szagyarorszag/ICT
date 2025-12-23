import numpy as np
import pandas as pd
import json
from pathlib import Path

import mindspore
from mindspore import nn, Tensor, context, load_checkpoint, load_param_into_net

context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")

sleep_df = pd.read_csv('processed/sleep_processed.csv')
lifestyle_df = pd.read_csv('data/processed/lifestyle_processed.csv')

class SleepQualityNet(nn.Cell):
    def __init__(self, input_dim):
        super(SleepQualityNet, self).__init__()
        self.fc1 = nn.Dense(input_dim, 128)
        self.fc2 = nn.Dense(128, 64)
        self.fc3 = nn.Dense(64, 32)
        self.fc4 = nn.Dense(32, 1)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(keep_prob=0.7)
        self.dropout2 = nn.Dropout(keep_prob=0.7)
        self.dropout3 = nn.Dropout(keep_prob=0.8)
    
    def construct(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.relu(self.fc3(x))
        x = self.dropout3(x)
        return self.fc4(x)

class SleepStageClassifier(nn.Cell):
    def __init__(self, input_dim, num_classes):
        super(SleepStageClassifier, self).__init__()
        self.fc1 = nn.Dense(input_dim, 128)
        self.fc2 = nn.Dense(128, 64)
        self.fc3 = nn.Dense(64, 32)
        self.fc4 = nn.Dense(32, num_classes)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(keep_prob=0.7)
        self.dropout2 = nn.Dropout(keep_prob=0.7)
        self.dropout3 = nn.Dropout(keep_prob=0.8)
    
    def construct(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.relu(self.fc3(x))
        x = self.dropout3(x)
        return self.fc4(x)

class LifestyleClassifier(nn.Cell):
    def __init__(self, input_dim, num_classes):
        super(LifestyleClassifier, self).__init__()
        self.fc1 = nn.Dense(input_dim, 128)
        self.fc2 = nn.Dense(128, 64)
        self.fc3 = nn.Dense(64, 32)
        self.fc4 = nn.Dense(32, num_classes)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(keep_prob=0.7)
        self.dropout2 = nn.Dropout(keep_prob=0.7)
        self.dropout3 = nn.Dropout(keep_prob=0.8)
    
    def construct(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.relu(self.fc3(x))
        x = self.dropout3(x)
        return self.fc4(x)

class ActivityPredictor(nn.Cell):
    def __init__(self, input_dim):
        super(ActivityPredictor, self).__init__()
        self.fc1 = nn.Dense(input_dim, 128)
        self.fc2 = nn.Dense(128, 64)
        self.fc3 = nn.Dense(64, 32)
        self.fc4 = nn.Dense(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(keep_prob=0.7)
    
    def construct(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        return self.fc4(x)

class HealthRiskScorer(nn.Cell):
    def __init__(self, input_dim):
        super(HealthRiskScorer, self).__init__()
        self.fc1 = nn.Dense(input_dim, 128)
        self.fc2 = nn.Dense(128, 64)
        self.fc3 = nn.Dense(64, 32)
        self.fc4 = nn.Dense(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(keep_prob=0.7)
    
    def construct(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        return self.fc4(x)

with open('model_1A_metadata.json', 'r') as f:
    meta_1a = json.load(f)
with open('model_1B_metadata.json', 'r') as f:
    meta_1b = json.load(f)
with open('model_2A_metadata.json', 'r') as f:
    meta_2a = json.load(f)
with open('model_2B_metadata.json', 'r') as f:
    meta_2b = json.load(f)
with open('model_2C_metadata.json', 'r') as f:
    meta_2c = json.load(f)

model_1a = SleepQualityNet(meta_1a['input_dim'])
model_1b = SleepStageClassifier(meta_1b['input_dim'], meta_1b['output_dim'])
model_2a = LifestyleClassifier(meta_2a['input_dim'], meta_2a['output_dim'])
model_2b = ActivityPredictor(meta_2b['input_dim'])
model_2c = HealthRiskScorer(meta_2c['input_dim'])

param_dict_1a = load_checkpoint('model_1A_sleep_quality_scorer.ckpt')
param_dict_1b = load_checkpoint('model_1B_sleep_stage_classifier.ckpt')
param_dict_2a = load_checkpoint('model_2A_lifestyle_classifier.ckpt')
param_dict_2b = load_checkpoint('model_2B_activity_predictor.ckpt')
param_dict_2c = load_checkpoint('model_2C_health_risk_scorer.ckpt')

load_param_into_net(model_1a, param_dict_1a)
load_param_into_net(model_1b, param_dict_1b)
load_param_into_net(model_2a, param_dict_2a)
load_param_into_net(model_2b, param_dict_2b)
load_param_into_net(model_2c, param_dict_2c)

model_1a.set_train(False)
model_1b.set_train(False)
model_2a.set_train(False)
model_2b.set_train(False)
model_2c.set_train(False)

def predict_sleep_quality(sleep_features):
    feature_names = [
        'time_in_bed_hours_scaled', 'sleep_duration_hours_scaled', 'heart_rate_scaled',
        'sleep_regularity_scaled', 'time_asleep_hours_scaled', 'time_before_sleep_minutes_scaled',
        'movements_per_hour_scaled', 'snore_time_scaled', 'sleep_efficiency_scaled',
        'lifestyle_factor_count_scaled', 'sleep_debt_scaled', 'restlessness_score_scaled',
        'day_of_week', 'month', 'hour_started', 'wake_up_mood',
        'note_coffee', 'note_tea', 'note_workout', 'note_stress', 'note_ate_late',
        'is_weekend', 'is_late_start', 'is_early_start', 'did_snore'
    ]
    
    features = []
    for feat in feature_names:
        if feat in sleep_features and sleep_features[feat] is not None:
            features.append(sleep_features[feat])
        else:
            if feat in sleep_df.columns:
                features.append(sleep_df[feat].mean())
            else:
                features.append(0.0)
    
    X = Tensor(np.array([features], dtype=np.float32))
    pred = model_1a(X).asnumpy()[0][0]
    
    return float(pred)

def predict_sleep_stage(sleep_features):
    feature_names = [
        'time_in_bed_hours_scaled', 'sleep_duration_hours_scaled', 'heart_rate_scaled',
        'sleep_regularity_scaled', 'time_asleep_hours_scaled', 'time_before_sleep_minutes_scaled',
        'movements_per_hour_scaled', 'snore_time_scaled', 'sleep_efficiency_scaled',
        'lifestyle_factor_count_scaled', 'sleep_debt_scaled', 'restlessness_score_scaled',
        'day_of_week', 'month', 'hour_started', 'wake_up_mood',
        'note_coffee', 'note_tea', 'note_workout', 'note_stress', 'note_ate_late',
        'is_weekend', 'is_late_start', 'is_early_start', 'did_snore'
    ]
    
    features = []
    for feat in feature_names:
        if feat in sleep_features and sleep_features[feat] is not None:
            features.append(sleep_features[feat])
        else:
            if feat in sleep_df.columns:
                features.append(sleep_df[feat].mean())
            else:
                features.append(0.0)
    
    X = Tensor(np.array([features], dtype=np.float32))
    logits = model_1b(X)
    pred_class = int(logits.argmax(axis=1).asnumpy()[0])
    
    stages = meta_1b['classes']
    return stages[pred_class]

def predict_lifestyle(lifestyle_features):
    feature_names = [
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
    
    features = []
    for feat in feature_names:
        if feat in lifestyle_features and lifestyle_features[feat] is not None:
            features.append(lifestyle_features[feat])
        else:
            if feat in lifestyle_df.columns:
                features.append(lifestyle_df[feat].mean())
            else:
                features.append(0.0)
    
    X = Tensor(np.array([features], dtype=np.float32))
    logits = model_2a(X)
    pred_class = int(logits.argmax(axis=1).asnumpy()[0])
    
    categories = meta_2a['classes']
    return categories[pred_class]

def predict_next_day_activity(lifestyle_features):
    feature_names = [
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
    
    features = []
    for feat in feature_names:
        if feat in lifestyle_features and lifestyle_features[feat] is not None:
            features.append(lifestyle_features[feat])
        else:
            if feat in lifestyle_df.columns:
                features.append(lifestyle_df[feat].mean())
            else:
                features.append(0.0)
    
    X = Tensor(np.array([features], dtype=np.float32))
    pred = model_2b(X).asnumpy()[0][0]
    
    return float(pred)

def predict_health_risk(lifestyle_features):
    feature_names = [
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
    
    features = []
    for feat in feature_names:
        if feat in lifestyle_features and lifestyle_features[feat] is not None:
            features.append(lifestyle_features[feat])
        else:
            if feat in lifestyle_df.columns:
                features.append(lifestyle_df[feat].mean())
            else:
                features.append(0.0)
    
    X = Tensor(np.array([features], dtype=np.float32))
    pred = model_2c(X).asnumpy()[0][0]
    
    return float(pred)

if __name__ == "__main__":
    sleep_input = {
        'time_in_bed_hours_scaled': 0.5,
        'sleep_duration_hours_scaled': 0.3,
        'heart_rate_scaled': -0.2,
        'sleep_regularity_scaled': 0.8,
        'time_asleep_hours_scaled': 0.4,
        'time_before_sleep_minutes_scaled': -0.1,
        'movements_per_hour_scaled': -0.5,
        'snore_time_scaled': 0.0,
        'sleep_efficiency_scaled': 0.6,
        'lifestyle_factor_count_scaled': 0.0,
        'sleep_debt_scaled': -0.3,
        'restlessness_score_scaled': -0.4,
        'day_of_week': 2,
        'month': 6,
        'hour_started': 22,
        'wake_up_mood': 1,
        'note_coffee': 0,
        'note_tea': 1,
        'note_workout': 1,
        'note_stress': 0,
        'note_ate_late': 0,
        'is_weekend': 0,
        'is_late_start': 0,
        'is_early_start': 1,
        'did_snore': 0
    }
    
    quality_score = predict_sleep_quality(sleep_input)
    sleep_stage = predict_sleep_stage(sleep_input)
    
    print(f"Sleep Quality: {quality_score:.1f}/100")
    print(f"Sleep Stage: {sleep_stage}")
    
    lifestyle_input = {
        'Age_scaled': 0.2,
        'Weight (kg)_scaled': 0.1,
        'Height (m)_scaled': 0.0,
        'BMI_scaled': 0.1,
        'Fat_Percentage_scaled': -0.2,
        'lean_body_mass_scaled': 0.3,
        'fat_mass_scaled': -0.1,
        'Max_BPM_scaled': 0.5,
        'Avg_BPM_scaled': 0.3,
        'Resting_BPM_scaled': -0.4,
        'Session_Duration (hours)_scaled': 0.6,
        'Calories_Burned_scaled': 0.7,
        'Workout_Frequency (days/week)_scaled': 0.8,
        'workout_intensity': 2,
        'Carbs_scaled': 0.2,
        'Proteins_scaled': 0.4,
        'Fats_scaled': 0.1,
        'Calories_scaled': 0.3,
        'Water_Intake (liters)_scaled': 0.5,
        'protein_per_kg_scaled': 0.6,
        'heart_rate_reserve_scaled': 0.4,
        'training_intensity_scaled': 0.5,
        'calories_per_hour_scaled': 0.7,
        'water_per_kg_scaled': 0.3,
        'caloric_balance_scaled': 0.1,
        'weekly_activity_load_scaled': 0.8,
        'Experience_Level': 2,
        'Daily meals frequency': 3,
        'Physical exercise': 1
    }
    
    lifestyle_cat = predict_lifestyle(lifestyle_input)
    next_day_cals = predict_next_day_activity(lifestyle_input)
    risk_score = predict_health_risk(lifestyle_input)
    
    print(f"Lifestyle: {lifestyle_cat}")
    print(f"Next Day Calories: {next_day_cals:.1f}")
    print(f"Health Risk: {risk_score:.1f}/100")
