import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from time import time as timer
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg') # Headless mode
import matplotlib.pyplot as plt
import seaborn as sns

import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from scipy.stats import uniform, randint

# ─── Setup Paths ────────────────────────────────────────────────
SCRATCH_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRATCH_DIR.parent
LANDMARK_DIR = PROJECT_DIR / 'data' / 'landmark'
MODEL_DIR = PROJECT_DIR / 'models'
RESULTS_DIR = PROJECT_DIR / 'results'
PREPROCESSED_DIR = PROJECT_DIR / 'data' / 'preprocessed'

sys.path.insert(0, str(PROJECT_DIR / 'src'))
from utils import (
    engineer_features_from_row, get_n_features_bisindo,
    LABEL_MAP, N_RAW_PER_HAND, ANGLE_TRIPLETS, DISTANCE_PAIRS, FINGER_CHAINS
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)

print("=" * 60)
print("  BISINDO CRISP-DM XGBoost Training Pipeline")
print("=" * 60)

# ─── 1. Load Data ────────────────────────────────────────────────
print("\n[1/5] Loading Landmark Data...")
df_train = pd.read_csv(LANDMARK_DIR / 'landmarks_train.csv')
df_val = pd.read_csv(LANDMARK_DIR / 'landmarks_val.csv')

y_train_raw = df_train['label'].values
X_train_raw = df_train.drop(columns=['label']).values.astype(np.float32)
y_val_raw = df_val['label'].values
X_val_raw = df_val.drop(columns=['label']).values.astype(np.float32)

print(f"  Train samples: {X_train_raw.shape[0]}")
print(f"  Val samples:   {X_val_raw.shape[0]}")

# ─── 2. Feature Engineering ─────────────────────────────────────
print("\n[2/5] Feature Engineering...")
n_feat = get_n_features_bisindo()

# Train set
X_train_eng = np.zeros((len(X_train_raw), n_feat), dtype=np.float32)
for i in range(len(X_train_raw)):
    X_train_eng[i] = engineer_features_from_row(X_train_raw[i])

# Val set
X_val_eng = np.zeros((len(X_val_raw), n_feat), dtype=np.float32)
for i in range(len(X_val_raw)):
    X_val_eng[i] = engineer_features_from_row(X_val_raw[i])

# Clean zero rows
nonzero_train = np.any(X_train_eng != 0, axis=1)
X_train_clean = X_train_eng[nonzero_train]
y_train_clean = y_train_raw[nonzero_train]

nonzero_val = np.any(X_val_eng != 0, axis=1)
X_val_clean = X_val_eng[nonzero_val]
y_val_clean = y_val_raw[nonzero_val]

print(f"  Cleaned Train samples: {len(X_train_clean)}")
print(f"  Cleaned Val samples:   {len(X_val_clean)}")

# Augmentation (Gaussian Noise)
N_AUGMENT = 5
NOISE_STD = 0.015
print(f"  Augmenting train data {N_AUGMENT}x (Gaussian noise std={NOISE_STD})...")

rng = np.random.RandomState(SEED)
X_aug_list = [X_train_clean.copy()]
y_aug_list = [y_train_clean.copy()]

for i in range(N_AUGMENT):
    noise = rng.normal(0, NOISE_STD, X_train_clean.shape).astype(np.float32)
    X_aug_list.append(X_train_clean + noise)
    y_aug_list.append(y_train_clean.copy())

X_train_aug = np.vstack(X_aug_list)
y_train_aug = np.concatenate(y_aug_list)
print(f"  Total augmented train samples: {len(X_train_aug)}")

# Save efekt augmentasi plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(X_train_clean[:, 0], bins=50, alpha=0.7, color='#3498db', label='Original')
axes[0].set_title('Distribusi Fitur #0 — Sebelum Augmentasi')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].hist(X_train_aug[:, 0], bins=50, alpha=0.7, color='#e74c3c', label='Augmented')
axes[1].set_title('Distribusi Fitur #0 — Setelah Augmentasi')
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.savefig(RESULTS_DIR / 'efek_augmentasi.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_aug)
X_val_scaled = scaler.transform(X_val_clean)
joblib.dump(scaler, MODEL_DIR / 'scaler.joblib')
print(f"  Scaler saved to {MODEL_DIR / 'scaler.joblib'}")

# Label Encoding
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train_aug)
y_val_encoded = le.transform(y_val_clean)
joblib.dump(le, MODEL_DIR / 'label_encoder.joblib')
print(f"  Label encoder saved to {MODEL_DIR / 'label_encoder.joblib'}")

# Save npy files
np.save(PREPROCESSED_DIR / 'X_train_scaled.npy', X_train_scaled)
np.save(PREPROCESSED_DIR / 'y_train_encoded.npy', y_train_encoded)
np.save(PREPROCESSED_DIR / 'X_val_scaled.npy', X_val_scaled)
np.save(PREPROCESSED_DIR / 'y_val_encoded.npy', y_val_encoded)
np.save(MODEL_DIR / 'label_map.npy', LABEL_MAP)

# Plot features scaled
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
feature_indices = [0, 10, 63, 100, 150, 200]
feature_names = ['Norm_X_lm0', 'Norm_Z_lm3', 'Norm_X_lm0_h2', 'Angle_5', 'Distance_10', 'Curl_ratio_3']
for idx, (feat_idx, feat_name) in enumerate(zip(feature_indices, feature_names)):
    ax = axes[idx // 3][idx % 3]
    if feat_idx < X_train_scaled.shape[1]:
        ax.hist(X_train_scaled[:, feat_idx], bins=50, alpha=0.7, color='#3498db')
        ax.set_title(f'Fitur #{feat_idx} ({feat_name})')
        ax.grid(alpha=0.3)
plt.savefig(RESULTS_DIR / 'distribusi_fitur_scaled.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── 3. Hyperparameter Tuning ─────────────────────────────────
print("\n[3/5] Hyperparameter Tuning using RandomizedSearchCV...")
param_distributions = {
    'n_estimators': randint(100, 400), # Reduced bounds slightly for speed
    'max_depth': randint(3, 8),
    'learning_rate': uniform(0.01, 0.19),
    'subsample': uniform(0.7, 0.3),
    'colsample_bytree': uniform(0.7, 0.3),
    'gamma': uniform(0, 2),
    'min_child_weight': randint(1, 5)
}

xgb_estimator = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=26,
    eval_metric='mlogloss',
    random_state=SEED,
    n_jobs=1,
    verbosity=0,
    tree_method='hist'
)

random_search = RandomizedSearchCV(
    estimator=xgb_estimator,
    param_distributions=param_distributions,
    n_iter=15, # Fast but representative tuning
    scoring='accuracy',
    cv=3,
    random_state=SEED,
    n_jobs=1,
    verbose=1,
    return_train_score=True
)

t0 = timer()
random_search.fit(X_train_scaled, y_train_encoded)
t_search = timer() - t0
print(f"  Tuning finished in {t_search:.1f}s")
print(f"  Best CV Accuracy: {random_search.best_score_*100:.2f}%")

# Save tuning results plot
results_df = pd.DataFrame(random_search.cv_results_).sort_values('rank_test_score')
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
top20 = results_df.head(20)
axes[0].barh(range(len(top20)), top20['mean_test_score'].values, color='#8e44ad', edgecolor='white')
axes[0].set_yticks(range(len(top20)))
axes[0].set_yticklabels([f'Rank #{i+1}' for i in range(len(top20))])
axes[0].set_xlabel('Mean CV Accuracy')
axes[0].set_title('Top Hyperparameter Combinations')
axes[0].grid(axis='x', alpha=0.3)
axes[0].invert_yaxis()

axes[1].scatter(results_df['mean_train_score'], results_df['mean_test_score'], c=results_df['rank_test_score'], cmap='viridis_r', alpha=0.7)
axes[1].plot([0.5, 1], [0.5, 1], 'r--', alpha=0.5)
axes[1].set_xlabel('Mean Train Accuracy')
axes[1].set_ylabel('Mean Test Accuracy')
axes[1].set_title('Train vs Test Accuracy (Overfitting Check)')
axes[1].grid(alpha=0.3)
plt.savefig(RESULTS_DIR / 'hyperparameter_tuning_results.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── 4. Train Optimal Model ───────────────────────────────────
print("\n[4/5] Training Optimal Model with Best Parameters...")
best_params = random_search.best_params_

optimal_model = xgb.XGBClassifier(
    **best_params,
    objective='multi:softprob',
    num_class=26,
    eval_metric='mlogloss',
    random_state=SEED,
    n_jobs=1,
    verbosity=0,
    tree_method='hist',
    early_stopping_rounds=15
)

# Fit
optimal_model.fit(
    X_train_scaled, y_train_encoded,
    eval_set=[(X_train_scaled, y_train_encoded), (X_val_scaled, y_val_encoded)],
    verbose=False
)

acc_baseline = accuracy_score(y_val_encoded, random_search.predict(X_val_scaled)) # Baseline proxy
acc_optimal = accuracy_score(y_val_encoded, optimal_model.predict(X_val_scaled))

# Save learning curve
evals_result = optimal_model.evals_result()
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
train_loss = evals_result['validation_0']['mlogloss']
val_loss = evals_result['validation_1']['mlogloss']
epochs = range(len(train_loss))
axes[0].plot(epochs, train_loss, label='Train Loss', color='#3498db')
axes[0].plot(epochs, val_loss, label='Validation Loss', color='#e74c3c')
axes[0].set_xlabel('Boosting Round')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(alpha=0.3)

models = ['Baseline', 'Optimal']
accs = [acc_baseline * 100, acc_optimal * 100]
axes[1].bar(models, accs, color=['#95a5a6', '#2ecc71'], width=0.5)
for i, v in enumerate(accs):
    axes[1].text(i, v + 1, f"{v:.2f}%", ha='center', fontweight='bold')
axes[1].set_ylim(0, 105)
axes[1].set_ylabel('Accuracy (%)')
plt.savefig(RESULTS_DIR / 'training_results_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()

# Save Model
model_path = MODEL_DIR / 'xgboost_bisindo.json'
optimal_model.save_model(str(model_path))
print(f"  Model saved to {model_path}")

# Save feature importance
importance = optimal_model.get_booster().get_score(importance_type='gain')
sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20]
if sorted_imp:
    features, values = zip(*sorted_imp)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(features)), values, color='#2ecc71')
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_title('Top 20 Features by Information Gain')
    plt.savefig(RESULTS_DIR / 'feature_importance_xgboost.png', dpi=150, bbox_inches='tight')
    plt.close()

# Save training_params.json
params_to_save = {
    'best_params': {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                    for k, v in best_params.items()},
    'baseline_accuracy': float(acc_baseline),
    'optimal_accuracy': float(acc_optimal),
    'best_cv_score': float(random_search.best_score_),
    'best_iteration': int(optimal_model.best_iteration),
    'n_features': int(X_train_scaled.shape[1]),
    'n_classes': 26,
    'training_samples': int(len(X_train_scaled)),
    'training_time_seconds': float(t_search)
}
with open(MODEL_DIR / 'training_params.json', 'w') as f:
    json.dump(params_to_save, f, indent=2)

# ─── 5. Evaluation ───────────────────────────────────────────
print("\n[5/5] Evaluating on Test (Val) Set...")
y_pred = optimal_model.predict(X_val_scaled)

# Convert classes and predictions to string letters (A-Z) using LABEL_MAP
class_names = [LABEL_MAP.get(int(c), str(c)) for c in le.classes_]
y_val_letters = [LABEL_MAP.get(int(val), str(val)) for val in y_val_encoded]
y_pred_letters = [LABEL_MAP.get(int(val), str(val)) for val in y_pred]

# Overall metrics
acc = accuracy_score(y_val_encoded, y_pred)
prec = precision_score(y_val_encoded, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_val_encoded, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_val_encoded, y_pred, average='weighted', zero_division=0)

print(f"  Test Accuracy:  {acc*100:.2f}%")
print(f"  Test Precision: {prec*100:.2f}%")
print(f"  Test Recall:    {rec*100:.2f}%")
print(f"  Test F1-Score:  {f1*100:.2f}%")

# Save classification report txt
report = classification_report(y_val_letters, y_pred_letters, target_names=class_names, zero_division=0)
with open(RESULTS_DIR / 'classification_report_xgboost.txt', 'w', encoding='utf-8') as f:
    f.write(f"Accuracy:  {acc:.4f}\nPrecision: {prec:.4f}\nRecall:    {rec:.4f}\nF1-Score:  {f1:.4f}\n\n")
    f.write(report)

# Save confusion matrix
cm = confusion_matrix(y_val_letters, y_pred_letters, labels=class_names)
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
ax.set_title('Confusion Matrix — XGBoost BISINDO')
plt.savefig(RESULTS_DIR / 'confusion_matrix_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()

# Save normalized confusion matrix
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='YlOrRd', xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
ax.set_title('Normalized Confusion Matrix')
plt.savefig(RESULTS_DIR / 'confusion_matrix_normalized_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()

# Run 5-fold cross-validation on train set
cv_scores = cross_val_score(xgb_estimator, X_train_scaled, y_train_encoded, cv=5, scoring='accuracy', n_jobs=1)
fig, ax = plt.subplots(figsize=(10, 6))
folds = [f'Fold {i+1}' for i in range(len(cv_scores))]
ax.bar(folds, cv_scores * 100, color='#3498db', alpha=0.8, width=0.5)
ax.axhline(y=cv_scores.mean() * 100, color='#e74c3c', linestyle='--', label=f'Mean: {cv_scores.mean()*100:.2f}%')
ax.legend()
ax.set_ylim(min(cv_scores * 100) - 5, 105)
ax.set_ylabel('Accuracy (%)')
ax.set_title('5-Fold Cross-Validation Accuracy')
plt.savefig(RESULTS_DIR / 'cross_validation_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()

# Save per-class metrics heatmap
report_dict = classification_report(le.inverse_transform(y_val_encoded), le.inverse_transform(y_pred), target_names=class_names, output_dict=True, zero_division=0)
per_class = {name: report_dict[name] for name in class_names if name in report_dict}
df_report = pd.DataFrame(per_class).T[['precision', 'recall', 'f1-score']]
fig, ax = plt.subplots(figsize=(8, 12))
sns.heatmap(df_report, annot=True, fmt='.3f', cmap='RdYlGn', linewidths=0.5, vmin=0, vmax=1)
ax.set_title('Per-Class Metrics')
plt.savefig(RESULTS_DIR / 'per_class_metrics_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✅ Training and Evaluation complete! All models and plots generated successfully.")
print("=" * 60)
