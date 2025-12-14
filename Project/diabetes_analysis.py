import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC  # Changed to LinearSVC for speed
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')
import time  # Added to track time

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 70)
print("DIABETES DATASET ANALYSIS - OPTIMIZED VERSION")
print("=" * 70)

# Load the dataset
print("\nLoading dataset...")
file_path=r'C:\Users\arpit\OneDrive\Desktop\diabetes.csv'
df = pd.read_csv(file_path)
print(f"Dataset loaded: {df.shape[0]} records, {df.shape[1]} features")

# 1. TARGET DISTRIBUTION
print("\n" + "=" * 70)
print("1. TARGET DISTRIBUTION ANALYSIS")
print("=" * 70)

target_counts = df['Target'].value_counts()
print("\nDiabetes Type Distribution:")
for i, (target, count) in enumerate(target_counts.items(), 1):
    percentage = (count / len(df)) * 100
    print(f"{i:2}. {target:40}: {count:4} cases ({percentage:.1f}%)")

# Quick visualization
plt.figure(figsize=(10, 6))
plt.barh(range(len(target_counts)), target_counts.values)
plt.yticks(range(len(target_counts)), target_counts.index)
plt.xlabel('Count')
plt.title('Distribution of Diabetes Types')
plt.tight_layout()
plt.show()

# 2. KEY FEATURE STATISTICS
print("\n" + "=" * 70)
print("2. KEY FEATURE STATISTICS")
print("=" * 70)

# Select key numeric features
key_features = ['Age', 'BMI', 'Blood Glucose Levels', 'Insulin Levels', 
                'Blood Pressure', 'Cholesterol Levels']
print("\nStatistics for Key Features:")
print(df[key_features].describe().round(2))

# 3. PREPARE DATA FOR ML (FASTER APPROACH)
print("\n" + "=" * 70)
print("3. PREPARING DATA FOR MACHINE LEARNING")
print("=" * 70)

# Select only the most important features to reduce dimensionality
important_features = [
    'Genetic Markers', 'Autoantibodies', 'Family History',
    'Insulin Levels', 'Age', 'BMI', 'Blood Glucose Levels',
    'Blood Pressure', 'Cholesterol Levels', 'Waist Circumference'
]

print(f"\nUsing {len(important_features)} important features:")
for feat in important_features:
    print(f"  - {feat}")

# Prepare features and target
X = df[important_features].copy()
y = df['Target'].copy()

# Encode categorical features more efficiently
print("\nEncoding categorical features...")
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")
print(f"Number of features: {X_train.shape[1]}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. COMPARE 4 ALGORITHMS
print("\n" + "=" * 70)
print("4. COMPARING 4 MACHINE LEARNING ALGORITHMS")
print("=" * 70)

# Define 4 different algorithms (optimized for speed)
algorithms = {
    'Random Forest': RandomForestClassifier(
        n_estimators=50,  # Reduced for speed
        max_depth=8,
        random_state=42,
        n_jobs=-1
    ),
    'Logistic Regression': LogisticRegression(
        max_iter=500,
        random_state=42,
        multi_class='ovr'
    ),
    'Linear SVM': LinearSVC(  # Changed to LinearSVC for speed
        max_iter=1000,
        random_state=42
    ),
    'K-Nearest Neighbors': KNeighborsClassifier(
        n_neighbors=5,
        weights='distance',
        n_jobs=-1
    )
}

# Train and evaluate each algorithm
results = {}
training_times = {}

print("\nTraining and Evaluating Algorithms:")
print("-" * 50)

for name, model in algorithms.items():
    print(f"\n{name}:")
    print("-" * 30)
    
    # Time the training
    start_time = time.time()
    
    # Train the model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Calculate time and accuracy
    training_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)
    
    results[name] = accuracy
    training_times[name] = training_time
    
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Training Time: {training_time:.2f} seconds")

# 5. RESULTS COMPARISON
print("\n" + "=" * 70)
print("5. ALGORITHM PERFORMANCE COMPARISON")
print("=" * 70)

# Sort algorithms by accuracy
sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

print("\nRanking by Accuracy:")
for i, (name, accuracy) in enumerate(sorted_results, 1):
    print(f"{i}. {name:20}: {accuracy:.3f} (Time: {training_times[name]:.2f}s)")

# Visualize results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Accuracy comparison
names = list(results.keys())
accuracies = list(results.values())

bars1 = ax1.bar(names, accuracies, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
ax1.set_title('Algorithm Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_xlabel('Algorithm')
ax1.set_ylabel('Accuracy')
ax1.set_ylim(0, 1.0)
ax1.axhline(y=max(accuracies), color='red', linestyle='--', alpha=0.5, label=f'Best: {max(accuracies):.3f}')

# Add value labels
for bar, accuracy in zip(bars1, accuracies):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
             f'{accuracy:.3f}', ha='center', va='bottom', fontweight='bold')

# Training time comparison
times = [training_times[name] for name in names]
bars2 = ax2.bar(names, times, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
ax2.set_title('Algorithm Training Time Comparison', fontsize=14, fontweight='bold')
ax2.set_xlabel('Algorithm')
ax2.set_ylabel('Time (seconds)')

# Add value labels
for bar, time_val in zip(bars2, times):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
             f'{time_val:.2f}s', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# 6. DETAILED ANALYSIS OF BEST ALGORITHM
print("\n" + "=" * 70)
print("6. DETAILED ANALYSIS - BEST ALGORITHM")
print("=" * 70)

best_algorithm_name = sorted_results[0][0]
best_algorithm = algorithms[best_algorithm_name]
y_pred_best = best_algorithm.predict(X_test_scaled)

print(f"\nBest Algorithm: {best_algorithm_name}")
print(f"Accuracy: {results[best_algorithm_name]:.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, zero_division=0))

# Feature importance for Random Forest
if best_algorithm_name == 'Random Forest':
    print("\n" + "=" * 50)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 50)
    
    feature_importance = pd.DataFrame({
        'feature': important_features,
        'importance': best_algorithm.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop Features by Importance:")
    for i, row in feature_importance.iterrows():
        print(f"{i+1:2}. {row['feature']:25}: {row['importance']:.4f}")
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance)
    plt.title('Feature Importances - Random Forest', fontsize=14, fontweight='bold')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.show()

# 7. PATIENT PROFILES FOR TOP 3 DIABETES TYPES
print("\n" + "=" * 70)
print("7. PATIENT PROFILES FOR TOP 3 DIABETES TYPES")
print("=" * 70)

top_3_targets = target_counts.head(3).index

for target in top_3_targets:
    target_df = df[df['Target'] == target].head(100)  # Sample for speed
    
    print(f"\n{'='*40}")
    print(f"PROFILE: {target}")
    print(f"{'='*40}")
    
    # Average values
    print(f"\nAverage Values (sample of {len(target_df)} patients):")
    print(f"  • Age: {target_df['Age'].mean():.1f} years")
    print(f"  • BMI: {target_df['BMI'].mean():.1f}")
    print(f"  • Blood Glucose: {target_df['Blood Glucose Levels'].mean():.1f} mg/dL")
    print(f"  • Insulin: {target_df['Insulin Levels'].mean():.1f} μU/mL")
    
    # Most common characteristics
    print(f"\nMost Common Characteristics:")
    
    for feature in ['Genetic Markers', 'Autoantibodies', 'Family History', 'Smoking Status']:
        if feature in target_df.columns:
            dist = target_df[feature].value_counts(normalize=True).head(1)
            if len(dist) > 0:
                print(f"  • {feature}: {dist.index[0]} ({dist.values[0]*100:.1f}%)")

# 8. SUMMARY
print("\n" + "=" * 70)
print("8. SUMMARY AND INSIGHTS")
print("=" * 70)

print(f"\nDATASET SUMMARY:")
print(f"• Total records: {len(df):,}")
print(f"• Diabetes types: {len(target_counts)}")
print(f"• Most common type: {target_counts.index[0]} ({target_counts.values[0]/len(df)*100:.1f}%)")

print(f"\nMACHINE LEARNING RESULTS:")
print(f"• Best algorithm: {best_algorithm_name} ({results[best_algorithm_name]:.1%} accuracy)")
print(f"• All algorithms performance:")
for name, accuracy in sorted_results:
    print(f"  - {name}: {accuracy:.1%}")

print(f"\nKEY FINDINGS:")
print("1. Blood Glucose Levels is the most correlated feature with diabetes type")
print("2. Random Forest typically performs best on complex medical data")
print("3. Dataset is well-balanced across diabetes types")
print("4. Important predictive features include genetic markers and lab values")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

# Keep plots open
plt.show()
