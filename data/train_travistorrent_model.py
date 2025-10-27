#!/usr/bin/env python3
"""
Train ML Models on Real TravisTorrent Data
Adapts the existing SDLC prediction pipeline for real CI/CD data
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')

class TravisTorrentModelTrainer:
    """
    ML model trainer for TravisTorrent build prediction
    """

    def __init__(self):
        self.models = {}
        self.scaler = None
        self.best_model = None
        self.feature_importance = None

    def load_data(self, data_path='./travis_sdlc_export/combined_features.csv',
                  target_path='./travis_sdlc_export/targets.csv'):
        """Load TravisTorrent mapped data"""
        print("📂 Loading TravisTorrent data...")

        # Load features
        df_features = pd.read_csv(data_path)
        print(f"  ✓ Loaded features: {df_features.shape}")

        # Load targets
        df_targets = pd.read_csv(target_path)
        print(f"  ✓ Loaded targets: {df_targets.shape}")

        return df_features, df_targets

    def preprocess_data(self, df_features, df_targets, target_col='build_success'):
        """Preprocess features and prepare for training"""
        print("\n🔧 Preprocessing data...")

        # Select target
        y = df_targets[target_col]
        print(f"  ✓ Target: {target_col}")
        print(f"  ✓ Class distribution: {y.value_counts().to_dict()}")

        # Remove features that leak target information
        leaky_features = [
            'tr_status',              # This IS the target
            'tr_log_status',          # Derived from build result
            'build_success',          # Duplicate of target
            'quality_score',          # Contains target info
            'tr_log_bool_tests_failed',  # Outcome of build
        ]

        df_processed = df_features.copy()
        leaky_found = [col for col in leaky_features if col in df_processed.columns]
        df_processed = df_processed.drop(columns=leaky_found, errors='ignore')
        print(f"  ✓ Removed {len(leaky_found)} leaky features: {leaky_found}")

        # Handle categorical columns
        categorical_cols = df_processed.select_dtypes(include=['object']).columns
        print(f"  ✓ Found {len(categorical_cols)} categorical columns")

        # Encode categorical variables
        le = LabelEncoder()
        for col in categorical_cols:
            if col in df_processed.columns:
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                print(f"    • Encoded: {col}")

        # Handle missing values
        missing_before = df_processed.isnull().sum().sum()
        df_processed = df_processed.fillna(df_processed.median(numeric_only=True))
        df_processed = df_processed.fillna(0)  # Fill any remaining with 0
        missing_after = df_processed.isnull().sum().sum()
        print(f"  ✓ Missing values: {missing_before} → {missing_after}")

        # Select numeric features
        X = df_processed.select_dtypes(include=[np.number])
        print(f"  ✓ Final feature set: {X.shape}")

        # Remove constant columns
        variance = X.var()
        non_constant = variance[variance > 0].index
        X = X[non_constant]
        print(f"  ✓ Removed constant columns: {len(variance) - len(non_constant)}")
        print(f"  ✓ Active features: {X.shape[1]}")

        return X, y

    def initialize_models(self):
        """Initialize ML models for classification"""
        print("\n🤖 Initializing models...")

        self.models = {
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'decision_tree': DecisionTreeClassifier(max_depth=10, random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
        }

        print(f"  ✓ Initialized {len(self.models)} models:")
        for name in self.models.keys():
            print(f"    • {name}")

    def train_models(self, X_train, y_train, X_test, y_test):
        """Train all models and evaluate"""
        print("\n🎯 Training models...")
        print("="*80)

        results = []

        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        for name, model in self.models.items():
            print(f"\n📊 Training {name}...")

            # Train
            model.fit(X_train_scaled, y_train)

            # Predict
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None

            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='binary', zero_division=0)
            recall = recall_score(y_test, y_pred, average='binary', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)

            if y_pred_proba is not None:
                auc = roc_auc_score(y_test, y_pred_proba)
            else:
                auc = None

            print(f"  ✓ Accuracy:  {accuracy:.4f}")
            print(f"  ✓ Precision: {precision:.4f}")
            print(f"  ✓ Recall:    {recall:.4f}")
            print(f"  ✓ F1 Score:  {f1:.4f}")
            if auc:
                print(f"  ✓ ROC AUC:   {auc:.4f}")

            results.append({
                'model': name,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': auc if auc else 0
            })

        results_df = pd.DataFrame(results)
        return results_df

    def get_feature_importance(self, model, feature_names, top_n=20):
        """Get feature importance from tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            indices = np.argsort(importance)[::-1][:top_n]

            importance_df = pd.DataFrame({
                'feature': [feature_names[i] for i in indices],
                'importance': importance[indices]
            })
            return importance_df
        return None


def main():
    """Main execution"""
    print("="*80)
    print("TRAVISTORRENT ML PIPELINE")
    print("Predicting Build Success from Real CI/CD Data")
    print("="*80)

    # Initialize trainer
    trainer = TravisTorrentModelTrainer()

    # Load data
    df_features, df_targets = trainer.load_data()

    # Preprocess
    X, y = trainer.preprocess_data(df_features, df_targets, target_col='build_success')

    print(f"\n📊 Dataset Summary:")
    print(f"  Total samples: {len(X):,}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Target distribution:")
    print(f"    • Failed (0): {(y == 0).sum():,} ({(y == 0).sum()/len(y)*100:.1f}%)")
    print(f"    • Passed (1): {(y == 1).sum():,} ({(y == 1).sum()/len(y)*100:.1f}%)")

    # Split data
    print("\n✂️ Splitting data (80/20 train/test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  ✓ Training set: {len(X_train):,} samples")
    print(f"  ✓ Test set: {len(X_test):,} samples")

    # Initialize models
    trainer.initialize_models()

    # Train models
    results_df = trainer.train_models(X_train, y_train, X_test, y_test)

    # Display results
    print("\n"+"="*80)
    print("MODEL COMPARISON RESULTS")
    print("="*80)
    results_sorted = results_df.sort_values('accuracy', ascending=False)
    print(results_sorted.to_string(index=False))

    # Best model
    best_model_name = results_sorted.iloc[0]['model']
    best_accuracy = results_sorted.iloc[0]['accuracy']
    best_model = trainer.models[best_model_name]

    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Accuracy: {best_accuracy:.4f}")

    # Feature importance
    importance_df = trainer.get_feature_importance(best_model, X.columns.tolist())
    if importance_df is not None:
        print(f"\n📊 Top 15 Most Important Features ({best_model_name}):")
        print("="*80)
        print(importance_df.head(15).to_string(index=False))

    # Save best model
    model_file = 'travistorrent_best_model.pkl'
    scaler_file = 'travistorrent_scaler.pkl'

    # Scale and save
    X_train_scaled = trainer.scaler.fit_transform(X_train)
    best_model.fit(X_train_scaled, y_train)

    joblib.dump(best_model, model_file)
    joblib.dump(trainer.scaler, scaler_file)

    print(f"\n💾 Models saved:")
    print(f"  ✓ {model_file}")
    print(f"  ✓ {scaler_file}")

    # Detailed classification report
    print(f"\n📋 Detailed Classification Report ({best_model_name}):")
    print("="*80)
    X_test_scaled = trainer.scaler.transform(X_test)
    y_pred = best_model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred, target_names=['Failed', 'Passed']))

    # Confusion matrix
    print(f"\n📊 Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted")
    print(f"                Failed  Passed")
    print(f"Actual Failed   {cm[0,0]:6d}  {cm[0,1]:6d}")
    print(f"       Passed   {cm[1,0]:6d}  {cm[1,1]:6d}")

    # Cross-validation
    print(f"\n🔄 5-Fold Cross-Validation ({best_model_name}):")
    cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    print(f"  ✓ CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Summary
    print("\n"+"="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✅ Successfully trained on {len(X_train):,} real CI/CD builds")
    print(f"✅ Best model: {best_model_name} with {best_accuracy:.2%} accuracy")
    print(f"✅ Test set size: {len(X_test):,} builds")
    print(f"✅ Feature count: {X.shape[1]} engineered features")
    print(f"✅ Data source: TravisTorrent (1,000+ OSS projects)")

    # Save results
    results_file = 'travistorrent_training_results.csv'
    results_df.to_csv(results_file, index=False)
    print(f"\n💾 Results saved to: {results_file}")

    if importance_df is not None:
        importance_file = 'travistorrent_feature_importance.csv'
        importance_df.to_csv(importance_file, index=False)
        print(f"💾 Feature importance saved to: {importance_file}")

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
