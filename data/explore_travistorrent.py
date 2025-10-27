#!/usr/bin/env python3
"""
TravisTorrent Dataset Explorer
Analyzes the structure and content of the TravisTorrent dataset
"""

import pandas as pd
import numpy as np
import gzip
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def explore_travistorrent(file_path, sample_size=10000):
    """
    Load and explore TravisTorrent dataset

    Args:
        file_path: Path to the .csv.gz file
        sample_size: Number of rows to sample for initial exploration
    """
    print("=" * 80)
    print("TRAVISTORRENT DATASET EXPLORATION")
    print("=" * 80)

    # Load the dataset
    print(f"\n📂 Loading dataset from: {file_path}")
    print(f"⏳ This may take a moment for large files...")

    try:
        # First, peek at the file to get column names
        with gzip.open(file_path, 'rt') as f:
            first_line = f.readline()
            columns = first_line.strip().split(',')
            print(f"\n✅ Dataset loaded successfully!")
            print(f"📊 Total columns: {len(columns)}")

        # Load a sample for quick exploration
        print(f"\n📥 Loading sample of {sample_size} rows for exploration...")
        df_sample = pd.read_csv(file_path, nrows=sample_size, compression='gzip')

        # Basic info
        print(f"\n{'='*80}")
        print("DATASET OVERVIEW")
        print(f"{'='*80}")
        print(f"Sample size: {len(df_sample):,} rows")
        print(f"Total columns: {len(df_sample.columns)}")
        print(f"Memory usage: {df_sample.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        # Display column names
        print(f"\n{'='*80}")
        print("COLUMN NAMES")
        print(f"{'='*80}")
        for i, col in enumerate(df_sample.columns, 1):
            print(f"{i:3d}. {col}")

        # Data types
        print(f"\n{'='*80}")
        print("DATA TYPES")
        print(f"{'='*80}")
        dtype_counts = df_sample.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            print(f"{str(dtype):15s}: {count:3d} columns")

        # Key metrics categories
        print(f"\n{'='*80}")
        print("IDENTIFIED METRIC CATEGORIES")
        print(f"{'='*80}")

        categories = {
            'Build Metrics': ['build', 'status', 'duration', 'compile'],
            'Git/GitHub Metrics': ['git', 'commit', 'branch', 'gh_', 'pull_req'],
            'Test Metrics': ['test', 'tests_', '_test'],
            'Code Quality': ['complexity', 'coverage', 'lines', 'files'],
            'Language/Framework': ['lang', 'language', 'framework'],
            'Time-based': ['date', 'time', 'started', 'finished'],
            'Team/Contributor': ['team', 'author', 'committer', 'num_'],
            'Project Info': ['project', 'repo', 'tr_'],
        }

        for category, keywords in categories.items():
            matching_cols = [col for col in df_sample.columns
                           if any(keyword.lower() in col.lower() for keyword in keywords)]
            if matching_cols:
                print(f"\n{category} ({len(matching_cols)} columns):")
                for col in matching_cols[:10]:  # Show first 10
                    print(f"  • {col}")
                if len(matching_cols) > 10:
                    print(f"  ... and {len(matching_cols) - 10} more")

        # Sample data
        print(f"\n{'='*80}")
        print("SAMPLE DATA (First 5 rows)")
        print(f"{'='*80}")
        print(df_sample.head().to_string())

        # Missing values
        print(f"\n{'='*80}")
        print("MISSING VALUES ANALYSIS")
        print(f"{'='*80}")
        missing = df_sample.isnull().sum()
        missing_pct = (missing / len(df_sample)) * 100
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing_Count': missing.values,
            'Missing_Pct': missing_pct.values
        })
        missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Pct', ascending=False)

        if len(missing_df) > 0:
            print(f"\nColumns with missing values: {len(missing_df)}")
            print("\nTop 10 columns with most missing values:")
            print(missing_df.head(10).to_string(index=False))
        else:
            print("✅ No missing values found in sample!")

        # Numeric statistics
        print(f"\n{'='*80}")
        print("NUMERIC COLUMNS STATISTICS")
        print(f"{'='*80}")
        numeric_cols = df_sample.select_dtypes(include=[np.number]).columns
        print(f"Number of numeric columns: {len(numeric_cols)}")

        if len(numeric_cols) > 0:
            print("\nSample statistics for first 5 numeric columns:")
            print(df_sample[numeric_cols[:5]].describe().to_string())

        # Unique values for categorical columns
        print(f"\n{'='*80}")
        print("CATEGORICAL COLUMNS ANALYSIS")
        print(f"{'='*80}")
        categorical_cols = df_sample.select_dtypes(include=['object']).columns
        print(f"Number of categorical columns: {len(categorical_cols)}")

        if len(categorical_cols) > 0:
            print("\nUnique values in first 5 categorical columns:")
            for col in categorical_cols[:5]:
                unique_count = df_sample[col].nunique()
                print(f"  • {col}: {unique_count} unique values")
                if unique_count <= 10:
                    print(f"    Values: {df_sample[col].unique().tolist()}")

        # Build status analysis (if available)
        if 'tr_status' in df_sample.columns or 'status' in df_sample.columns:
            status_col = 'tr_status' if 'tr_status' in df_sample.columns else 'status'
            print(f"\n{'='*80}")
            print(f"BUILD STATUS DISTRIBUTION ({status_col})")
            print(f"{'='*80}")
            status_dist = df_sample[status_col].value_counts()
            print(status_dist)
            print(f"\nSuccess rate: {(status_dist.get('passed', 0) / len(df_sample) * 100):.2f}%")

        # Language distribution (if available)
        lang_cols = [col for col in df_sample.columns if 'lang' in col.lower()]
        if lang_cols:
            print(f"\n{'='*80}")
            print(f"LANGUAGE DISTRIBUTION ({lang_cols[0]})")
            print(f"{'='*80}")
            lang_dist = df_sample[lang_cols[0]].value_counts().head(10)
            print(lang_dist)

        # Time-based analysis
        date_cols = [col for col in df_sample.columns if any(x in col.lower() for x in ['date', 'time', 'started'])]
        if date_cols:
            print(f"\n{'='*80}")
            print(f"TIME-BASED ANALYSIS")
            print(f"{'='*80}")
            for col in date_cols[:3]:
                try:
                    df_sample[col] = pd.to_datetime(df_sample[col], errors='coerce')
                    if df_sample[col].notna().any():
                        print(f"\n{col}:")
                        print(f"  Range: {df_sample[col].min()} to {df_sample[col].max()}")
                        print(f"  Span: {(df_sample[col].max() - df_sample[col].min()).days} days")
                except:
                    pass

        # Recommendations for SDLC mapping
        print(f"\n{'='*80}")
        print("RECOMMENDATIONS FOR SDLC MAPPING")
        print(f"{'='*80}")

        recommendations = [
            "✓ BUILD PHASE: Use tr_status, tr_duration, tr_build_number",
            "✓ CODE PHASE: Use git metrics (commits, files_changed, lines_added/deleted)",
            "✓ TEST PHASE: Use test_* metrics, coverage data",
            "✓ QUALITY: Use complexity, code coverage metrics",
            "✓ PERFORMANCE: Use build duration, test execution time",
            "✓ TEAM: Use num_committers, team size metrics",
        ]

        for rec in recommendations:
            print(f"  {rec}")

        print(f"\n{'='*80}")
        print("NEXT STEPS")
        print(f"{'='*80}")
        print("1. Load full dataset for comprehensive analysis")
        print("2. Map TravisTorrent metrics to SDLC phases")
        print("3. Create feature engineering pipeline")
        print("4. Build prediction models using real CI/CD data")
        print("5. Compare results with synthetic data baseline")

        return df_sample

    except Exception as e:
        print(f"\n❌ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    import sys

    # Dataset path
    dataset_path = "final-2017-01-25.csv.gz"

    # Allow command line argument for custom path
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]

    # Explore the dataset
    df_sample = explore_travistorrent(dataset_path, sample_size=50000)

    if df_sample is not None:
        # Save column list for reference
        with open('travistorrent_columns.txt', 'w') as f:
            for i, col in enumerate(df_sample.columns, 1):
                f.write(f"{i:3d}. {col}\n")
        print(f"\n✅ Column list saved to: travistorrent_columns.txt")

        # Save sample for further analysis
        df_sample.to_csv('travistorrent_sample.csv', index=False)
        print(f"✅ Sample data saved to: travistorrent_sample.csv")
