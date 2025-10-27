#!/usr/bin/env python3
"""
TravisTorrent to SDLC Mapper
Maps TravisTorrent CI/CD data to SDLC phases for performance prediction
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class TravisTorrentSDLCMapper:
    """
    Maps TravisTorrent build data to SDLC phases
    """

    def __init__(self):
        self.sdlc_mapping = self._define_mapping()

    def _define_mapping(self):
        """
        Define mapping from TravisTorrent columns to SDLC phases
        """
        return {
            'CODE': {
                'name': 'Code Metrics',
                'columns': [
                    'git_diff_src_churn',          # Lines changed in source
                    'gh_diff_files_added',          # Files added
                    'gh_diff_files_deleted',        # Files deleted
                    'gh_diff_files_modified',       # Files modified
                    'gh_diff_src_files',            # Source files changed
                    'gh_diff_doc_files',            # Documentation files
                    'gh_diff_other_files',          # Other files
                    'gh_sloc',                      # Source lines of code
                    'gh_description_complexity',    # Commit description complexity
                    'gh_num_commits_in_push',       # Commits in push
                    'gh_num_commits_on_files_touched', # Commits on touched files
                ],
                'derived': {
                    'code_churn_rate': lambda df: df['git_diff_src_churn'] / (df['gh_sloc'] + 1),
                    'files_changed_total': lambda df: df['gh_diff_files_added'] + df['gh_diff_files_modified'] + df['gh_diff_files_deleted'],
                    'commit_frequency': lambda df: df['gh_num_commits_in_push'] / (df['tr_duration'] / 3600 + 1),  # commits per hour
                }
            },

            'BUILD': {
                'name': 'Build Metrics',
                'columns': [
                    'tr_build_id',
                    'tr_build_number',
                    'tr_duration',                  # Total build duration
                    'tr_log_buildduration',         # Build log duration
                    'tr_log_setup_time',            # Setup time
                    'tr_status',                    # Build status (passed/failed)
                    'tr_log_status',                # Log status
                    'git_prev_commit_resolution_status', # Previous commit status
                ],
                'derived': {
                    'build_success': lambda df: (df['tr_status'] == 'passed').astype(int),
                    'build_time_minutes': lambda df: df['tr_duration'] / 60,
                    'setup_time_minutes': lambda df: pd.to_numeric(df['tr_log_setup_time'], errors='coerce') / 60,
                    'build_efficiency': lambda df: df['tr_log_buildduration'] / (df['tr_duration'] + 1),
                }
            },

            'TEST': {
                'name': 'Test Metrics',
                'columns': [
                    'git_diff_test_churn',          # Lines changed in tests
                    'gh_diff_tests_added',          # Tests added
                    'gh_diff_tests_deleted',        # Tests deleted
                    'gh_test_lines_per_kloc',       # Test lines per KLOC
                    'gh_test_cases_per_kloc',       # Test cases per KLOC
                    'gh_asserts_cases_per_kloc',    # Asserts per KLOC
                    'tr_log_bool_tests_ran',        # Tests ran
                    'tr_log_bool_tests_failed',     # Tests failed
                    'tr_log_num_tests_ok',          # Number of tests passed
                    'tr_log_num_tests_failed',      # Number of tests failed
                    'tr_log_num_tests_run',         # Total tests run
                    'tr_log_num_tests_skipped',     # Tests skipped
                    'tr_log_num_test_suites_run',   # Test suites run
                    'tr_log_num_test_suites_ok',    # Test suites passed
                    'tr_log_num_test_suites_failed', # Test suites failed
                    'tr_log_testduration',          # Test duration
                ],
                'derived': {
                    'test_pass_rate': lambda df: (df['tr_log_num_tests_ok'] / (df['tr_log_num_tests_run'] + 1)) * 100,
                    'test_coverage_proxy': lambda df: df['gh_test_lines_per_kloc'],
                    'test_density': lambda df: df['gh_test_cases_per_kloc'],
                    'test_suite_success_rate': lambda df: (df['tr_log_num_test_suites_ok'] / (df['tr_log_num_test_suites_run'] + 1)) * 100,
                    'test_execution_time_min': lambda df: pd.to_numeric(df['tr_log_testduration'], errors='coerce') / 60,
                }
            },

            'TEAM': {
                'name': 'Team & Collaboration Metrics',
                'columns': [
                    'gh_team_size',                 # Team size
                    'gh_by_core_team_member',       # By core team member
                    'gh_num_issue_comments',        # Issue comments
                    'gh_num_commit_comments',       # Commit comments
                    'gh_num_pr_comments',           # PR comments
                    'gh_is_pr',                     # Is pull request
                ],
                'derived': {
                    'total_comments': lambda df: df['gh_num_issue_comments'] + df['gh_num_commit_comments'] + df['gh_num_pr_comments'],
                    'comment_density': lambda df: (df['gh_num_issue_comments'] + df['gh_num_commit_comments'] + df['gh_num_pr_comments']) / (df['gh_num_commits_in_push'] + 1),
                    'core_team_contribution': lambda df: df['gh_by_core_team_member'].astype(int),
                }
            },

            'PROJECT': {
                'name': 'Project Context Metrics',
                'columns': [
                    'gh_project_name',              # Project name
                    'gh_lang',                      # Programming language
                    'git_branch',                   # Branch name
                    'gh_repo_age',                  # Repository age
                    'gh_repo_num_commits',          # Total commits in repo
                    'tr_log_frameworks',            # Frameworks used
                    'tr_log_analyzer',              # Analyzer used
                    'tr_log_lan',                   # Language from log
                ],
                'derived': {
                    'project_maturity_days': lambda df: pd.to_numeric(df['gh_repo_age'], errors='coerce'),
                    'commit_volume': lambda df: pd.to_numeric(df['gh_repo_num_commits'], errors='coerce'),
                }
            }
        }

    def map_to_sdlc(self, df_travis):
        """
        Map TravisTorrent data to SDLC structure

        Args:
            df_travis: TravisTorrent DataFrame

        Returns:
            Dictionary of DataFrames, one per SDLC phase
        """
        print("🔄 Mapping TravisTorrent data to SDLC phases...")

        sdlc_data = {}

        for phase, mapping in self.sdlc_mapping.items():
            print(f"\n  📊 Processing {phase} phase ({mapping['name']})...")

            # Select base columns that exist in the dataset
            available_cols = [col for col in mapping['columns'] if col in df_travis.columns]
            phase_df = df_travis[available_cols].copy()

            print(f"     ✓ {len(available_cols)}/{len(mapping['columns'])} base columns found")

            # Add derived features
            if 'derived' in mapping:
                for feature_name, feature_func in mapping['derived'].items():
                    try:
                        phase_df[feature_name] = feature_func(df_travis)
                        print(f"     ✓ Added derived feature: {feature_name}")
                    except Exception as e:
                        print(f"     ⚠ Could not create {feature_name}: {e}")

            sdlc_data[phase] = phase_df
            print(f"     📈 Phase shape: {phase_df.shape}")

        return sdlc_data

    def create_target_variables(self, df_travis):
        """
        Create target variables for prediction

        Args:
            df_travis: TravisTorrent DataFrame

        Returns:
            DataFrame with target variables
        """
        print("\n🎯 Creating target variables...")

        targets = pd.DataFrame()

        # Build success (binary classification target)
        targets['build_success'] = (df_travis['tr_status'] == 'passed').astype(int)

        # Build duration (regression target)
        targets['build_duration_minutes'] = df_travis['tr_duration'] / 60

        # Test success rate (regression target, if tests ran)
        targets['test_success_rate'] = np.where(
            df_travis['tr_log_bool_tests_ran'] == True,
            (df_travis['tr_log_num_tests_ok'] / (df_travis['tr_log_num_tests_run'] + 1)) * 100,
            np.nan
        )

        # Overall quality score (composite metric)
        build_factor = targets['build_success'] * 50
        test_factor = targets['test_success_rate'].fillna(100) * 0.5
        targets['quality_score'] = build_factor + test_factor

        print(f"  ✓ Created {len(targets.columns)} target variables")
        print(f"  ✓ Build success rate: {targets['build_success'].mean():.2%}")
        print(f"  ✓ Avg build duration: {targets['build_duration_minutes'].mean():.1f} minutes")

        return targets

    def create_time_series_features(self, df_travis):
        """
        Create time-based features for temporal analysis

        Args:
            df_travis: TravisTorrent DataFrame

        Returns:
            DataFrame with time features
        """
        print("\n📅 Creating time-series features...")

        time_features = pd.DataFrame()

        # Parse build started timestamp
        if 'gh_build_started_at' in df_travis.columns:
            try:
                build_time = pd.to_datetime(df_travis['gh_build_started_at'], errors='coerce')
                time_features['build_hour'] = build_time.dt.hour
                time_features['build_day_of_week'] = build_time.dt.dayofweek
                time_features['build_month'] = build_time.dt.month
                time_features['build_year'] = build_time.dt.year
                time_features['build_is_weekend'] = (build_time.dt.dayofweek >= 5).astype(int)
                print(f"  ✓ Created temporal features from gh_build_started_at")
            except Exception as e:
                print(f"  ⚠ Could not parse build time: {e}")

        # Create rolling statistics by project
        if 'gh_project_name' in df_travis.columns and 'tr_build_number' in df_travis.columns:
            try:
                # Sort by project and build number
                df_sorted = df_travis.sort_values(['gh_project_name', 'tr_build_number'])

                # Rolling statistics for build duration
                time_features['rolling_avg_duration_3'] = df_sorted.groupby('gh_project_name')['tr_duration'].transform(
                    lambda x: x.rolling(window=3, min_periods=1).mean()
                )
                time_features['rolling_avg_duration_5'] = df_sorted.groupby('gh_project_name')['tr_duration'].transform(
                    lambda x: x.rolling(window=5, min_periods=1).mean()
                )

                # Rolling build success rate
                build_success_numeric = (df_sorted['tr_status'] == 'passed').astype(int)
                time_features['rolling_success_rate_5'] = df_sorted.groupby('gh_project_name')[build_success_numeric.name].transform(
                    lambda x: x.rolling(window=5, min_periods=1).mean()
                )

                print(f"  ✓ Created rolling statistics features")
            except Exception as e:
                print(f"  ⚠ Could not create rolling features: {e}")

        return time_features

    def export_to_csv(self, sdlc_data, targets, output_dir='./travis_sdlc_export'):
        """
        Export mapped data to CSV files

        Args:
            sdlc_data: Dictionary of SDLC phase DataFrames
            targets: DataFrame with target variables
            output_dir: Output directory path
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n💾 Exporting data to {output_dir}...")

        # Export each phase
        for phase, df in sdlc_data.items():
            filename = f"{output_dir}/{phase.lower()}_metrics.csv"
            df.to_csv(filename, index=False)
            print(f"  ✓ Exported {phase}: {filename} ({df.shape})")

        # Export targets
        targets_file = f"{output_dir}/targets.csv"
        targets.to_csv(targets_file, index=False)
        print(f"  ✓ Exported targets: {targets_file} ({targets.shape})")

        print(f"\n✅ Export complete!")


def main():
    """
    Main execution function
    """
    print("="*80)
    print("TRAVISTORRENT TO SDLC MAPPER")
    print("="*80)

    # Load TravisTorrent data
    travis_file = 'final-2017-01-25.csv.gz'
    print(f"\n📂 Loading TravisTorrent dataset: {travis_file}")

    # Load sample for faster processing (remove nrows for full dataset)
    df_travis = pd.read_csv(travis_file, nrows=100000, compression='gzip')
    print(f"✅ Loaded {len(df_travis):,} builds from {df_travis['gh_project_name'].nunique():,} projects")

    # Initialize mapper
    mapper = TravisTorrentSDLCMapper()

    # Map to SDLC
    sdlc_data = mapper.map_to_sdlc(df_travis)

    # Create targets
    targets = mapper.create_target_variables(df_travis)

    # Create time features
    time_features = mapper.create_time_series_features(df_travis)

    # Combine everything
    print(f"\n🔗 Combining all features...")
    combined_features = pd.concat([
        sdlc_data['CODE'],
        sdlc_data['BUILD'],
        sdlc_data['TEST'],
        sdlc_data['TEAM'],
        sdlc_data['PROJECT'],
        time_features,
        targets
    ], axis=1)

    print(f"  ✓ Combined feature set shape: {combined_features.shape}")

    # Export
    mapper.export_to_csv(sdlc_data, targets, output_dir='./travis_sdlc_export')

    # Save combined dataset
    combined_file = './travis_sdlc_export/combined_features.csv'
    combined_features.to_csv(combined_file, index=False)
    print(f"\n✅ Combined features saved to: {combined_file}")

    # Summary statistics
    print(f"\n{'='*80}")
    print("MAPPING SUMMARY")
    print(f"{'='*80}")
    print(f"Total builds processed: {len(df_travis):,}")
    print(f"Total features created: {combined_features.shape[1]}")
    print(f"Build success rate: {targets['build_success'].mean():.2%}")
    print(f"Average build duration: {targets['build_duration_minutes'].mean():.1f} minutes")
    print(f"Projects with tests: {df_travis['tr_log_bool_tests_ran'].sum():,}")

    print(f"\n✅ Mapping complete! Data ready for ML pipeline.")


if __name__ == "__main__":
    main()
