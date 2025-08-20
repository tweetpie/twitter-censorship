import pandas as pd
import numpy as np
from datetime import timedelta
from scipy.stats import ttest_rel, wilcoxon
from typing import List, Dict, Tuple, Optional
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BeforeAfterAnalysis:
    def __init__(self, dataset_directory: str, output_directory: str = 'analysis_results'):
        """Initialize the analysis with data loading and preprocessing."""
        self.dataset_directory = dataset_directory
        self.output_directory = output_directory
        self.window_days = [30, 45, 60, 75, 90, 120, 150]
        self.accounts_to_investigate = []
        self.accounts_to_investigate_control_group = []

        # Create output directory if it doesn't exist
        os.makedirs(output_directory, exist_ok=True)

        # Load and preprocess data
        self._load_data()
        self._preprocess_data()

    def _load_data(self):
        """Load all required datasets."""
        logger.info("Loading datasets...")

        # Load main datasets
        self.withheld_tweets = pd.read_csv(f'{self.dataset_directory}/withheld_tweets.csv.bz2')
        self.career = pd.read_csv(f'{self.dataset_directory}/user_tweet_career.csv.bz2')
        self.completely_withheld_users = pd.read_csv(f'{self.dataset_directory}/users.csv')
        self.extra_completely_withheld_users = pd.read_csv(f'{self.dataset_directory}/extra_users_found_all_withheld.csv')

        # Load tweet metadata and text
        self.tweet_meta_df = pd.read_csv(f'{self.dataset_directory}/tweet_metadata.csv.bz2')
        self.tweet_meta_df.columns = ['tweet_' + col for col in self.tweet_meta_df.columns]

        self.tweet_df = pd.read_csv(f'{self.dataset_directory}/tweet_text.csv.bz2')
        self.tweet_df.columns = ['tweet_' + col for col in self.tweet_df.columns]

    def _preprocess_data(self):
        """Preprocess the loaded data."""
        logger.info("Preprocessing data...")

        # Add withheld flag to career data
        withheld_tweet_ids = set(self.withheld_tweets['id'])
        self.career['is_withheld'] = self.career['tweet_id'].isin(withheld_tweet_ids)

        # Filter for users with at least one non-withheld tweet
        at_least_one_not_withheld = self.career[self.career['is_withheld'] == False]['author_id'].unique()
        self.career = self.career[self.career['author_id'].isin(at_least_one_not_withheld)]

        # Merge tweet text and metadata
        self.career = self.career.merge(self.tweet_df[['tweet_id', 'tweet_text']],
                                        left_on='tweet_id', right_on='tweet_id', how='left')
        self.career = self.career.merge(self.tweet_meta_df, on='tweet_id', how='left')

        # Clean up career data
        self.career = self.career.drop_duplicates(subset=['tweet_id'])
        self.career = self.career[self.career['tweet_tweet_type'] == 'tweet']

        # Convert datetime columns
        self.career['tweet_created_at'] = pd.to_datetime(self.career['tweet_created_at'])
        self.career['access'] = pd.to_datetime(self.career['access'])

        # Split into withheld and non-withheld groups
        self.career_withheld = self.career[
            self.career['author_id'].isin(self.completely_withheld_users['id'].to_list() + self.extra_completely_withheld_users['author_id'].to_list())
        ]

        self.career_non_withheld = self.career[
            ~self.career['author_id'].isin(self.completely_withheld_users['id'].to_list() + self.extra_completely_withheld_users['author_id'].to_list())
        ]

        # Find first withheld time for each user
        self.first_withheld = self.career_withheld[self.career_withheld['is_withheld']].groupby(['author_id'])[
            'access'].min().reset_index()
        self.first_withheld.columns = ['author_id', 'first_withheld_time']
        self.first_withheld['first_withheld_time'] = pd.to_datetime(self.first_withheld['first_withheld_time'])

    def _get_window_data(self, df: pd.DataFrame, window_day: int,
                         first_withheld_time: Optional[pd.Series] = None) -> pd.DataFrame:
        """Get data for a specific time window."""
        WINDOW = timedelta(days=window_day)

        # Create a copy to avoid modifying the original dataframe
        df = df.copy()

        # Ensure all datetime columns are properly converted
        df['tweet_created_at'] = pd.to_datetime(df['tweet_created_at'])
        df['access'] = pd.to_datetime(df['access'])

        if first_withheld_time is None:
            # For control group, use mean tweet creation time
            first_withheld_time = df.groupby('author_id')['tweet_created_at'].transform('mean')

        df['first_withheld_time'] = pd.to_datetime(first_withheld_time)

        # Define pre/post windows using tweet_created_at for window boundaries
        pre_condition = (df["tweet_created_at"] >= df["first_withheld_time"] - WINDOW) & (
                    df["tweet_created_at"] < df["first_withheld_time"])
        post_condition = (df["tweet_created_at"] > df["first_withheld_time"]) & (
                    df["tweet_created_at"] <= df["first_withheld_time"] + WINDOW)

        df["window"] = pd.Series(index=df.index, dtype='object')
        df.loc[pre_condition, "window"] = "pre"
        df.loc[post_condition, "window"] = "post"

        return df.dropna(subset=["window"])

    def _compute_metrics(self, df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """Compute aggregated metrics for each user and window."""
        # Create aggregation dictionary with proper column names
        agg_dict = {
            'tweets': ('tweet_id', 'count')
        }

        # Add metrics with proper column names
        for metric in metrics:
            if metric == 'retweet':
                agg_dict['avg_retweets'] = ('tweet_retweet_count', 'median')
            elif metric == 'favorite':
                agg_dict['avg_likes'] = ('tweet_favorite_count', 'median')

        # Perform aggregation
        agg = df.groupby(["author_id", "window"]).agg(**agg_dict).unstack("window")

        # Flatten MultiIndex
        agg.columns = [f"{stat}_{win}" for stat, win in agg.columns]

        # Filter for minimum tweet count
        MIN_TWEETS = 2
        sel = (agg["tweets_pre"] >= MIN_TWEETS) & (agg["tweets_post"] > MIN_TWEETS)
        return agg.loc[sel]

    def _compute_growth_rates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute growth rates for followers and statuses."""
        idx = df.groupby(['author_id', 'window'])['access'].agg(idxmin='idxmin', idxmax='idxmax')
        all_idx = idx[['idxmin', 'idxmax']].values.ravel()
        df = df.loc[all_idx].sort_values(['author_id', 'window', 'access'])

        def compute_rates(group):
            g = group.sort_values('access')
            first, last = g.iloc[0], g.iloc[-1]
            delta_days = (last['access'] - first['access']).days

            if delta_days == 0:
                return pd.Series({
                    'avg_followers_per_day': np.nan,
                    'avg_statuses_per_day': np.nan
                })

            return pd.Series({
                'avg_followers_per_day': (last['followers_count'] - first['followers_count']) / delta_days,
                'avg_statuses_per_day': (last['statuses_count'] - first['statuses_count']) / delta_days
            })

        # Apply compute_rates with include_groups=False to fix deprecation warning
        rates = df.groupby(['author_id', 'window'], group_keys=False).apply(compute_rates).reset_index()
        rates = rates.dropna()
        rates = rates.groupby('author_id').filter(lambda x: len(x) == 2)

        # Pivot and flatten column names
        rates_wide = rates.pivot(index='author_id', columns='window',
                                 values=['avg_followers_per_day', 'avg_statuses_per_day'])

        # Flatten MultiIndex columns
        rates_wide.columns = [f"{col[0]}_{col[1]}" for col in rates_wide.columns]

        return rates_wide

    def _run_statistical_tests(self, pre: pd.Series, post: pd.Series) -> Dict:
        """Run statistical tests comparing pre and post periods."""
        t_stat, p_val = ttest_rel(pre, post, nan_policy="omit")
        w_stat, w_p = wilcoxon(pre, post)

        return {
            "t_stat": t_stat, "p_val": p_val,
            "wilcoxon_stat": w_stat, "wilcoxon_p": w_p,
            "mean_pre": pre.mean(), "mean_post": post.mean()
        }

    def _save_account_mappings(self):
        """Save the mapping between withheld and control accounts."""
        if not self.accounts_to_investigate or not self.accounts_to_investigate_control_group:
            logger.warning("No account mappings to save")
            return

        mappings_df = pd.DataFrame({
            'withheld_account_id': self.accounts_to_investigate,
            'control_account_id': self.accounts_to_investigate_control_group
        })

        output_path = os.path.join(self.output_directory, 'account_mappings.csv')
        mappings_df.to_csv(output_path, index=False)
        logger.info(f"Saved account mappings to {output_path}")

    def _save_analysis_results(self, results_df: pd.DataFrame, analysis_name: str):
        """Save analysis results to CSV."""
        output_path = os.path.join(self.output_directory, f'{analysis_name}_results.csv')
        results_df.to_csv(output_path, index=False)
        logger.info(f"Saved {analysis_name} results to {output_path}")

    def _create_results_dataframe(self, window_day: int, results: Dict, num_accounts: int) -> pd.DataFrame:
        """Create a DataFrame from analysis results."""
        rows = []
        for metric, stats in results.items():
            row = {
                'window_days': window_day,
                'metric': metric,
                'num_accounts': num_accounts,
                'mean_pre': stats['mean_pre'],
                'mean_post': stats['mean_post'],
                't_stat': stats['t_stat'],
                'p_val': stats['p_val'],
                'wilcoxon_stat': stats['wilcoxon_stat'],
                'wilcoxon_p': stats['wilcoxon_p']
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def analyze_post_popularity(self):
        """Analyze changes in post popularity metrics."""
        logger.info("Analyzing post popularity...")
        all_results = []

        for window_day in self.window_days:
            # Process withheld group
            df = self._get_window_data(
                self.career_withheld.merge(
                    self.first_withheld[["author_id", "first_withheld_time"]],
                    on="author_id",
                    how="inner"
                ),
                window_day
            )

            if len(self.accounts_to_investigate) > 0:
                df = df[df['author_id'].isin(self.accounts_to_investigate)]

            agg = self._compute_metrics(df, ["retweet", "favorite"])

            if window_day == 30:  # First window
                self.accounts_to_investigate = agg.index.tolist()

            # Run statistical tests
            results = {}
            for metric in ["avg_retweets", "avg_likes"]:
                results[metric] = self._run_statistical_tests(
                    agg[f"{metric}_pre"],
                    agg[f"{metric}_post"]
                )

            # Create results DataFrame
            results_df = self._create_results_dataframe(window_day, results, len(agg))
            all_results.append(results_df)

            # Print results
            logger.info(f"=== Pre vs Post Withholding ({window_day}d window) ===")
            logger.info(f"Number of accounts analyzed: {len(agg)}")
            for m, r in results.items():
                logger.info(f"\nMetric: {m}")
                logger.info(f"  Mean pre : {r['mean_pre']:.3f}")
                logger.info(f"  Mean post: {r['mean_post']:.3f}")
                logger.info(f"  Paired t-test   t={r['t_stat']:.3f}, p={r['p_val']:.3f}")
                logger.info(f"  Wilcoxon test   W={r['wilcoxon_stat']:.3f}, p={r['wilcoxon_p']:.3f}")

        # Save all results
        final_results = pd.concat(all_results, ignore_index=True)
        self._save_analysis_results(final_results, 'post_popularity')

    def analyze_control_group_post_popularity(self):
        """Analyze changes in post popularity metrics for control group."""
        logger.info("Analyzing control group post popularity...")
        all_results = []

        # Find similar accounts in control group
        if not self.accounts_to_investigate_control_group:
            for account in self.accounts_to_investigate:
                follower_count = self.career_withheld[
                    self.career_withheld['author_id'] == account
                    ]['followers_count'].mean()

                similar_account = self.career_non_withheld[
                    (self.career_non_withheld['followers_count'] >= follower_count - follower_count * 0.1) &
                    (self.career_non_withheld['followers_count'] <= follower_count + follower_count * 0.1)
                    ]['author_id'].sample(1).values[0]

                self.accounts_to_investigate_control_group.append(similar_account)

        # Save account mappings after finding control group
        self._save_account_mappings()

        for window_day in self.window_days:
            df = self._get_window_data(
                self.career_non_withheld[
                    self.career_non_withheld['author_id'].isin(self.accounts_to_investigate_control_group)
                ],
                window_day
            )

            agg = self._compute_metrics(df, ["retweet", "favorite"])

            # Run statistical tests
            results = {}
            for metric in ["avg_retweets", "avg_likes"]:
                results[metric] = self._run_statistical_tests(
                    agg[f"{metric}_pre"],
                    agg[f"{metric}_post"]
                )

            # Create results DataFrame
            results_df = self._create_results_dataframe(window_day, results, len(agg))
            all_results.append(results_df)

            # Print results
            logger.info(f"=== Pre vs Post Artificial Withholding ({window_day}d window) For Control Group ===")
            logger.info(f"Number of accounts analyzed: {len(agg)}")
            for m, r in results.items():
                logger.info(f"\nMetric: {m}")
                logger.info(f"  Mean pre : {r['mean_pre']:.3f}")
                logger.info(f"  Mean post: {r['mean_post']:.3f}")
                logger.info(f"  Paired t-test   t={r['t_stat']:.3f}, p={r['p_val']:.3f}")
                logger.info(f"  Wilcoxon test   W={r['wilcoxon_stat']:.3f}, p={r['wilcoxon_p']:.3f}")

        # Save all results
        final_results = pd.concat(all_results, ignore_index=True)
        self._save_analysis_results(final_results, 'control_group_post_popularity')

    def analyze_account_popularity(self):
        """Analyze changes in account popularity metrics."""
        logger.info("Analyzing account popularity...")
        all_results = []

        for window_day in self.window_days:
            df = self._get_window_data(
                self.career_withheld.merge(
                    self.first_withheld[["author_id", "first_withheld_time"]],
                    on="author_id",
                    how="inner"
                ),
                window_day
            )

            if len(self.accounts_to_investigate) > 0:
                df = df[df['author_id'].isin(self.accounts_to_investigate)]

            rates_wide = self._compute_growth_rates(df)

            # Run statistical tests
            results = {}
            for metric in ["avg_followers_per_day", "avg_statuses_per_day"]:
                results[metric] = self._run_statistical_tests(
                    rates_wide[f"{metric}_pre"],
                    rates_wide[f"{metric}_post"]
                )

            # Create results DataFrame
            results_df = self._create_results_dataframe(window_day, results, len(rates_wide))
            all_results.append(results_df)

            # Print results
            logger.info(f"=== Pre vs Post Withholding ({window_day}d window) ===")
            logger.info(f"Number of accounts analyzed: {len(rates_wide)}")
            for m, r in results.items():
                logger.info(f"\nMetric: {m}")
                logger.info(f"  Mean pre : {r['mean_pre']:.3f}")
                logger.info(f"  Mean post: {r['mean_post']:.3f}")
                logger.info(f"  Paired t-test   t={r['t_stat']:.3f}, p={r['p_val']:.3f}")
                logger.info(f"  Wilcoxon test   W={r['wilcoxon_stat']:.3f}, p={r['wilcoxon_p']:.3f}")

        # Save all results
        final_results = pd.concat(all_results, ignore_index=True)
        self._save_analysis_results(final_results, 'account_popularity')

    def analyze_control_group_account_popularity(self):
        """Analyze changes in account popularity metrics for control group."""
        logger.info("Analyzing control group account popularity...")
        all_results = []

        for window_day in self.window_days:
            df = self._get_window_data(
                self.career_non_withheld[
                    self.career_non_withheld['author_id'].isin(self.accounts_to_investigate_control_group)
                ],
                window_day
            )

            rates_wide = self._compute_growth_rates(df)

            # Run statistical tests
            results = {}
            for metric in ["avg_followers_per_day", "avg_statuses_per_day"]:
                results[metric] = self._run_statistical_tests(
                    rates_wide[f"{metric}_pre"],
                    rates_wide[f"{metric}_post"]
                )

            # Create results DataFrame
            results_df = self._create_results_dataframe(window_day, results, len(rates_wide))
            all_results.append(results_df)

            # Print results
            logger.info(f"=== Pre vs Post Artificial Withholding ({window_day}d window) For Control Group ===")
            logger.info(f"Number of accounts analyzed: {len(rates_wide)}")
            for m, r in results.items():
                logger.info(f"\nMetric: {m}")
                logger.info(f"  Mean pre : {r['mean_pre']:.3f}")
                logger.info(f"  Mean post: {r['mean_post']:.3f}")
                logger.info(f"  Paired t-test   t={r['t_stat']:.3f}, p={r['p_val']:.3f}")
                logger.info(f"  Wilcoxon test   W={r['wilcoxon_stat']:.3f}, p={r['wilcoxon_p']:.3f}")

        # Save all results
        final_results = pd.concat(all_results, ignore_index=True)
        self._save_analysis_results(final_results, 'control_group_account_popularity')


def main():
    """Main function to run all analyses."""
    analysis = BeforeAfterAnalysis('data_before_after')

    # Run all analyses
    analysis.analyze_post_popularity()
    analysis.analyze_control_group_post_popularity()
    analysis.analyze_account_popularity()
    analysis.analyze_control_group_account_popularity()


if __name__ == "__main__":
    main() 