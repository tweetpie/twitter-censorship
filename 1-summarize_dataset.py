import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from tqdm.auto import tqdm

# Set up logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

def load_and_prepare_data(train_path, val_path, test_path):
    """Load and combine datasets for analysis"""
    logger.info("Loading datasets...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    # Add split information
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    # Combine all splits
    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    logger.info(f"Combined dataset shape: {combined_df.shape}")
    
    return combined_df

def create_user_level_df(df):
    """Create user-level dataframe by aggregating tweet-level data"""
    logger.info("Creating user-level dataframe...")
    
    # Group by author_id and aggregate
    user_df = df.groupby('author_id').agg({
        'label': 'first',  # Label is the same for all tweets of a user
        'split': 'first',  # Split is the same for all tweets of a user
        'tweet_text': 'count',  # Count of tweets
        'retweet_count': ['mean', 'sum', 'max'],
        'favourite_count': ['mean', 'sum', 'max'],
        'followers_count': 'first',  # These are user-level metrics
        'friends_count': 'first',
        'statuses_count': 'first',
        'screen_name': 'first',
        'name': 'first',
        'description': 'first'
    }).reset_index()
    
    # Flatten column names
    user_df.columns = ['_'.join(col).strip('_') for col in user_df.columns.values]
    user_df = user_df.rename(columns={
        'tweet_text_count': 'tweet_count',
        'label_first': 'label',  # Ensure label column is named correctly
        'split_first': 'split',   # Ensure split column is named correctly
        'followers_count_first': 'followers_count',
        'friends_count_first': 'friends_count',
        'statuses_count_first': 'statuses_count',
        'screen_name_first': 'screen_name',
        'name_first': 'name',
        'description_first': 'description'
    })
    
    logger.info(f"User-level dataframe shape: {user_df.shape}")
    logger.info(f"User-level dataframe columns: {user_df.columns.tolist()}")
    return user_df

def analyze_tweet_counts(user_df, output_dir):
    """Analyze and plot tweet counts per user"""
    logger.info("Analyzing tweet counts per user...")
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 10))
    
    # Histogram of all tweet counts by label
    sns.histplot(data=user_df, x='tweet_count', hue='label', 
                multiple="stack", bins=50, ax=ax1)
    ax1.set_title('Distribution of Tweets per User (All)')
    ax1.set_xlabel('Number of Tweets')
    ax1.set_ylabel('Number of Users')
    
    # Histogram of tweet counts up to 30 with bins of size 1 by label
    sns.histplot(data=user_df[user_df['tweet_count'] <= 30], x='tweet_count', 
                hue='label', multiple="stack", bins=range(31), discrete=True, ax=ax2)
    ax2.set_title('Distribution of Tweets per User (≤ 30)')
    ax2.set_xlabel('Number of Tweets')
    ax2.set_ylabel('Number of Users')
    
    # Box plot of tweet counts by label (all)
    sns.boxplot(data=user_df, x='label', y='tweet_count', ax=ax3)
    ax3.set_title('Tweet Count Distribution by Label (All)')
    ax3.set_xlabel('Label')
    ax3.set_ylabel('Number of Tweets')
    
    # Box plot of tweet counts by label (≤ 30)
    sns.boxplot(data=user_df[user_df['tweet_count'] <= 30], x='label', y='tweet_count', ax=ax4)
    ax4.set_title('Tweet Count Distribution by Label (≤ 30)')
    ax4.set_xlabel('Label')
    ax4.set_ylabel('Number of Tweets')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'tweet_counts.png')
    plt.close()
    
    # Print statistics
    logger.info(f"Tweet count statistics (all):\n{user_df['tweet_count'].describe()}")
    logger.info(f"Tweet count statistics (≤ 30):\n{user_df[user_df['tweet_count'] <= 30]['tweet_count'].describe()}")
    
    # Print percentage of users with more than 30 tweets
    pct_over_30 = (user_df['tweet_count'] > 30).mean() * 100
    logger.info(f"Percentage of users with more than 30 tweets: {pct_over_30:.2f}%")
    
    # Print statistics by label for users with ≤ 30 tweets
    logger.info("\nTweet count statistics by label (≤ 30 tweets):")
    for label in sorted(user_df['label'].unique()):
        label_stats = user_df[(user_df['label'] == label) & (user_df['tweet_count'] <= 30)]['tweet_count'].describe()
        logger.info(f"\nLabel {label}:\n{label_stats}")

def analyze_label_distribution(user_df, output_dir):
    """Analyze and plot label distribution"""
    logger.info("Analyzing label distribution...")
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot label distribution across splits
    label_split = pd.crosstab(user_df['split'], user_df['label'], normalize='index')
    label_split.plot(kind='bar', stacked=True, ax=ax1)
    ax1.set_title('Label Distribution by Split')
    ax1.set_xlabel('Dataset Split')
    ax1.set_ylabel('Proportion')
    ax1.legend(title='Label')
    
    # Plot overall label distribution
    sns.countplot(data=user_df, x='label', ax=ax2)
    ax2.set_title('Overall Label Distribution')
    ax2.set_xlabel('Label')
    ax2.set_ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'label_distribution.png')
    plt.close()
    
    # Print statistics
    logger.info(f"Label distribution:\n{user_df['label'].value_counts(normalize=True)}")

def analyze_metadata(user_df, output_dir):
    """Analyze and plot metadata distributions"""
    logger.info("Analyzing metadata distributions...")
    
    # User-level metrics
    user_metrics = ['followers_count', 'friends_count', 'statuses_count']
    # Aggregated tweet-level metrics
    tweet_metrics = ['retweet_count_mean', 'favourite_count_mean']
    
    # Verify columns exist
    missing_cols = [col for col in user_metrics + tweet_metrics if col not in user_df.columns]
    if missing_cols:
        logger.error(f"Missing columns in user_df: {missing_cols}")
        logger.info(f"Available columns: {user_df.columns.tolist()}")
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Create figure for user-level metrics
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, col in enumerate(user_metrics):
        # Log transform for better visualization
        user_df[f'{col}_log'] = np.log1p(user_df[col])
        
        # Plot distribution by label
        sns.boxplot(data=user_df, x='label', y=f'{col}_log', ax=axes[idx])
        axes[idx].set_title(f'Distribution of {col} (log scale)')
        axes[idx].set_xlabel('Label')
        axes[idx].set_ylabel(f'log({col})')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'user_metrics_distributions.png')
    plt.close()
    
    # Create figure for tweet-level metrics
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    for idx, col in enumerate(tweet_metrics):
        # Log transform for better visualization
        user_df[f'{col}_log'] = np.log1p(user_df[col])
        
        # Plot distribution by label
        sns.boxplot(data=user_df, x='label', y=f'{col}_log', ax=axes[idx])
        axes[idx].set_title(f'Distribution of {col} (log scale)')
        axes[idx].set_xlabel('Label')
        axes[idx].set_ylabel(f'log({col})')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'tweet_metrics_distributions.png')
    plt.close()
    
    # Print correlation matrix
    all_metrics = user_metrics + tweet_metrics
    corr_matrix = user_df[all_metrics].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Matrix of User and Tweet Metrics')
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_correlation.png')
    plt.close()
    
    logger.info("Metrics correlation matrix:\n{corr_matrix}")

def analyze_text_lengths(user_df, output_dir):
    """Analyze and plot text length distributions"""
    logger.info("Analyzing text length distributions...")
    
    # Calculate average text length per user
    user_df['avg_text_length'] = user_df['description'].str.len()
    
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Plot text length distribution by label
    sns.histplot(data=user_df, x='avg_text_length', hue='label', 
                multiple="stack", bins=50)
    plt.title('Distribution of User Description Lengths')
    plt.xlabel('Description Length (characters)')
    plt.ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'description_length_distribution.png')
    plt.close()
    
    # Print statistics
    logger.info(f"Description length statistics:\n{user_df['avg_text_length'].describe()}")

def main():
    # Create output directory
    output_dir = Path('dataset_summary')
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    df = load_and_prepare_data(
        'data/train.csv.bz2',
        'data/val.csv.bz2',
        'data/test.csv.bz2'
    )
    
    # Create user-level dataframe
    user_df = create_user_level_df(df)
    
    # Run analyses
    analyze_tweet_counts(user_df, output_dir)
    analyze_label_distribution(user_df, output_dir)
    analyze_metadata(user_df, output_dir)
    analyze_text_lengths(user_df, output_dir)
    
    # Save summary statistics to CSV
    summary_stats = {
        'total_users': len(user_df),
        'total_tweets': user_df['tweet_count'].sum(),
        'avg_tweets_per_user': user_df['tweet_count'].mean(),
        'label_distribution': user_df['label'].value_counts(normalize=True).to_dict(),
        'split_distribution': user_df['split'].value_counts(normalize=True).to_dict()
    }
    
    pd.DataFrame([summary_stats]).to_csv(output_dir / 'summary_statistics.csv', index=False)
    logger.info("Analysis complete. Results saved in 'dataset_summary' directory.")

if __name__ == '__main__':
    main() 