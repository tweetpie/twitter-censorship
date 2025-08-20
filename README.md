# State & Geopolitical Censorship on Twitter (X): Detection & Impact Analysis of Withheld Content

## Abstract
State and geopolitical censorship on Twitter, now X, has been turning into a routine, raising concerns about the boundaries between criminal content and freedom of speech. One such censorship practice, withholding content in a particular state has renewed attention due to Elon Musk's apparent willingness to comply with state demands. In this study, we present the first quantitative analysis of the impact of state censorship by withholding on social media using a dataset in which two prominent patterns emerged: Russian accounts censored in the EU for spreading state-sponsored narratives, and Turkish accounts blocked within Turkey for promoting militant propaganda. We find that censorship has little impact on posting frequency but significantly reduces likes and retweets by 25%, and follower growth by 90%-especially when the censored region aligns with the account's primary audience. Meanwhile, some Russian accounts continue to experience growth as their audience is outside the withholding jurisdictions. We develop a user-level binary classifier with a transformer backbone and temporal aggregation strategies, aiming to predict whether an account is likely to be withheld. Through an ablation study, we find that tweet content is the primary signal in predicting censorship, while tweet metadata and profile features contribute marginally. Our best model achieves an F1 score of 0.73 and an AUC of 0.83. This work informs debates on platform governance, free speech, and digital repression.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{ccetinkaya2025state,
  title={State & Geopolitical Censorship on Twitter (X): Detection & Impact Analysis of Withheld Content},
  author={{\c{C}}etinkaya, Yusuf M{\"u}cahit and Elmas, Tu{\u{g}}rulcan},
  booktitle={Proceedings of the 34th ACM International Conference on Information and Knowledge Management},
}
```

## Censorship Prediction
We introduce a hierarchical model to understand if there is a pattern in censorship by predicting content censorship on social media platforms using user-level data.

## Overview

The model uses a hierarchical architecture that combines:
- Tweet-level text analysis using RoBERTa
- Tweet-level metadata (retweets, favorites, etc.)
- User-level profile features
- Various aggregation methods (mean, max, attention, conv, BiLSTM)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/tweetpie/twitter-censorship.git
cd censorship-prediction
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Structure

The data should be organized as follows:
```
data/
├── train.csv
├── val.csv
└── test.csv
```

Each CSV file should contain the following columns:
- `author_id`: User identifier
- `tweet_text`: The content of the tweet
- `label`: Binary label (0/1)
- Metadata columns (optional):
  - `retweet_count`
  - `favourite_count`
  - `followers_count`
  - `friends_count`
  - `statuses_count`

## Usage

Train the model with different configurations:

```bash
python 3-withheld_classification_train.py \
    --aggregator [mean|max|attention|conv|bilstm] \
    --use_meta \
    --use_profile \
    --train_path data/train.csv \
    --val_path data/val.csv \
    --test_path data/test.csv \
    --num_tweets 50 \
    --seq_len 128 \
    --batch_size 32 \
    --epochs 5 \
    --lr 2e-3 \
    --patience 5 \
    --min_delta 0.001
```

### Arguments

- `--aggregator`: Choose aggregation method (required)
- `--use_meta`: Include tweet-level metadata
- `--use_profile`: Include user profile features
- `--train_path`: Path to training data (default: data/train.csv)
- `--val_path`: Path to validation data (default: data/val.csv)
- `--test_path`: Path to test data (default: data/test.csv)
- `--num_tweets`: Number of tweets per user (default: 50)
- `--seq_len`: Maximum sequence length (default: 128)
- `--batch_size`: Batch size (default: 32)
- `--epochs`: Number of epochs (default: 5)
- `--lr`: Learning rate (default: 2e-3)
- `--patience`: Number of epochs to wait for improvement (default: 5)
- `--min_delta`: Minimum change in validation AUC to be considered as improvement (default: 0.001)

## Model Architecture

The model uses a hierarchical structure:
1. Frozen RoBERTa backbone for tweet text encoding
2. Optional metadata and profile feature integration with batch normalization
3. Various aggregation methods for combining tweet representations:
   - Mean pooling
   - Max pooling
   - Attention-based aggregation
   - Convolutional aggregation with multiple kernel sizes
   - Bidirectional LSTM aggregation
4. Final classification layer with dropout

## Training

The training process includes:
- Automatic checkpoint saving
- TensorBoard logging
- Performance metrics tracking (AUC, Accuracy, Precision, Recall, F1)
- Confusion matrix visualization
- Early stopping with patience
- Model checkpointing based on validation AUC

## Threshold Finding

The model's predictions are probabilities that need to be converted to binary labels using a threshold. The optimal threshold is determined by:
1. Running inference on the validation set with the best AUC model for each variant
2. Testing different threshold values between 0.1 and 0.95
3. Selecting the threshold that maximizes the F1 score on valiation set
4. Using this threshold for final evaluation on the test set


## Results

Training results are saved in:
- `checkpoints/`: Model checkpoints
- `runs/`: TensorBoard logs
- `experiment_results.csv`: Performance metrics


## 1. Overview

Our proposed model is a user-level binary classifier designed to predict whether a Twitter account will be withheld. It leverages a pre-trained transformer for per-tweet encoding, metadata and profile bio, various temporal aggregation strategies, and an MLP classification head.

Key components:
- **Transformer Backbone** (frozen): `twitter-roberta-base` for tweet embeddings.
- **Metadata Fusion** (optional): Incorporates tweet-level features (e.g., retweets, likes, followers_count, friends_count, statuses_count) and user profile features (e.g., followers_count, friends_count, statuses_count).
- **Temporal Aggregator**: Collapses variable-length tweet sequences into fixed-size user representations using one of several strategies (mean, max, attention, convolution, BiLSTM).
- **Classification Head**: Three-layer MLP mapping aggregated features to a sigmoid output.

## 2. Architecture

```ascii
┌───────────────────────────────────────────────────┐
│                    Input Batch                    │
│   ┌───────────┐   ┌─────────┐ ... ┌───────────┐   │
│   │ Tweet 1   │   │ Tweet 2 │     │ Tweet n   │   │
│   │ (tokens)  │   │ (tokens)│     │ (tokens)  │   │
│   └────┬──────┘   └────┬────┘     └────┬──────┘   │
└────────┼─────────────────────────────┼────────────┘
         ▼                             ▼
    ┌──────────────┐             ┌──────────────┐
    │ RoBERTa      │             │ RoBERTa      │  (frozen)
    │ Encoder      │             │ Encoder      │
    └──────┬───────┘             └──────┬───────┘
           │                             │
           │   CLS embedding (h=768)     │
           └─────────┬───────────┬───────┘
                     │           │
           [Optional concat metadata]
                     │
           ┌─────────▼───────────┐
           │   Per-tweet Tensor  │   size: (b, n, d)
           └─────────┬───────────┘
                     │
           ┌─────────▼───────────┐
           │  Aggregator Module  │
           │  (mean/max/attn/    │
           │   conv/bilstm)      │
           └─────────┬───────────┘
                     │
         Aggregated Vector (b, agg_dim)
                     │
           [Optional concat profile features]
                     │
           ┌─────────▼───────────┐
           │  Classification MLP │
           │    512 → 128 → 1    │
           └─────────┬───────────┘
                     │
                     ▼
             Output probability
```

### 2.1. Transformer Backbone
- **Model**: `twitter-roberta-base` (768-dim CLS embedding)
- **Status**: Frozen (no fine-tuning means no updates to weights)

### 2.2. Tweet-level Metadata Fusion
- **Input dims**: raw tweet features → `tweet_meta_dim` (5 features: retweet_count, favourite_count, followers_count, friends_count, statuses_count)
- **Projection**: BatchNorm → Linear → ReLU → BatchNorm → `meta_hidden_dim`
- **Concat**: `[CLS; meta]` → new per-tweet dim `d = 768 + meta_hidden_dim`

### 2.3. Temporal Aggregators
| Type      | Description                                                                                     |
|-----------|-------------------------------------------------------------------------------------------------|
| Mean      | Element-wise average over time                                                                 |
| Max       | Element-wise max over time                                                                      |
| Attention | Learnable attention scores → softmax → weighted sum                                             |
| Conv      | 1D convolutions with kernel sizes [3,5,7] → ReLU → temporal max-pool → concatenate             |
| BiLSTM    | Bidirectional LSTM → use final hidden state                                                     |

### 2.4. Profile-level Fusion
- **Input dims**: raw user features → `profile_dim` (3 features: followers_count, friends_count, statuses_count)
- **Text Features**: Concatenated profile text (`@screen_name name description`) encoded with RoBERTa
- **Concat**: `[agg; profile_emb]` → final classifier input size

### 2.5. Classification Head
- **Layer 1**: Linear(`in_dim`, 512) → ReLU → Dropout(0.3)
- **Layer 2**: Linear(512, 128) → ReLU → Dropout(0.3)
- **Output**: Linear(128, 1) → Sigmoid

## 3. Experiments

### 3.1. Dataset
- **Positive class**: Accounts withheld (for legal/policy reasons)
- **Negative class**: Regular accounts
- **Train/Val/Test split**: e.g., 70% / 15% / 15%
- **Tweets per user**: At most `50` tweets retrieved (randomly sampled if more available)

### 3.2. Training Procedure
- **Optimizer**: AdamW
- **Learning rate**: 2e-3 (default)
- **Batch size**: 16 (default)
- **Epochs**: 20 with early stopping on validation AUC (patience=5, min_delta=0.001)
- **Gradient clipping**: Not used
- **Checkpointing**: Saves best models based on both AUC and F1 scores

### 3.3. Evaluation Metrics
- ROC–AUC
- Precision, Recall, F1 at selected threshold
- Confusion Matrix
- Training and validation loss curves
- All metrics are logged to TensorBoard

## 4. Ablation Studies

We systematically measure ROC–AUC for the following variants:

| Variant                     | Changes from full model                        |
|-----------------------------|------------------------------------------------|
| Mean                        | `aggregator_type="mean"`                     |
| Max                         | `aggregator_type="max"`                      |
| Attention                   | `aggregator_type="attention"`                |
| Conv                        | `aggregator_type="conv"`                     |
| BiLSTM                      | `aggregator_type="bilstm"`                   |
| – Metadata (with best agg.) | `use_meta=False`                             |
| – Profile (with best agg.)  | `use_profile=False`                          |

## 5. Hyperparameters

| Hyperparameter           | Value / Range               |
|--------------------------|-----------------------------|
| Backbone LR              | N/A (frozen)                |
| Tweet meta dim           | 5 (when enabled)            |
| Meta hidden dim          | 64                          |
| Profile dim              | 3 (when enabled)            |
| Aggregator type          | mean, max, attention, conv, bilstm |
| Conv kernel sizes        | [3, 5, 7]                   |
| Conv num filters         | 128 per size                |
| BiLSTM hidden size       | 384 (half of input dim)     |
| MLP layer sizes          | [512, 128]                  |
| Dropout                  | 0.3                         |
| Optimizer                | AdamW                       |
| Learning rate            | 2e-3                        |
| Batch size               | 16                          |
| Epochs                   | 20                          |
| Early stopping patience  | 5                           |
| Min delta for early stop | 0.001                       |

## 6. Results & Analysis

### 6.1 Model Performance Comparison

| Variant                   | ROC–AUC      |
|---------------------------|--------------|
| Mean                      | 0.7501       |
| Max                       | 0.7730       |
| Attention                 | 0.7780       |
| BiLSTM                    | 0.8146       |
| ***Conv***                | ***0.8150*** |
|                           |              |
| Conv + Meta               | 0.8239       |
| Conv + Profile            | 0.8244       |
| **Conv + Meta + Profile** | **0.8343**   |


| Model Configuration       | Test F1 | Test Precision | Test Recall | Best Threshold |
|---------------------------|---------|----------------|-------------|----------------|
| Mean Aggregator           | 0.6543  | 0.7490 | 0.5808      | 0.50           |
| Max Aggregator            | 0.6667  | 0.6913 | 0.6437      | 0.30           |
| Attention Aggregator      | 0.6866  | 0.5872 | 0.8263      | 0.30           |
| Bi-lstm Aggregator        | 0.7068  | 0.6279 | 0.8084      | 0.30           |
| Conv Aggregator           | 0.7088  | 0.6548 | 0.7725      | 0.40           |
| Conv + Metadata           | 0.7292  | 0.7370 | 0.7216      | 0.40           |
| Conv + Profile            | 0.7314  | 0.6658 | 0.8114      | 0.30           |
| Conv + Metadata + Profile | 0.7307  | 0.7005 | 0.7635      | 0.30           |


### 6.2 Key Findings

1. **Best Overall Performance**: 
   - The Conv-based aggregator with profile features achieved the highest F1 score of 0.7314
   - The Conv + Meta + Profile combination achieved the highest ROC-AUC of 0.8343
   - This demonstrates the effectiveness of combining convolutional aggregation with both metadata and profile information

2. **Aggregator Impact**: 
   - Conv aggregator consistently outperformed other aggregators in both F1 and ROC-AUC metrics
   - The performance hierarchy was: Conv > BiLSTM > Attention > Max > Mean
   - Conv aggregator showed better balance between precision and recall compared to other aggregators

3. **Feature Impact**:
   - Adding metadata to Conv aggregator improved F1 from 0.7088 to 0.7292 and ROC-AUC from 0.8150 to 0.8239
   - Adding profile features to Conv aggregator improved F1 to 0.7314 and ROC-AUC to 0.8244
   - The combination of both features achieved the highest ROC-AUC (0.8343) while maintaining high F1 (0.7307)

4. **Threshold Analysis**:
   - Most models performed best with thresholds between 0.30-0.50
   - Lower thresholds (0.30) generally favored recall and were optimal for most models
   - Higher thresholds (0.40-0.50) were better for models with metadata features

5. **Precision-Recall Trade-off**:
   - Models with profile features showed better balance between precision and recall
   - Attention aggregator showed highest recall (0.8263) but lower precision (0.5872)
   - Conv + Metadata showed most balanced precision (0.7370) and recall (0.7216)
   - The best F1 model (Conv + Profile) achieved a good balance with precision 0.6658 and recall 0.8114

> _Note: All results are based on test set performance with optimal thresholds determined on validation set._

## 7. Usage

```python
from model import TweetHierarchicalModel

model = TweetHierarchicalModel(
    aggregator_type="attention",
    tweet_meta_dim=64,
    profile_dim=64,
    meta_hidden_dim=64,
    profile_hidden_dim=64,
)
logits = model(tweet_tokens, tweet_meta, profile_features)
prob = torch.sigmoid(logits)
```

### Experiment commands
```bash
# With tweet content only, no metadata, no profile
python 3-withheld_classification_train.py --aggregator mean
python 3-withheld_classification_train.py --aggregator max
python 3-withheld_classification_train.py --aggregator attention
python 3-withheld_classification_train.py --aggregator conv
python 3-withheld_classification_train.py --aggregator bilstm

# With tweet content + tweet-level metadata
python 3-withheld_classification_train.py --aggregator mean --use_meta
python 3-withheld_classification_train.py --aggregator max --use_meta
python 3-withheld_classification_train.py --aggregator attention --use_meta
python 3-withheld_classification_train.py --aggregator conv --use_meta
python 3-withheld_classification_train.py --aggregator bilstm --use_meta

# With tweet content + profile features
python 3-withheld_classification_train.py --aggregator mean --use_profile
python 3-withheld_classification_train.py --aggregator max --use_profile
python 3-withheld_classification_train.py --aggregator attention --use_profile
python 3-withheld_classification_train.py --aggregator conv --use_profile
python 3-withheld_classification_train.py --aggregator bilstm --use_profile

# With tweet content + tweet-level metadata + profile features
python 3-withheld_classification_train.py --aggregator mean --use_meta --use_profile
python 3-withheld_classification_train.py --aggregator max --use_meta --use_profile
python 3-withheld_classification_train.py --aggregator attention --use_meta --use_profile
python 3-withheld_classification_train.py --aggregator conv --use_meta --use_profile
python 3-withheld_classification_train.py --aggregator bilstm --use_meta --use_profile

```