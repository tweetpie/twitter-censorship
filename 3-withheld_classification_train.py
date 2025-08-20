import os
import re
import argparse
from tqdm.auto import tqdm
import glob
import logging
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchviz import make_dot
import matplotlib.pyplot as plt
import seaborn as sns


#=== Logging Setup ===#2
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

#=== Model Definition ===#
class TweetHierarchicalModel(nn.Module):
    def __init__(
        self,
        aggregator_type: str,
        tweet_meta_dim: int = 0,
        profile_dim: int = 0,
        meta_hidden_dim: int = 64,
        profile_hidden_dim: int = 64,
        conv_kernel_sizes=(3, 5, 7),
        conv_num_filters: int = 128,
        lstm_layers: int = 1,
    ):
        super().__init__()
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        logger.info(f"Model device: {self.device}")

        self.aggregator_type = aggregator_type.lower()
        self.include_meta = tweet_meta_dim > 0
        self.include_profile = profile_dim > 0
        logger.info(f"Aggregator: {self.aggregator_type}, include_meta: {self.include_meta}, include_profile: {self.include_profile}")

        # Transformer backbone for tweets
        self.transformer = AutoModel.from_pretrained("cardiffnlp/twitter-roberta-base")
        # Freeze the RoBERTa backbone
        for param in self.transformer.parameters():
            param.requires_grad = False
        hidden_size = self.transformer.config.hidden_size
        logger.info(f"Transformer hidden size (frozen): {hidden_size}")

        # Profile transformer (frozen)
        self.profile_transformer = AutoModel.from_pretrained("cardiffnlp/twitter-roberta-base")
        for param in self.profile_transformer.parameters():
            param.requires_grad = False

        # Meta projections with batch normalization
        if self.include_meta:
            self.meta_bn = nn.BatchNorm1d(tweet_meta_dim)
            self.meta_proj = nn.Linear(tweet_meta_dim, meta_hidden_dim)
            self.meta_bn2 = nn.BatchNorm1d(meta_hidden_dim)

        # Compute embedding dim per tweet
        embedding_dim = hidden_size + (meta_hidden_dim if self.include_meta else 0)

        # Aggregator setup
        if self.aggregator_type == "attention":
            self.attention_proj = nn.Linear(embedding_dim, 1)
        elif self.aggregator_type == "conv":
            # Ensure minimum sequence length for convolutions
            self.conv_kernel_sizes = conv_kernel_sizes
            self.conv_num_filters = conv_num_filters
            self.convs = nn.ModuleList([
                nn.Conv1d(embedding_dim, conv_num_filters, k, padding=k//2)
                for k in conv_kernel_sizes
            ])
            logger.info(f"Initialized conv layers with kernel sizes: {conv_kernel_sizes}")
        elif self.aggregator_type == "bilstm":
            self.lstm = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=embedding_dim // 2,
                num_layers=lstm_layers,
                batch_first=True,
                bidirectional=True,
            )
        elif self.aggregator_type not in ("mean", "max"):
            raise ValueError(f"Unknown aggregator: {aggregator_type}")

        # Determine aggregator output dim
        if self.aggregator_type == "conv":
            agg_dim = conv_num_filters * len(conv_kernel_sizes)
        else:
            agg_dim = embedding_dim

        # Total features into classifier (including profile embedding)
        total_dim = agg_dim + (hidden_size if self.include_profile else 0)
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1), nn.Sigmoid()
        )
        logger.info(f"Classifier input dim: {total_dim}")

    def forward(self, input_ids, attention_mask, tweet_meta=None, profile_ids=None, profile_attn=None):
        b, n, seq = input_ids.size()
        flat_ids = input_ids.view(-1, seq).to(self.device)
        flat_mask = attention_mask.view(-1, seq).to(self.device)
        out = self.transformer(input_ids=flat_ids, attention_mask=flat_mask)
        cls = out.last_hidden_state[:, 0, :].view(b, n, -1)

        # Meta fusion per tweet with batch normalization
        if self.include_meta:
            # Reshape metadata to match batch and sequence dimensions
            meta = tweet_meta.to(self.device)  # Should be [batch_size, num_tweets, meta_dim]
            # Apply batch norm across the sequence dimension
            meta_flat = meta.view(-1, meta.size(-1))
            meta_norm = self.meta_bn(meta_flat).view(meta.size())
            meta_emb = F.relu(self.meta_proj(meta_norm))
            # Apply second batch norm
            meta_emb_flat = meta_emb.view(-1, meta_emb.size(-1))
            meta_emb = self.meta_bn2(meta_emb_flat).view(meta_emb.size())
            cls = torch.cat([cls, meta_emb], dim=2)

        # Aggregation
        if self.aggregator_type == "mean":
            agg = cls.mean(dim=1)
        elif self.aggregator_type == "max":
            agg, _ = cls.max(dim=1)
        elif self.aggregator_type == "attention":
            scores = self.attention_proj(cls)
            weights = torch.softmax(scores, dim=1)
            agg = (weights * cls).sum(dim=1)
        elif self.aggregator_type == "conv":
            x = cls.permute(0, 2, 1)  # [batch, channels, seq_len]
            logger.debug(f"Input to conv shape: {x.shape}")
            convs = []
            for i, c in enumerate(self.convs):
                # Apply convolution
                conv_out = F.relu(c(x))
                logger.debug(f"Conv {i} output shape: {conv_out.shape}")
                # Global max pooling
                pool_out = F.adaptive_max_pool1d(conv_out, 1).squeeze(2)
                logger.debug(f"Pool {i} output shape: {pool_out.shape}")
                convs.append(pool_out)
            agg = torch.cat(convs, dim=1)
            logger.debug(f"Final conv aggregation shape: {agg.shape}")
        elif self.aggregator_type == "bilstm":
            h, _ = self.lstm(cls)
            agg = h[:, -1, :]

        # Profile encoding
        if self.include_profile:
            profile_ids = profile_ids.to(self.device)
            profile_attn = profile_attn.to(self.device)
            profile_out = self.profile_transformer(input_ids=profile_ids, attention_mask=profile_attn)
            profile_emb = profile_out.last_hidden_state[:, 0, :]  # Use [CLS] token
            x = torch.cat([agg, profile_emb], dim=1)
        else:
            x = agg

        return self.classifier(x)

#=== Dataset ===#
class UserTweetDataset(Dataset):
    def __init__(
        self, df, tokenizer, seq_len, num_tweets, meta_cols, profile_cols
    ):
        users = df['author_id'].unique()
        logger.info(f"Initializing dataset with {len(users)} users")
        self.samples = []
        
        # Calculate metadata statistics for normalization
        if meta_cols:
            self.meta_means = df[meta_cols].mean()
            self.meta_stds = df[meta_cols].std()
            # Handle zero std
            self.meta_stds = self.meta_stds.replace(0, 1)
            logger.info(f"Metadata normalization stats - Means: {self.meta_means.to_dict()}, Stds: {self.meta_stds.to_dict()}")
        
        for user_id in users:
            user_df = df[df['author_id'] == user_id]
            # Get random samples instead of first num_tweets
            if len(user_df) > num_tweets:
                subset = user_df.sample(n=num_tweets, random_state=42)
            else:
                subset = user_df
            enc = tokenizer(
                subset['tweet_text'].tolist(),
                padding='max_length', truncation=True,
                max_length=seq_len, return_tensors='pt'
            )
            input_ids = enc['input_ids']
            attn = enc['attention_mask']
            pad_len = num_tweets - input_ids.size(0)
            if pad_len > 0:
                input_ids = F.pad(input_ids, (0,0,0,pad_len), value=0)
                attn = F.pad(attn, (0,0,0,pad_len), value=0)

            # Meta with normalization
            if meta_cols:
                meta_vals = subset[meta_cols].values.astype(float)
                # Normalize metadata
                meta_vals = (meta_vals - self.meta_means.values) / self.meta_stds.values
                # Pad metadata if needed
                if pad_len > 0:
                    meta_vals = np.pad(meta_vals, ((0, pad_len), (0, 0)), mode='constant', constant_values=0)
            else:
                meta_vals = np.zeros((num_tweets, 1), dtype=float)
            meta = torch.tensor(meta_vals, dtype=torch.float)

            # Profile - Get most frequent text attributes with fallback values
            if profile_cols:
                # Get most frequent values for each text field with fallback
                try:
                    screen_name = user_df['screen_name'].mode().iloc[0]
                except (IndexError, KeyError):
                    screen_name = "unknown_user"
                
                try:
                    name = user_df['name'].mode().iloc[0]
                except (IndexError, KeyError):
                    name = "Unknown"
                
                try:
                    description = user_df['description'].mode().iloc[0]
                except (IndexError, KeyError):
                    description = ""
                
                # Handle NaN values
                screen_name = str(screen_name) if pd.notna(screen_name) else "unknown_user"
                name = str(name) if pd.notna(name) else "Unknown"
                description = str(description) if pd.notna(description) else ""
                
                # Combine text fields
                profile_text = f"@{screen_name} {name} {description}"
                # Tokenize profile text
                profile_enc = tokenizer(
                    profile_text,
                    padding='max_length',
                    truncation=True,
                    max_length=seq_len,
                    return_tensors='pt'
                )
                profile_ids = profile_enc['input_ids'].squeeze(0)
                profile_attn = profile_enc['attention_mask'].squeeze(0)
            else:
                profile_ids = torch.zeros(seq_len, dtype=torch.long)
                profile_attn = torch.zeros(seq_len, dtype=torch.long)

            # Label
            label = torch.tensor(user_df.iloc[0]['label'], dtype=torch.long)
            self.samples.append((input_ids, attn, meta, profile_ids, profile_attn, label))

        logger.info(f"Created {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

#=== Training Utilities ===#
def eval_metrics(loader, model, threshold=0.5):
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = nn.BCELoss()
    
    for batch in loader:
        input_ids, attn, meta_b, profile_ids, profile_attn, labels = batch
        preds = model(input_ids, attn, meta_b, profile_ids, profile_attn).squeeze()
        loss = criterion(preds, labels.to(model.device).float())
        total_loss += loss.item()
        all_preds.append(preds.cpu().detach())
        all_labels.append(labels)
    
    preds_cat = torch.cat(all_preds)
    labels_cat = torch.cat(all_labels)
    
    # Convert predictions to binary using threshold
    preds_binary = (preds_cat > threshold).float()
    
    # Calculate metrics
    metrics = {
        'loss': total_loss / len(loader),
        'auc': roc_auc_score(labels_cat.numpy(), preds_cat.numpy()),
        'accuracy': accuracy_score(labels_cat.numpy(), preds_binary.numpy()),
        'precision': precision_score(labels_cat.numpy(), preds_binary.numpy()),
        'recall': recall_score(labels_cat.numpy(), preds_binary.numpy()),
        'f1': f1_score(labels_cat.numpy(), preds_binary.numpy()),
        'confusion_matrix': confusion_matrix(labels_cat.numpy(), preds_binary.numpy())
    }
    
    return metrics

def plot_confusion_matrix(cm, exp_name=None):
    """Helper function to create a confusion matrix plot with experiment configuration"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    
    # Parse experiment name to get configuration
    if exp_name:
        # Extract configuration from experiment name
        config = exp_name.split('_')
        title_parts = []
        
        # Add aggregator type
        if len(config) > 0:
            title_parts.append(f"Aggregator: {config[0]}")
        
        # Add metadata and profile flags
        for i in range(1, len(config), 2):
            if i + 1 < len(config):
                if config[i] == 'meta':
                    title_parts.append(f"Metadata: {'Enabled' if config[i+1].lower() == 'true' else 'Disabled'}")
                elif config[i] == 'prof':
                    title_parts.append(f"Profile: {'Enabled' if config[i+1].lower() == 'true' else 'Disabled'}")
        
        # Create title with configuration
        title = "Confusion Matrix\n" + " | ".join(title_parts)
    else:
        title = "Confusion Matrix"
    
    plt.title(title, pad=20)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    return plt.gcf()

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    start_epoch: int,
    num_epochs: int,
    lr: float,
    out_dir: str,
    exp_name: str = None,
    patience: int = 5,  # Number of epochs to wait for improvement
    min_delta: float = 0.001  # Minimum change in validation AUC to be considered as improvement
):
    """
    Resume training from `start_epoch` for `num_epochs` more epochs.
    Implements rolling checkpointing that keeps the last 2 models and the best models (AUC and F1).
    Includes early stopping based on validation AUC.
    """
    end_epoch = start_epoch + num_epochs - 1
    logger.info(f"Resuming training: epochs {start_epoch} → {end_epoch} ({num_epochs} total)")
    model.to(model.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    writer = SummaryWriter(log_dir=os.path.join(out_dir, 'runs'))
    os.makedirs(out_dir, exist_ok=True)

    best_auc = 0.0
    best_f1 = 0.0
    best_auc_epoch = None
    best_f1_epoch = None
    epochs_without_improvement = 0
    training_history = {
        'train_loss': [],
        'val_loss': [],
        'val_auc': [],
        'val_f1': [],
        'val_accuracy': []
    }

    for epoch in range(start_epoch, end_epoch + 1):
        logger.info(f"Epoch {epoch}/{end_epoch} - training")
        model.train()
        total_loss = 0.0
        for i, batch in enumerate(tqdm(train_loader, desc=f"Train Epoch {epoch}"), 1):
            input_ids, attn, meta, profile_ids, profile_attn, labels = batch
            preds = model(input_ids, attn, meta, profile_ids, profile_attn).squeeze()
            loss = criterion(preds, labels.to(model.device).float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if i % 10 == 0:
                logger.info(f"  Batch {i} loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        training_history['train_loss'].append(avg_loss)
        logger.info(f"Epoch {epoch} avg loss: {avg_loss:.4f}")
        writer.add_scalar('train/loss', avg_loss, epoch)

        # Validation
        logger.info(f"Epoch {epoch} - validating")
        model.eval()
        val_metrics = eval_metrics(val_loader, model)
        
        # Log all metrics
        for metric_name, metric_value in val_metrics.items():
            if metric_name != 'confusion_matrix':
                logger.info(f"Epoch {epoch} val {metric_name}: {metric_value:.4f}")
                writer.add_scalar(f'val/{metric_name}', metric_value, epoch)
                if metric_name in ['loss', 'auc', 'f1', 'accuracy']:
                    training_history[f'val_{metric_name}'].append(metric_value)
        
        # Log confusion matrix with experiment configuration
        logger.info(f"Epoch {epoch} confusion matrix:\n{val_metrics['confusion_matrix']}")
        writer.add_figure(f'val/confusion_matrix_{epoch}',
                         plot_confusion_matrix(val_metrics['confusion_matrix'], exp_name), 
                         epoch)

        # Save checkpoint for current epoch
        ckpt_path = os.path.join(out_dir, f'model_epoch_{epoch}.pt')
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Saved model checkpoint at epoch {epoch}")

        # Keep only the last 2 checkpoints
        ckpt_paths = sorted(glob.glob(os.path.join(out_dir, 'model_epoch_*.pt')))
        # sort by epoch number
        ckpt_paths.sort(key=lambda x: int(re.search(r'_(\d+)\.pt$', x).group(1)))
        if len(ckpt_paths) > 2:
            for old_ckpt in ckpt_paths[:-2]:
                os.remove(old_ckpt)
                logger.info(f"Removed old checkpoint: {os.path.basename(old_ckpt)}")

        # Check if this is the best AUC model so far
        if val_metrics['auc'] > best_auc + min_delta:
            best_auc = val_metrics['auc']
            epochs_without_improvement = 0
            
            # Save new best AUC model
            best_auc_ckpt_path = os.path.join(out_dir, f'best_auc_model_epoch_{epoch}.pt')
            torch.save(model.state_dict(), best_auc_ckpt_path)
            logger.info(f"Saved new best AUC model at epoch {epoch} with AUC: {best_auc:.4f}")

            # Remove previous best AUC model if it exists
            if best_auc_epoch is not None:
                old_best_path = os.path.join(out_dir, f'best_auc_model_epoch_{best_auc_epoch}.pt')
                if os.path.exists(old_best_path):
                    os.remove(old_best_path)
                    logger.info(f"Removed previous best AUC model: {os.path.basename(old_best_path)}")
            
            # Update the best AUC epoch
            best_auc_epoch = epoch
        else:
            epochs_without_improvement += 1
            logger.info(f"No improvement in AUC for {epochs_without_improvement} epochs. Best AUC: {best_auc:.4f}")

        # Check if this is the best F1 model so far
        if val_metrics['f1'] > best_f1 + min_delta:
            best_f1 = val_metrics['f1']
            
            # Save new best F1 model
            best_f1_ckpt_path = os.path.join(out_dir, f'best_f1_model_epoch_{epoch}.pt')
            torch.save(model.state_dict(), best_f1_ckpt_path)
            logger.info(f"Saved new best F1 model at epoch {epoch} with F1: {best_f1:.4f}")

            # Remove previous best F1 model if it exists
            if best_f1_epoch is not None:
                old_best_path = os.path.join(out_dir, f'best_f1_model_epoch_{best_f1_epoch}.pt')
                if os.path.exists(old_best_path):
                    os.remove(old_best_path)
                    logger.info(f"Removed previous best F1 model: {os.path.basename(old_best_path)}")
            
            # Update the best F1 epoch
            best_f1_epoch = epoch

        # Early stopping check
        if epochs_without_improvement >= patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break

    writer.close()
    
    # Plot training history
    plt.figure(figsize=(15, 10))
    
    # Plot training and validation loss
    plt.subplot(2, 2, 1)
    plt.plot(training_history['train_loss'], label='Training Loss')
    plt.plot(training_history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot validation metrics
    plt.subplot(2, 2, 2)
    plt.plot(training_history['val_auc'], label='Validation AUC')
    plt.plot(training_history['val_f1'], label='Validation F1')
    plt.plot(training_history['val_accuracy'], label='Validation Accuracy')
    plt.title('Validation Metrics Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_history.png'))
    plt.close()

    return best_auc_epoch, best_auc, best_f1_epoch, best_f1

#=== Main: Single Experiment via CLI ===#
def main(args):
    # Unpack arguments
    num_tweets = args.num_tweets
    seq_len = args.seq_len
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr

    # Prepare output directory
    orig_meta_cols = ['retweet_count', 'favourite_count', 'followers_count', 'friends_count', 'statuses_count']
    orig_profile_cols = ['followers_count', 'friends_count', 'statuses_count']
    meta_cols = orig_meta_cols if args.use_meta else []
    profile_cols = orig_profile_cols if args.use_profile else []
    exp_name = f"{args.aggregator}_meta_{args.use_meta}_prof_{args.use_profile}"
    out_dir = os.path.join('checkpoints', exp_name)
    os.makedirs(out_dir, exist_ok=True)

    # File logging
    file_handler = logging.FileHandler(os.path.join(out_dir, 'experiment.log'))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    logger.info(f"Starting experiment: {exp_name}")

    # Load data
    def get_balanced_samples(df, n_per_class=3):
        if n_per_class == -1:
            logger.info("Using all samples without balancing")
            return df
        # Get samples for each class
        class_0_samples = df[df['label'] == 0].sample(n=n_per_class, random_state=42)
        class_1_samples = df[df['label'] == 1].sample(n=n_per_class, random_state=42)
        # Combine the samples
        return pd.concat([class_0_samples, class_1_samples])

    train_df = get_balanced_samples(pd.read_csv(args.train_path), n_per_class=args.n_per_class)
    val_df = get_balanced_samples(pd.read_csv(args.val_path), n_per_class=args.n_per_class)
    test_df = get_balanced_samples(pd.read_csv(args.test_path), n_per_class=args.n_per_class)
    
    logger.info(f"Loaded balanced samples - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    logger.info(f"Class distribution in train set: {train_df['label'].value_counts().to_dict()}")

    tokenizer = AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base')

    # DataLoaders
    train_ds = UserTweetDataset(train_df, tokenizer, seq_len, num_tweets, meta_cols, profile_cols)
    val_ds   = UserTweetDataset(val_df,   tokenizer, seq_len, num_tweets, meta_cols, profile_cols)
    test_ds  = UserTweetDataset(test_df,  tokenizer, seq_len, num_tweets, meta_cols, profile_cols)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=True)

    # Model
    model = TweetHierarchicalModel(
        aggregator_type=args.aggregator,
        tweet_meta_dim=len(meta_cols),
        profile_dim=len(profile_cols)
    )

    # Log graph to TensorBoard
    sample_batch = next(iter(train_loader))
    writer_graph = SummaryWriter(log_dir=os.path.join(out_dir, 'runs'))
    # Attempt to trace graph on CPU to avoid MPS placeholder errors
    try:
        cpu_device = torch.device('cpu')
        orig_mps = torch.backends.mps.is_available
        torch.backends.mps.is_available = lambda: False
        model_cpu = TweetHierarchicalModel(
            aggregator_type=args.aggregator,
            tweet_meta_dim=len(meta_cols),
            profile_dim=len(profile_cols)
        ).to(cpu_device)
        torch.backends.mps.is_available = orig_mps
        inputs = [t.to(cpu_device) for t in sample_batch[:-1]]  # exclude labels
        writer_graph.add_graph(model_cpu, tuple(inputs))
        writer_graph.close()
        logger.info("Model graph successfully added to TensorBoard")
    except Exception as e:
        torch.backends.mps.is_available = orig_mps
        logger.warning(f"Could not log graph to TensorBoard: {e}")

    # === Check for existing checkpoint to resume from ===
    ckpt_paths = sorted(glob.glob(os.path.join(out_dir, 'model_epoch_*.pt')))

    # sort by epoch number
    ckpt_paths.sort(key=lambda x: int(re.search(r'_(\d+)\.pt$', x).group(1)))
    if ckpt_paths:
        last_ckpt = ckpt_paths[-1]  # Get the most recent checkpoint
        model.load_state_dict(torch.load(last_ckpt))
        m = re.search(r'model_epoch_(\d+)\.pt', last_ckpt)
        start_epoch = int(m.group(1)) + 1 if m else 1
        logger.info(f"Found checkpoint '{os.path.basename(last_ckpt)}'; resuming from epoch {start_epoch}")
    else:
        start_epoch = 1
        logger.info("No checkpoint found; starting training from epoch 1")

    # === Resume training for `epochs` more epochs ===
    best_auc_epoch, best_auc, best_f1_epoch, best_f1 = train_model(model, train_loader, val_loader, start_epoch, epochs, lr, out_dir, exp_name)

    # === After training, load the best checkpoint for evaluation ===
    best_auc_ckpts = sorted(glob.glob(os.path.join(out_dir, 'best_auc_model_epoch_*.pt')))
    best_f1_ckpts = sorted(glob.glob(os.path.join(out_dir, 'best_f1_model_epoch_*.pt')))

    # sort as numeric for correct order
    best_auc_ckpts = sorted(best_auc_ckpts, key=lambda x: int(re.search(r'best_auc_model_epoch_(\d+)\.pt', x).group(1)))
    best_f1_ckpts = sorted(best_f1_ckpts, key=lambda x: int(re.search(r'best_f1_model_epoch_(\d+)\.pt', x).group(1)))

    # Evaluate best AUC model
    if best_auc_ckpts:
        model.load_state_dict(torch.load(best_auc_ckpts[-1]))
        logger.info(f"Loaded best AUC model from {os.path.basename(best_auc_ckpts[-1])} for final evaluation")
        model.eval()

        # Evaluation
        logger.info("Evaluating best AUC model on validation and test sets")
        val_metrics_auc = eval_metrics(val_loader, model)
        test_metrics_auc = eval_metrics(test_loader, model)

        # Log final metrics
        writer = SummaryWriter(log_dir=os.path.join(out_dir, 'runs'))
        for split, metrics in [('val', val_metrics_auc), ('test', test_metrics_auc)]:
            logger.info(f"\n{split.upper()} SET METRICS (Best AUC Model):")
            for metric_name, metric_value in metrics.items():
                if metric_name != 'confusion_matrix':
                    logger.info(f"{metric_name}: {metric_value:.4f}")
                    # Log final metrics to TensorBoard
                    if split == 'test':
                        writer.add_scalar(f'{split}_auc_model/{metric_name}', metric_value, epochs)
            logger.info(f"Confusion Matrix:\n{metrics['confusion_matrix']}")
            
            # Save confusion matrix plot with experiment configuration
            plt.figure(figsize=(10, 8))
            plot_confusion_matrix(metrics['confusion_matrix'], exp_name + " (Best AUC Model)")
            plt.savefig(os.path.join(out_dir, f'{split}_confusion_matrix_auc.png'))
            plt.close()

    # Evaluate best F1 model
    if best_f1_ckpts:
        model.load_state_dict(torch.load(best_f1_ckpts[-1]))
        logger.info(f"Loaded best F1 model from {os.path.basename(best_f1_ckpts[-1])} for final evaluation")
        model.eval()

        # Evaluation
        logger.info("Evaluating best F1 model on validation and test sets")
        val_metrics_f1 = eval_metrics(val_loader, model)
        test_metrics_f1 = eval_metrics(test_loader, model)

        # Log final metrics
        for split, metrics in [('val', val_metrics_f1), ('test', test_metrics_f1)]:
            logger.info(f"\n{split.upper()} SET METRICS (Best F1 Model):")
            for metric_name, metric_value in metrics.items():
                if metric_name != 'confusion_matrix':
                    logger.info(f"{metric_name}: {metric_value:.4f}")
                    # Log final metrics to TensorBoard
                    if split == 'test':
                        writer.add_scalar(f'{split}_f1_model/{metric_name}', metric_value, epochs)
            logger.info(f"Confusion Matrix:\n{metrics['confusion_matrix']}")
            
            # Save confusion matrix plot with experiment configuration
            plt.figure(figsize=(10, 8))
            plot_confusion_matrix(metrics['confusion_matrix'], exp_name + " (Best F1 Model)")
            plt.savefig(os.path.join(out_dir, f'{split}_confusion_matrix_f1.png'))
            plt.close()

    writer.close()

    # Save results
    res = pd.DataFrame([{
        'experiment': exp_name,
        'aggregator': args.aggregator,
        'use_meta': args.use_meta,
        'use_profile': args.use_profile,
        # Best AUC model metrics
        **{f'val_auc_model_{k}': v for k, v in val_metrics_auc.items() if k != 'confusion_matrix'},
        **{f'test_auc_model_{k}': v for k, v in test_metrics_auc.items() if k != 'confusion_matrix'},
        # Best F1 model metrics
        **{f'val_f1_model_{k}': v for k, v in val_metrics_f1.items() if k != 'confusion_matrix'},
        **{f'test_f1_model_{k}': v for k, v in test_metrics_f1.items() if k != 'confusion_matrix'}
    }])
    res.to_csv(
        'experiment_results.csv',
        mode='a',
        header=not os.path.exists('experiment_results.csv'),
        index=False
    )
    logger.info("Saved experiment results to experiment_results.csv")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run TweetHierarchicalModel experiment.")
    parser.add_argument('--aggregator', choices=['mean', 'max', 'attention', 'conv', 'bilstm'], required=True)
    parser.add_argument('--use_meta', action='store_true', help='Include tweet-level metadata')
    parser.add_argument('--use_profile', action='store_true', help='Include user profile features')
    parser.add_argument('--train_path', type=str, default='data/train.csv.bz2')
    parser.add_argument('--val_path', type=str, default='data/val.csv.bz2')
    parser.add_argument('--test_path', type=str, default='data/test.csv.bz2')
    parser.add_argument('--num_tweets', type=int, default=50)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20,
                        help="Number of additional epochs to train (resumes if checkpoint found)")
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--n_per_class', type=int, default=-1,
                        help="Number of samples per class for balancing (set -1 for no balancing)")
    args = parser.parse_args()
    main(args)