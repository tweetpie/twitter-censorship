import os
import re
import argparse
import logging
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm.auto import tqdm
import importlib.util

# === Logging Setup ===
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


# === Helper Functions ===
def load_module_from_path(path):
    """
    Dynamically load a module from a file path.
    """
    spec = importlib.util.spec_from_file_location("train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_probabilities(loader, model, device):
    all_probs = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            input_ids, attn, meta, profile_ids, profile_attn, labels = batch
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            meta = meta.to(device)
            profile_ids = profile_ids.to(device)
            profile_attn = profile_attn.to(device)
            outputs = model(input_ids, attn, meta, profile_ids, profile_attn).squeeze()
            all_probs.append(outputs.cpu().numpy())
            all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def find_best_threshold(y_true, y_probs):
    best_thr = 0.0
    best_f1 = 0.0
    for thr in np.linspace(0, 1, 11)[1:-1]:
        preds = (y_probs > thr).astype(int)
        score = f1_score(y_true, preds)
        if score > best_f1:
            best_f1 = score
            best_thr = thr
    return best_thr, best_f1


# === Main ===
def main(args):
    # Load training definitions
    train_mod = load_module_from_path(args.train_script)
    TweetHierarchicalModel = train_mod.TweetHierarchicalModel
    UserTweetDataset = train_mod.UserTweetDataset

    # Prepare tokenizer
    tokenizer = AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base')
    logger.info('Loaded models')
    # Metadata and profile columns
    orig_meta_cols = ['retweet_count', 'favourite_count', 'followers_count', 'friends_count', 'statuses_count']
    orig_profile_cols = ['followers_count', 'friends_count', 'statuses_count']
    meta_cols = orig_meta_cols if args.use_meta else []
    profile_cols = orig_profile_cols if args.use_profile else []
    logger.info('Loading datasets')

    # Load datasets
    val_df = pd.read_csv(args.val_path)
    test_df = pd.read_csv(args.test_path)

    val_ds = UserTweetDataset(val_df, tokenizer, args.seq_len, args.num_tweets, meta_cols, profile_cols)
    test_ds = UserTweetDataset(test_df, tokenizer, args.seq_len, args.num_tweets, meta_cols, profile_cols)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    logger.info('Loaded datasets')

    # Device
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Initialize and load model
    model = TweetHierarchicalModel(
        aggregator_type=args.aggregator,
        tweet_meta_dim=len(meta_cols),
        profile_dim=len(profile_cols)
    )
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)

    logger.info('Model loaded and ready for inference')

    # Get validation probabilities and find best threshold
    y_val_probs, y_val = get_probabilities(val_loader, model, device)
    best_thr, best_val_f1 = find_best_threshold(y_val, y_val_probs)
    logger.info(f"Best validation threshold: {best_thr:.2f} → F1: {best_val_f1:.4f}")

    # Evaluate on test set
    y_test_probs, y_test = get_probabilities(test_loader, model, device)
    y_test_pred = (y_test_probs > best_thr).astype(int)
    test_f1 = f1_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred)
    logger.info(f"Test F1 @ {best_thr:.2f}: {test_f1:.4f}")
    logger.info(f"Test Precision @ {best_thr:.2f}: {test_precision:.4f}")
    logger.info(f"Test Recall @ {best_thr:.2f}: {test_recall:.4f}")

    # Output results
    results = {
        'best_threshold': best_thr,
        'val_f1': best_val_f1,
        'test_f1': test_f1,
        'test_precision': test_precision,
        'test_recall': test_recall
    }
    print("Inference Results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Inference for TweetHierarchicalModel: find best F1 threshold on val and evaluate on test.")
    parser.add_argument('--aggregator', choices=['mean', 'max', 'attention', 'conv', 'bilstm'], required=True)
    parser.add_argument('--use_meta', action='store_true', help='Include tweet-level metadata')
    parser.add_argument('--use_profile', action='store_true', help='Include user profile features')
    parser.add_argument('--val_path', type=str, default='data/val.csv.bz2')
    parser.add_argument('--test_path', type=str, default='data/test.csv.bz2')
    parser.add_argument('--train_script', type=str, default='3-withheld_classification_train.py',
                        help='Path to training script for module definitions')
    parser.add_argument('--ckpt', type=str, required=True, help='Path to model checkpoint (.pt)')
    parser.add_argument('--num_tweets', type=int, default=50)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()
    main(args)
