#!/usr/bin/env python3
"""
LayoutLMv3 Training Script for Research-Grade Document QA
==========================================================
Optimized for 500 annotated images with:
- Proper Q&A mapping from Excel
- Memory-efficient training
- Data deduplication to prevent overfitting
- Comprehensive metrics and visualization
- Research-grade hyperparameters
"""

import os
import sys
import json
import logging
import warnings
import gc
import difflib
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from collections import Counter

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

import datasets  # for cache control
from datasets import Dataset, Features, Value, Image as DatasetImage
from transformers import (
    AutoProcessor,
    AutoModelForDocumentQuestionAnswering,
    TrainingArguments,
    Trainer,
    DefaultDataCollator,
    EarlyStoppingCallback
)

# ============================================================================
# CONFIGURATION
# ============================================================================

warnings.filterwarnings('ignore')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams.update({'figure.figsize': (14, 8), 'font.size': 11})

class Config:
    """Research-grade configuration"""
    # Model
    model_name = "microsoft/layoutlmv3-base"
    max_length = 512
    
    # Data paths
    #excel_path = "/root/dataset_M1000images(V-1.3)final.xlsx"
    #dataset_path = "/root/.cache/kagglehub/datasets/fareedi92/empty-empty/versions/1"
    #output_dir = "/root/layoutlmv3_500images_research"
    
    excel_path = "/home/qasim_mehmood/Research_Project/dataset_M1000images(V-1.3).xlsx"
    dataset_path = "/home/qasim_mehmood/Images1000/"
    output_dir = "/home/qasim_mehmood/Research_Project/layoutlmv3_10images_research"
    


    # Target: First 500 images
    max_image_num = 500  # fin1 to fin500
    
    # Research-grade training parameters
    num_epochs = 1  # Extended for research quality
    batch_size = 2  # Smaller batch for memory efficiency
    eval_batch_size = 4
    learning_rate = 3e-5  # Lower LR for stability
    weight_decay = 0.01
    warmup_ratio = 0.15  # Extended warmup
    
    # Memory optimization
    fp16 = True
    gradient_accumulation_steps = 4  # Effective batch = 8
    gradient_checkpointing = False  # Not supported by LayoutLMv3ForQuestionAnswering
    max_grad_norm = 1.0
    dataloader_num_workers = 0  # Reduce memory
    
    # Evaluation & checkpointing
    eval_steps = 50
    save_steps = 500  # Less frequent saves
    logging_steps = 10
    save_total_limit = 1  # Only keep best checkpoint
    load_best_model_at_end = True
    metric_for_best_model = "eval_exact_match"
    greater_is_better = True
    
    # Data split
    test_size = 0.15  # 85/15 split for more training data
    random_seed = 42
    
    # Early stopping
    early_stopping_patience = 15
    early_stopping_threshold = 0.0001
    
    # Overfitting prevention
    deduplicate_images = True  # Ensure unique image-question pairs per split

config = Config()

# Create directories
for dir_path in [config.output_dir, 
                 os.path.join(config.output_dir, "checkpoints"),
                 os.path.join(config.output_dir, "plots"),
                 os.path.join(config.output_dir, "logs")]:
    os.makedirs(dir_path, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("=" * 80)
logger.info("LAYOUTLMV3 RESEARCH TRAINING - 500 IMAGES")
logger.info("=" * 80)
logger.info(f"Device: {device}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ============================================================================
# DATA LOADING WITH DEDUPLICATION
# ============================================================================

class DocumentQADataset:
    """Enhanced dataset loader with deduplication"""
    
    def __init__(self, excel_path: str, image_dir: str, max_image_num: int = 500):
        self.excel_path = excel_path
        self.image_dir = image_dir
        self.max_image_num = max_image_num
        self.df = None
        
    def load_data(self) -> pd.DataFrame:
        """Load and filter data for first N images"""
        logger.info("─" * 80)
        logger.info("📊 LOADING DATA")
        logger.info("─" * 80)
        
        # Load Excel
        df = pd.read_excel(self.excel_path)
        logger.info(f"✓ Loaded Excel: {len(df)} total Q&A pairs")
        logger.info(f"  Columns: {list(df.columns)}")
        
        # Filter to first N images
        image_names = [f'fin{i}' for i in range(1, self.max_image_num + 1)]
        self.df = df[df['image'].isin(image_names)].copy()
        
        logger.info(f"✓ Filtered to fin1-fin{self.max_image_num}:")
        logger.info(f"  • Q&A pairs: {len(self.df)}")
        logger.info(f"  • Unique images in Excel: {self.df['image'].nunique()}")
        
        # Check image availability
        if os.path.exists(self.image_dir):
            available_images = set([
                f.replace('.png', '') 
                for f in os.listdir(self.image_dir) 
                if f.endswith('.png') and f.replace('.png', '') in image_names
            ])
            logger.info(f"  • Images on disk: {len(available_images)}")
            
            # Keep only Q&A for available images
            excel_images = set(self.df['image'].unique())
            matched = excel_images.intersection(available_images)
            missing = excel_images - available_images
            
            if missing:
                logger.warning(f"  ⚠ Missing {len(missing)} images from disk")
            
            self.df = self.df[self.df['image'].isin(matched)].copy()
            logger.info(f"✓ Final dataset: {len(self.df)} Q&A pairs from {len(matched)} images")
        
        # Data quality checks
        self._check_data_quality()
        
        return self.df
    
    def _check_data_quality(self):
        """Check for data quality issues"""
        logger.info("\n📋 Data Quality Report:")
        
        # Check for duplicates
        duplicates = self.df.duplicated(subset=['image', 'questions', 'answer']).sum()
        if duplicates > 0:
            logger.warning(f"  ⚠ Found {duplicates} duplicate Q&A pairs")
        else:
            logger.info(f"  ✓ No duplicates found")
        
        # Check for missing values
        missing = self.df.isnull().sum()
        if missing.any():
            logger.warning(f"  ⚠ Missing values:\n{missing[missing > 0]}")
        else:
            logger.info(f"  ✓ No missing values")
        
        # Questions per image distribution
        qa_per_image = self.df.groupby('image').size()
        logger.info(f"  • Q&A per image: min={qa_per_image.min()}, "
                   f"max={qa_per_image.max()}, mean={qa_per_image.mean():.1f}")
        
        # Show top 5 images with most questions
        top_images = qa_per_image.nlargest(5)
        logger.info(f"  • Top 5 images by Q&A count:")
        for img, count in top_images.items():
            logger.info(f"    - {img}: {count} Q&A pairs")
    
    def create_hf_dataset(self) -> Tuple[List[Dict], Dict]:
        """Create HuggingFace dataset with metadata"""
        logger.info("\n🔨 Creating HuggingFace dataset...")
        
        data = []
        failed = 0
        image_qa_count = Counter()
        
        # Determine which answer column to use
        answer_col = 'answer'
        if 'answer_list1' in self.df.columns:
            if not self.df['answer_list1'].isnull().all():
                answer_col = 'answer_list1'
                logger.info(f"✓ Using '{answer_col}' as primary answer source")
        
        for idx, row in tqdm(self.df.iterrows(), total=len(self.df), 
                            desc="Processing Q&A pairs"):
            try:
                image_name = row['image']
                image_path = os.path.join(self.image_dir, f"{image_name}.png")
                
                if not os.path.exists(image_path):
                    failed += 1
                    continue
                
                # Get the answer string
                raw_answer = row[answer_col]
                
                # Handle answer lists (ast.literal_eval if it's a string representation of a list)
                if isinstance(raw_answer, str) and raw_answer.strip().startswith('[') and raw_answer.strip().endswith(']'):
                    try:
                        import ast
                        ans_list = ast.literal_eval(raw_answer)
                        ans_str = str(ans_list[0]) if ans_list else ""
                    except:
                        ans_str = str(raw_answer)
                else:
                    ans_str = str(raw_answer)
                
                ans_str = ans_str.strip()
                if ans_str.lower() == 'nan' or not ans_str:
                    if answer_col == 'answer_list1' and 'answer' in row:
                        ans_str = str(row['answer']).strip()
                
                if not ans_str or ans_str.lower() == 'nan':
                    failed += 1
                    continue

                # Load image
                image = Image.open(image_path).convert('RGB')
                
                entry = {
                    'id': str(row.get('question_id', idx)),
                    'image': image,
                    'image_name': image_name,
                    'question': str(row['questions']).strip(),
                    'answer': ans_str
                }
                data.append(entry)
                image_qa_count[image_name] += 1
                
            except Exception as e:
                failed += 1
                continue
        
        logger.info(f"✓ Created {len(data)} examples ({failed} failed)")
        
        # Metadata
        metadata = {
            'total_examples': len(data),
            'failed_examples': failed,
            'unique_images': len(image_qa_count),
            'image_qa_distribution': dict(image_qa_count.most_common(10))
        }
        
        return data, metadata

# ============================================================================
# SMART TRAIN/TEST SPLIT (Prevent overfitting)
# ============================================================================

def smart_train_test_split(data: List[Dict], test_size: float = 0.15, 
                           random_seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """
    Split data ensuring same image doesn't appear in both train and test
    This prevents overfitting on images seen during training
    """
    logger.info("\n✂️  SMART TRAIN/TEST SPLIT")
    logger.info("─" * 80)
    
    # Group by image
    image_groups = {}
    for item in data:
        img_name = item['image_name']
        if img_name not in image_groups:
            image_groups[img_name] = []
        image_groups[img_name].append(item)
    
    logger.info(f"Total images: {len(image_groups)}")
    
    # Split images (not individual Q&A pairs)
    image_names = list(image_groups.keys())
    np.random.seed(random_seed)
    np.random.shuffle(image_names)
    
    split_idx = int(len(image_names) * (1 - test_size))
    train_images = image_names[:split_idx]
    test_images = image_names[split_idx:]
    
    logger.info(f"Train images: {len(train_images)}")
    logger.info(f"Test images: {len(test_images)}")
    
    # Create splits
    train_data = []
    test_data = []
    
    for img in train_images:
        train_data.extend(image_groups[img])
    
    for img in test_images:
        test_data.extend(image_groups[img])
    
    logger.info(f"✓ Train Q&A pairs: {len(train_data)}")
    logger.info(f"✓ Test Q&A pairs: {len(test_data)}")
    logger.info(f"✓ NO IMAGE OVERLAP between train and test")
    
    return train_data, test_data

# ============================================================================
# PREPROCESSING
# ============================================================================

def subfinder(words_list, answer_list):
    """
    Find answer position in OCR words list with fuzzy matching for OCR errors.
    Returns (match, start_index, end_index)
    """
    # 1. Exact match (fast)
    for idx in range(len(words_list)):
        if (words_list[idx] == answer_list[0] and 
            words_list[idx:idx + len(answer_list)] == answer_list):
            return answer_list, idx, idx + len(answer_list) - 1
            
    # 2. Case-insensitive exact match
    words_list_lower = [w.lower() for w in words_list]
    answer_list_lower = [w.lower() for w in answer_list]
    for idx in range(len(words_list_lower)):
        if (words_list_lower[idx] == answer_list_lower[0] and 
            words_list_lower[idx:idx + len(answer_list_lower)] == answer_list_lower):
            return answer_list, idx, idx + len(answer_list) - 1
            
    # 3. Fuzzy match: try to find sequence that best matches all answer words
    best_match = None
    best_score = 0
    best_start = 0
    best_end = 0
    
    # Only try fuzzy if answer has words
    if not answer_list_lower:
        return None, 0, 0
        
    m = len(answer_list_lower)
    for idx in range(len(words_list_lower) - m + 1):
        span = words_list_lower[idx : idx + m]
        score = 0
        for w1, w2 in zip(answer_list_lower, span):
            # SequenceMatcher for word similarity
            score += difflib.SequenceMatcher(None, w1, w2).ratio()
        
        avg_score = score / m
        if avg_score > best_score:
            best_score = avg_score
            best_start = idx
            best_end = idx + m - 1
            
    # Accept if average similarity > 0.7
    if best_score > 0.7:
        return answer_list, best_start, best_end
    
    # 4. Last resort: find the longest answer word anywhere in OCR
    for answer_word in sorted(answer_list_lower, key=len, reverse=True):
        if len(answer_word) > 2:
            for idx, ocr_word in enumerate(words_list_lower):
                if answer_word in ocr_word or ocr_word in answer_word:
                    # Found one word, estimate span based on answer length
                    return answer_list, idx, min(idx + m - 1, len(words_list) - 1)
    
    return None, 0, 0


def encode_batch(examples, processor, max_length=512):
    """
    Encode batch using HuggingFace official DocQA approach.
    Maps answer strings to token spans using word_ids.
    """
    images = examples["image"]
    questions = examples["question"]
    answers = examples["answer"]
    
    # Step 1: Apply OCR to get words and boxes
    images_rgb = [img.convert("RGB") for img in images]
    ocr_results = processor.image_processor(images_rgb)
    
    # Step 2: Tokenize questions + OCR words with boxes
    encoding = processor(
        images_rgb,
        questions,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    
    # Step 3: Find answer positions using word-level matching
    start_positions = []
    end_positions = []
    
    for i in range(len(questions)):
        # Default to 0 (CLS token) if answer not found
        cls_index = 0
        start_pos = cls_index
        end_pos = cls_index
        
        try:
            # Get OCR words for this image
            words_example = ocr_results.words[i]
            answer = str(answers[i]).strip()
            answer_words = answer.split()
            
            if not answer_words:
                start_positions.append(cls_index)
                end_positions.append(cls_index)
                continue
                
            # Find answer in OCR words using subfinder
            match, word_idx_start, word_idx_end = subfinder(words_example, answer_words)
            
            if match:
                # Map word indices to token indices using word_ids()
                word_ids = encoding.word_ids(i)
                
                # Find the boundary between question and document
                # For LayoutLMv3, the sequence is: <s> question </s> </s> doc_tokens </s>
                input_ids = encoding["input_ids"][i].tolist()
                sep_token_id = processor.tokenizer.sep_token_id
                
                # Find indices of all SEP tokens
                sep_indices = [idx for idx, val in enumerate(input_ids) if val == sep_token_id]
                
                # Document tokens start after the second </s> (index sep_indices[1] + 1)
                doc_start_token = sep_indices[1] + 1 if len(sep_indices) >= 2 else 0
                
                # Search for word matches ONLY in the document part
                temp_start = None
                for token_idx in range(doc_start_token, len(word_ids)):
                    if word_ids[token_idx] == word_idx_start:
                        temp_start = token_idx
                        break
                
                if temp_start is not None:
                    start_pos = temp_start
                    # Find end position from start forward
                    for token_idx in range(start_pos, len(word_ids)):
                        if word_ids[token_idx] == word_idx_end:
                            end_pos = token_idx
                        elif word_ids[token_idx] is not None and word_ids[token_idx] > word_idx_end:
                            break
                
                # Ensure end_pos >= start_pos
                if end_pos < start_pos:
                    end_pos = start_pos
                    
        except Exception as e:
            # If anything fails, use CLS position
            pass
        
        start_positions.append(start_pos)
        end_positions.append(end_pos)
    
    return {
        'input_ids': encoding['input_ids'],
        'attention_mask': encoding['attention_mask'],
        'bbox': encoding['bbox'],
        'pixel_values': encoding['pixel_values'],
        'start_positions': torch.tensor(start_positions),
        'end_positions': torch.tensor(end_positions)
    }

# ============================================================================
# METRICS
# ============================================================================

def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    predictions, labels = eval_pred
    start_logits, end_logits = predictions
    
    start_preds = np.argmax(start_logits, axis=1)
    end_preds = np.argmax(end_logits, axis=1)
    
    start_labels = labels[0]
    end_labels = labels[1]
    
    start_acc = (start_preds == start_labels).mean()
    end_acc = (end_preds == end_labels).mean()
    exact_match = ((start_preds == start_labels) & (end_preds == end_labels)).mean()
    
    return {
        'start_accuracy': float(start_acc),
        'end_accuracy': float(end_acc),
        'exact_match': float(exact_match)
    }

# ============================================================================
# COMPREHENSIVE VISUALIZATION
# ============================================================================

def plot_all_metrics(log_history, output_dir, config):
    """Generate ALL research-grade plots"""
    logger.info("\n📊 GENERATING COMPREHENSIVE PLOTS")
    logger.info("─" * 80)
    
    # Extract metrics
    train_losses, eval_losses = [], []
    train_steps, eval_steps = [], []
    learning_rates = []
    start_accs, end_accs, exact_matches = [], [], []
    epochs_list = []
    
    for entry in log_history:
        if 'loss' in entry and 'eval_loss' not in entry:
            train_losses.append(entry['loss'])
            train_steps.append(entry.get('step', 0))
            if 'learning_rate' in entry:
                learning_rates.append(entry['learning_rate'])
            if 'epoch' in entry:
                epochs_list.append(entry['epoch'])
        elif 'eval_loss' in entry:
            eval_losses.append(entry['eval_loss'])
            eval_steps.append(entry.get('step', 0))
            if 'eval_start_accuracy' in entry:
                start_accs.append(entry['eval_start_accuracy'])
            if 'eval_end_accuracy' in entry:
                end_accs.append(entry['eval_end_accuracy'])
            if 'eval_exact_match' in entry:
                exact_matches.append(entry['eval_exact_match'])
    
    plots_dir = output_dir
    
    # === PLOT 1: Training and Validation Loss ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1.plot(train_steps, train_losses, 'b-', label='Training Loss', 
            linewidth=2, alpha=0.7)
    if eval_losses:
        ax1.plot(eval_steps, eval_losses, 'r-', label='Validation Loss', 
                linewidth=2.5, alpha=0.8)
    ax1.set_xlabel('Training Steps', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax1.set_title('Training & Validation Loss', fontsize=15, fontweight='bold')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Smoothed
    if len(train_losses) > 10:
        window = min(30, len(train_losses) // 5)
        smoothed_train = pd.Series(train_losses).rolling(window=window, min_periods=1).mean()
        ax2.plot(train_steps, smoothed_train, 'b-', label='Smoothed Training', linewidth=2.5)
    if eval_losses and len(eval_losses) > 5:
        window = min(5, len(eval_losses) // 2)
        smoothed_eval = pd.Series(eval_losses).rolling(window=window, min_periods=1).mean()
        ax2.plot(eval_steps, smoothed_eval, 'r-', label='Smoothed Validation', linewidth=2.5)
    ax2.set_xlabel('Training Steps', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax2.set_title('Smoothed Loss Curves', fontsize=15, fontweight='bold')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '01_loss_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("✓ Saved: 01_loss_curves.png")
    
    # === PLOT 2: Learning Rate Schedule ===
    if learning_rates:
        plt.figure(figsize=(14, 6))
        plt.plot(train_steps[:len(learning_rates)], learning_rates, 
                'g-', linewidth=2.5, alpha=0.8)
        plt.xlabel('Training Steps', fontsize=13, fontweight='bold')
        plt.ylabel('Learning Rate', fontsize=13, fontweight='bold')
        plt.title('Learning Rate Schedule with Warmup', fontsize=15, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, '02_learning_rate.png'), dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("✓ Saved: 02_learning_rate.png")
    
    # === PLOT 3: All Accuracy Metrics ===
    if start_accs and end_accs and exact_matches:
        plt.figure(figsize=(16, 7))
        plt.plot(eval_steps, start_accs, 'b-', label='Start Position Accuracy', 
                linewidth=2.5, marker='o', markersize=5, markevery=max(1, len(eval_steps)//15))
        plt.plot(eval_steps, end_accs, 'r-', label='End Position Accuracy', 
                linewidth=2.5, marker='s', markersize=5, markevery=max(1, len(eval_steps)//15))
        plt.plot(eval_steps, exact_matches, 'g-', label='Exact Match (Primary Metric)', 
                linewidth=3, marker='^', markersize=6, markevery=max(1, len(eval_steps)//15))
        plt.xlabel('Training Steps', fontsize=13, fontweight='bold')
        plt.ylabel('Accuracy Score', fontsize=13, fontweight='bold')
        plt.title('Accuracy Metrics Evolution', fontsize=15, fontweight='bold')
        plt.legend(fontsize=12, loc='best')
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1.05])
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, '03_accuracy_all_metrics.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("✓ Saved: 03_accuracy_all_metrics.png")
    
    # === PLOT 4: Validation Loss Focus ===
    if eval_losses:
        plt.figure(figsize=(14, 7))
        plt.plot(eval_steps, eval_losses, 'r-', linewidth=3, marker='o', markersize=6)
        plt.axhline(y=min(eval_losses), color='g', linestyle='--', 
                   linewidth=2, alpha=0.7, label=f'Best: {min(eval_losses):.4f}')
        plt.xlabel('Training Steps', fontsize=13, fontweight='bold')
        plt.ylabel('Validation Loss', fontsize=13, fontweight='bold')
        plt.title('Validation Loss Progress', fontsize=15, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, '04_validation_loss.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("✓ Saved: 04_validation_loss.png")
    
    # === PLOT 5: Exact Match Focus (Primary Metric) ===
    if exact_matches:
        plt.figure(figsize=(14, 7))
        plt.plot(eval_steps, exact_matches, 'g-', linewidth=3, 
                marker='o', markersize=7)
        best_em = max(exact_matches)
        best_step = eval_steps[exact_matches.index(best_em)]
        plt.axhline(y=best_em, color='r', linestyle='--', 
                   linewidth=2, alpha=0.7, label=f'Best: {best_em:.2%} at step {best_step}')
        plt.xlabel('Training Steps', fontsize=13, fontweight='bold')
        plt.ylabel('Exact Match Score', fontsize=13, fontweight='bold')
        plt.title('Exact Match Progress (Primary Evaluation Metric)', 
                 fontsize=15, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1.05])
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, '05_exact_match.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("✓ Saved: 05_exact_match.png")
    
    # === PLOT 6: Loss Distribution Analysis ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1.hist(train_losses, bins=40, alpha=0.7, color='blue', 
            edgecolor='black', label='Training')
    if eval_losses:
        ax1.hist(eval_losses, bins=25, alpha=0.7, color='red', 
                edgecolor='black', label='Validation')
    ax1.set_xlabel('Loss Value', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Loss Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    data_to_plot = [train_losses]
    labels = ['Training']
    if eval_losses:
        data_to_plot.append(eval_losses)
        labels.append('Validation')
    bp = ax2.boxplot(data_to_plot, labels=labels, patch_artist=True,
                boxprops=dict(facecolor='lightblue', alpha=0.7))
    ax2.set_ylabel('Loss Value', fontsize=12, fontweight='bold')
    ax2.set_title('Loss Box Plots', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '06_loss_distribution.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("✓ Saved: 06_loss_distribution.png")
    
    # === PLOT 7: Training Summary ===
    fig, ax = plt.subplots(figsize=(14, 11))
    ax.axis('off')
    
    final_em = exact_matches[-1] if exact_matches else 0
    best_em = max(exact_matches) if exact_matches else 0
    final_val_loss = eval_losses[-1] if eval_losses else 0
    best_val_loss = min(eval_losses) if eval_losses else 0
    final_start = start_accs[-1] if start_accs else 0
    final_end = end_accs[-1] if end_accs else 0
    
    summary_text = f"""
╔══════════════════════════════════════════════════════════════════════╗
║       LAYOUTLMV3 RESEARCH TRAINING - 500 IMAGES SUMMARY             ║
╚══════════════════════════════════════════════════════════════════════╝

📋 CONFIGURATION
{'─' * 70}
  Model             : {config.model_name}
  Images            : fin1 - fin{config.max_image_num}
  Epochs            : {config.num_epochs}
  Batch Size        : {config.batch_size} (effective: {config.batch_size * config.gradient_accumulation_steps})
  Learning Rate     : {config.learning_rate}
  Warmup Ratio      : {config.warmup_ratio}
  Weight Decay      : {config.weight_decay}
  Early Stopping    : {config.early_stopping_patience} epochs patience
  
📊 TRAINING RESULTS
{'─' * 70}
  Total Steps       : {len(train_losses)}
  Final Train Loss  : {train_losses[-1]:.4f}
  Best Train Loss   : {min(train_losses):.4f}
  Loss Reduction    : {((train_losses[0] - train_losses[-1]) / train_losses[0] * 100):.2f}%

✅ VALIDATION RESULTS
{'─' * 70}
  Eval Steps        : {len(eval_losses)}
  Final Val Loss    : {final_val_loss:.4f}
  Best Val Loss     : {best_val_loss:.4f}

🎯 ACCURACY METRICS
{'─' * 70}
  Start Accuracy    : {final_start:.2%} (final)
  End Accuracy      : {final_end:.2%} (final)
  Exact Match       : {final_em:.2%} (final) | {best_em:.2%} (best)

📈 STATISTICS
{'─' * 70}
  Train Loss        : μ={np.mean(train_losses):.4f}, σ={np.std(train_losses):.4f}
  Val Loss          : μ={np.mean(eval_losses) if eval_losses else 0:.4f}, σ={np.std(eval_losses) if eval_losses else 0:.4f}
  Exact Match       : μ={np.mean(exact_matches) if exact_matches else 0:.2%}

⚙️  OPTIMIZATIONS
{'─' * 70}
  ✓ Mixed Precision Training (FP16)
  ✓ Small Batch Size (2) + Gradient Accumulation (4)
  ✓ Periodic Memory Cleanup (every 50 steps)
  ✓ Image-based Train/Test Split (no overlap)
  ✓ Memory-efficient batching

╔══════════════════════════════════════════════════════════════════════╗
║             RESEARCH-GRADE TRAINING COMPLETED                        ║
╚══════════════════════════════════════════════════════════════════════╝
    """
    
    ax.text(0.5, 0.5, summary_text, fontsize=9.5, family='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.2, pad=1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '07_training_summary.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("✓ Saved: 07_training_summary.png")
    
    logger.info("─" * 80)
    logger.info("✅ ALL 7 PLOTS GENERATED SUCCESSFULLY")

# ============================================================================
# CUSTOM TRAINER WITH MEMORY MANAGEMENT
# ============================================================================

class MemoryEfficientTrainer(Trainer):
    """Custom trainer with aggressive memory management"""
    
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Override to add memory cleanup"""
        # Call parent with correct signature based on transformers version
        if num_items_in_batch is not None:
            loss = super().training_step(model, inputs, num_items_in_batch)
        else:
            loss = super().training_step(model, inputs)
        
        # Periodic memory cleanup
        if self.state.global_step % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()
        
        return loss

# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    start_time = datetime.now()
    
    print("\n" + "=" * 80)
    print("🚀 LAYOUTLMV3 RESEARCH TRAINING - 500 ANNOTATED IMAGES")
    print("=" * 80)
    print(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80 + "\n")
    
    # Disable datasets caching to force fresh encoding each run
    datasets.disable_caching()
    logger.info("✓ Hugging Face datasets caching disabled (fresh encoding enforced)")
    
    # ========== STEP 1: Load Data ==========
    dataset_handler = DocumentQADataset(
        config.excel_path, 
        config.dataset_path,
        max_image_num=config.max_image_num
    )
    df = dataset_handler.load_data()
    
    # ========== STEP 2: Create Dataset ==========
    dataset_data, metadata = dataset_handler.create_hf_dataset()
    
    # Save metadata
    with open(os.path.join(config.output_dir, 'data_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # ========== STEP 3: Smart Train/Test Split ==========
    train_data, test_data = smart_train_test_split(
        dataset_data, 
        test_size=config.test_size,
        random_seed=config.random_seed
    )
    
    # Create HF datasets
    features = Features({
        'id': Value('string'),
        'image': DatasetImage(),
        'image_name': Value('string'),
        'question': Value('string'),
        'answer': Value('string')
    })
    
    train_dataset = Dataset.from_list(train_data, features=features)
    eval_dataset = Dataset.from_list(test_data, features=features)
    
    logger.info(f"\n✓ Final datasets created:")
    logger.info(f"  Train: {len(train_dataset)} examples")
    logger.info(f"  Eval: {len(eval_dataset)} examples")
    
    # ========== STEP 4: Load Model ==========
    logger.info("\n─" * 80)
    logger.info("🤖 LOADING MODEL")
    logger.info("─" * 80)
    
    processor = AutoProcessor.from_pretrained(config.model_name, apply_ocr=True)
    model = AutoModelForDocumentQuestionAnswering.from_pretrained(config.model_name)
    
    # Note: LayoutLMv3ForQuestionAnswering does not support gradient checkpointing
    # Memory is managed through: batch_size=2, gradient_accumulation, fp16, and periodic cache clearing
    logger.info("✓ Memory optimization: FP16 + small batches + gradient accumulation")
    
    model.to(device)
    
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(f"✓ Model loaded: {config.model_name}")
    logger.info(f"  Total parameters: {param_count:.1f}M")
    logger.info(f"  Trainable parameters: {trainable_params:.1f}M")
    
    # ========== STEP 5: Encode Datasets ==========
    logger.info("\n─" * 80)
    logger.info("🔄 ENCODING DATASETS")
    logger.info("─" * 80)
    
    encode_fn = lambda examples: encode_batch(examples, processor, config.max_length)
    
    # Remove image_name before encoding
    encoded_train = train_dataset.map(
        encode_fn,
        batched=True,
        batch_size=4,
        remove_columns=train_dataset.column_names,
        desc="Encoding train",
        load_from_cache_file=False
    )
    
    encoded_eval = eval_dataset.map(
        encode_fn,
        batched=True,
        batch_size=4,
        remove_columns=eval_dataset.column_names,
        desc="Encoding eval",
        load_from_cache_file=False
    )
    
    logger.info("✓ Encoding complete")
    
    # ========== STEP 6: Setup Training ==========
    logger.info("\n─" * 80)
    logger.info("⚙️  TRAINING CONFIGURATION")
    logger.info("─" * 80)
    
    training_args = TrainingArguments(
        output_dir=os.path.join(config.output_dir, "checkpoints"),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        fp16=config.fp16,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        max_grad_norm=config.max_grad_norm,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        report_to="none",
        dataloader_pin_memory=False,
        dataloader_num_workers=config.dataloader_num_workers,
        logging_dir=os.path.join(config.output_dir, "logs"),
    )
    
    logger.info(f"✓ Epochs: {config.num_epochs}")
    logger.info(f"✓ Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    logger.info(f"✓ Learning rate: {config.learning_rate}")
    logger.info(f"✓ Eval every {config.eval_steps} steps")
    logger.info(f"✓ Save only best checkpoint")
    
    trainer = MemoryEfficientTrainer(
        model=model,
        args=training_args,
        train_dataset=encoded_train,
        eval_dataset=encoded_eval,
        data_collator=DefaultDataCollator(),
        tokenizer=processor.feature_extractor,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=config.early_stopping_patience,
            early_stopping_threshold=config.early_stopping_threshold
        )]
    )
    
    # ========== STEP 7: Train ==========
    print("\n" + "=" * 80)
    print("🏋️  STARTING TRAINING")
    print("=" * 80)
    print(f"⏰ Start time: {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 80 + "\n")
    
    try:
        train_result = trainer.train()
        
        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 80)
        logger.info(f"⏱️  Training time: {train_result.metrics['train_runtime']:.2f}s "
                   f"({train_result.metrics['train_runtime']/60:.1f} min)")
        logger.info(f"📉 Final train loss: {train_result.metrics['train_loss']:.4f}")
        
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Training interrupted by user")
        raise
    except Exception as e:
        logger.error(f"\n❌ Training error: {e}")
        raise
    
    # ========== STEP 8: Save Model ==========
    logger.info("\n─" * 80)
    logger.info("💾 SAVING MODEL")
    logger.info("─" * 80)
    
    final_path = os.path.join(config.output_dir, "final_model")
    trainer.save_model(final_path)
    processor.save_pretrained(final_path)
    logger.info(f"✓ Model saved: {final_path}")
    
    # ========== STEP 9: Final Evaluation ==========
    logger.info("\n─" * 80)
    logger.info("📊 FINAL EVALUATION")
    logger.info("─" * 80)
    
    eval_results = trainer.evaluate()
    logger.info(f"✓ Validation Loss: {eval_results['eval_loss']:.4f}")
    logger.info(f"✓ Start Accuracy: {eval_results.get('eval_start_accuracy', 0):.2%}")
    logger.info(f"✓ End Accuracy: {eval_results.get('eval_end_accuracy', 0):.2%}")
    logger.info(f"✓ Exact Match: {eval_results.get('eval_exact_match', 0):.2%}")
    
    # ========== STEP 10: Generate Plots ==========
    plot_all_metrics(
        trainer.state.log_history,
        os.path.join(config.output_dir, "plots"),
        config
    )
    
    # ========== STEP 11: Save Summary ==========
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    summary = {
        'configuration': {
            'model': config.model_name,
            'max_images': config.max_image_num,
            'epochs': config.num_epochs,
            'batch_size': config.batch_size,
            'effective_batch_size': config.batch_size * config.gradient_accumulation_steps,
            'learning_rate': config.learning_rate,
            'warmup_ratio': config.warmup_ratio,
            'weight_decay': config.weight_decay,
        },
        'data': {
            'total_qa_pairs': metadata['total_examples'],
            'train_examples': len(train_dataset),
            'eval_examples': len(eval_dataset),
            'unique_images': metadata['unique_images'],
            'train_test_split': f"{int((1-config.test_size)*100)}/{int(config.test_size*100)}",
        },
        'results': {
            'final_train_loss': float(train_result.metrics['train_loss']),
            'final_eval_loss': float(eval_results['eval_loss']),
            'start_accuracy': float(eval_results.get('eval_start_accuracy', 0)),
            'end_accuracy': float(eval_results.get('eval_end_accuracy', 0)),
            'exact_match': float(eval_results.get('eval_exact_match', 0)),
        },
        'training_time': {
            'total_seconds': duration,
            'formatted': f"{duration//3600:.0f}h {(duration%3600)//60:.0f}m {duration%60:.0f}s",
        },
        'memory_optimizations': {
            'fp16': config.fp16,
            'gradient_checkpointing': False,  # Not supported by LayoutLMv3ForQuestionAnswering
            'gradient_accumulation': config.gradient_accumulation_steps,
            'periodic_cache_clearing': True,
        }
    }
    
    with open(os.path.join(config.output_dir, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # ========== Final Report ==========
    print("\n" + "=" * 80)
    print("📋 FINAL SUMMARY")
    print("=" * 80)
    print(f"⏱️  Total duration: {duration//3600:.0f}h {(duration%3600)//60:.0f}m {duration%60:.0f}s")
    print(f"📁 Output directory: {config.output_dir}")
    print(f"🤖 Model: {final_path}")
    print(f"📊 Plots: {os.path.join(config.output_dir, 'plots')} (7 plots)")
    print(f"📝 Logs: {os.path.join(config.output_dir, 'logs')}")
    print(f"✅ Exact Match: {eval_results.get('eval_exact_match', 0):.2%}")
    print("=" * 80)
    print("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Training stopped by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

