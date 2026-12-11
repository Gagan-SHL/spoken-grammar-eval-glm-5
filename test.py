#!/usr/bin/env python3
"""
Spoken Grammar Scoring - Testing/Inference Script
Loads checkpoint and generates predictions.
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torchaudio
from transformers import Wav2Vec2Model, BertModel, BertTokenizer
from scipy.stats import pearsonr


# =============================================================================
# MODEL COMPONENTS (Same as train.py)
# =============================================================================

class WeightedLayerCombination(nn.Module):
    """Learnable softmax-weighted sum over encoder hidden layers."""
    def __init__(self, num_layers):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, all_hidden_states):
        weights = F.softmax(self.layer_weights, dim=0)
        stacked = torch.stack(all_hidden_states, dim=0)
        weighted = (weights.view(-1, 1, 1, 1) * stacked).sum(dim=0)
        return weighted


class MaskedAttentionPooling(nn.Module):
    """Masked attention pooling: learnable query attends to sequence."""
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.scale = d_model ** -0.5

    def forward(self, x, mask=None):
        batch_size = x.shape[0]
        query = self.query.expand(batch_size, -1, -1)
        attn = torch.bmm(query, x.transpose(1, 2)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, x).squeeze(1)
        return out


class CrossModalAttention(nn.Module):
    """Cross-modal attention: text tokens attend to audio frames."""
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, text_seq, audio_seq, audio_mask=None):
        key_padding_mask = ~audio_mask if audio_mask is not None else None
        attn_out, _ = self.cross_attn(
            query=text_seq,
            key=audio_seq,
            value=audio_seq,
            key_padding_mask=key_padding_mask
        )
        out = self.norm(text_seq + attn_out)
        return out


class GatedFusion(nn.Module):
    """Three-way gated fusion of audio, text, and cross-modal vectors."""
    def __init__(self, d_model):
        super().__init__()
        self.gate_proj = nn.Linear(3 * d_model, 3 * d_model)

    def forward(self, a, t, c):
        concat = torch.cat([a, t, c], dim=-1)
        gate_logits = self.gate_proj(concat)
        gate_logits = gate_logits.view(-1, 3, a.shape[-1])
        gates = F.softmax(gate_logits, dim=1)
        stacked = torch.stack([a, t, c], dim=1)
        fused = (gates * stacked).sum(dim=1)
        return fused


class GrammarScoringModel(nn.Module):
    """Two-stream model: wav2vec2 (audio) + BERT (text) with cross-modal attention."""
    def __init__(self, d_model=256, wav2vec2_model='facebook/wav2vec2-base-960h',
                 bert_model='bert-base-uncased', freeze_encoders=True):
        super().__init__()

        # Audio encoder
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_model)
        self.wav2vec2_hidden = self.wav2vec2.config.hidden_size
        self.num_wav2vec2_layers = self.wav2vec2.config.num_hidden_layers + 1

        if freeze_encoders:
            for param in self.wav2vec2.parameters():
                param.requires_grad = False

        self.audio_layer_combination = WeightedLayerCombination(self.num_wav2vec2_layers)
        self.audio_proj = nn.Linear(self.wav2vec2_hidden, d_model)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, batch_first=True
        )
        self.audio_pooling = MaskedAttentionPooling(d_model)

        # Text encoder
        self.bert = BertModel.from_pretrained(bert_model)
        self.bert_hidden = self.bert.config.hidden_size
        self.num_bert_layers = self.bert.config.num_hidden_layers + 1

        if freeze_encoders:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.text_layer_combination = WeightedLayerCombination(self.num_bert_layers)
        self.text_proj = nn.Linear(self.bert_hidden, d_model)
        self.text_gru = nn.GRU(d_model, d_model // 2, bidirectional=True, batch_first=True)

        # Pooling projection
        self.text_pool_proj = nn.Linear(d_model, d_model)

        # Cross-modal
        self.cross_modal = CrossModalAttention(d_model, num_heads=4)
        self.cross_pooling = MaskedAttentionPooling(d_model)

        # Fusion
        self.fusion = GatedFusion(d_model)

        # Scoring head
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 1)
        )

        self.d_model = d_model

    def get_audio_features(self, waveforms, audio_mask):
        batch_size = waveforms.shape[0]

        with torch.no_grad():
            outputs = self.wav2vec2(
                waveforms,
                attention_mask=audio_mask,
                output_hidden_states=True,
                return_dict=True
            )

        all_hidden = outputs.hidden_states
        combined = self.audio_layer_combination(all_hidden)
        audio_seq = self.audio_proj(combined)

        if audio_seq.shape[1] != audio_mask.shape[1]:
            seq_len = audio_seq.shape[1]
            valid_frames = audio_mask.sum(dim=1).float() / 320
            new_mask = torch.arange(seq_len, device=audio_seq.device).unsqueeze(0) < valid_frames.unsqueeze(1)
            audio_mask_for_attn = new_mask
        else:
            audio_mask_for_attn = audio_mask

        transformer_mask = ~audio_mask_for_attn
        audio_seq = self.audio_transformer(audio_seq, src_key_padding_mask=transformer_mask)
        audio_vec = self.audio_pooling(audio_seq, mask=audio_mask_for_attn)

        return audio_seq, audio_vec, audio_mask_for_attn

    def get_text_features(self, input_ids, attention_mask):
        batch_size = input_ids.shape[0]

        with torch.no_grad():
            outputs = self.bert(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

        all_hidden = outputs.hidden_states
        combined = self.text_layer_combination(all_hidden)
        text_seq = self.text_proj(combined)

        lengths = attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(
            text_seq, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.text_gru(packed)
        gru_out, _ = pad_packed_sequence(packed_out, batch_first=True)

        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_pool = (gru_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        gru_out_masked = gru_out.masked_fill(~attention_mask.unsqueeze(-1).bool(), float('-inf'))
        max_pool = gru_out_masked.max(dim=1)[0]
        pooled = mean_pool + max_pool  # (batch, d_model)
        text_vec = self.text_pool_proj(pooled)

        return gru_out, text_vec

    def forward(self, waveforms, audio_mask, input_ids, attention_mask):
        audio_seq, audio_vec, audio_mask_reduced = self.get_audio_features(waveforms, audio_mask)
        text_seq, text_vec = self.get_text_features(input_ids, attention_mask)
        cross_seq = self.cross_modal(text_seq, audio_seq, audio_mask_reduced)
        cross_vec = self.cross_pooling(cross_seq, mask=attention_mask.bool())
        fused = self.fusion(audio_vec, text_vec, cross_vec)
        score = self.mlp(fused).squeeze(-1)
        score = torch.clamp(score, min=1.0, max=5.0)
        return score


# =============================================================================
# DATASET (Simplified for testing)
# =============================================================================

class GrammarScoringTestDataset(Dataset):
    def __init__(self, csv_path, audio_dir, tokenizer, max_audio_sec=60, sample_rate=16000):
        self.df = pd.read_csv(csv_path)
        self.audio_dir = audio_dir
        self.tokenizer = tokenizer
        self.max_audio_sec = max_audio_sec
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = row['sample_id']
        audio_path = os.path.join(self.audio_dir, row['audio_path'])
        transcript = row['transcript']
        score = float(row['score'])

        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception:
            return None

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)

        max_samples = int(self.max_audio_sec * self.sample_rate)
        if waveform.shape[0] > max_samples:
            waveform = waveform[:max_samples]

        encoding = self.tokenizer(
            transcript,
            return_tensors='pt',
            padding=False,
            truncation=True,
            max_length=512
        )

        return {
            'sample_id': sample_id,
            'waveform': waveform,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'score': torch.tensor(score, dtype=torch.float32),
            'audio_len': waveform.shape[0],
            'original_index': idx
        }


def collate_fn(batch):
    batch = [item for item in batch if item is not None]

    if len(batch) == 0:
        return None

    # Keep track of original indices for ordering
    original_indices = [item['original_index'] for item in batch]

    audio_lengths = [item['waveform'].shape[0] for item in batch]
    max_audio_len = max(audio_lengths)

    padded_audio = torch.zeros(len(batch), max_audio_len)
    audio_mask = torch.zeros(len(batch), max_audio_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        audio_len = item['waveform'].shape[0]
        padded_audio[i, :audio_len] = item['waveform']
        audio_mask[i, :audio_len] = True

    input_ids = [item['input_ids'] for item in batch]
    attention_masks = [item['attention_mask'] for item in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_masks = torch.nn.utils.rnn.pad_sequence(attention_masks, batch_first=True, padding_value=0)

    scores = torch.stack([item['score'] for item in batch])
    sample_ids = [item['sample_id'] for item in batch]

    return {
        'sample_ids': sample_ids,
        'waveforms': padded_audio,
        'audio_mask': audio_mask,
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'scores': scores,
        'original_indices': original_indices
    }


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(predictions, targets):
    predictions = np.array(predictions)
    targets = np.array(targets)

    pearson, _ = pearsonr(predictions, targets)
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    return pearson, rmse


# =============================================================================
# MAIN TEST FUNCTION
# =============================================================================

def test(args):
    device = torch.device('cpu')

    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)

    # Create dataset
    test_dataset = GrammarScoringTestDataset(
        csv_path=args.test_csv,
        audio_dir=args.audio_dir,
        tokenizer=tokenizer,
        max_audio_sec=args.max_audio_sec
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Preserve order!
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )

    # Load model
    model = GrammarScoringModel(
        d_model=args.d_model,
        wav2vec2_model=args.wav2vec2_model,
        bert_model=args.bert_model,
        freeze_encoders=True
    )

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Best validation RMSE: {checkpoint.get('best_val_rmse', 'unknown'):.4f}")

    # Evaluate
    all_predictions = []
    all_scores = []
    all_sample_ids = []
    all_indices = []

    with torch.no_grad():
        for batch in test_loader:
            if batch is None:
                continue

            waveforms = batch['waveforms'].to(device)
            audio_mask = batch['audio_mask'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            scores = batch['scores']
            sample_ids = batch['sample_ids']
            original_indices = batch['original_indices']

            predictions = model(waveforms, audio_mask, input_ids, attention_mask)

            all_predictions.extend(predictions.cpu().numpy().tolist())
            all_scores.extend(scores.numpy().tolist())
            all_sample_ids.extend(sample_ids)
            all_indices.extend(original_indices)

    # Sort by original index to preserve file order
    results = list(zip(all_sample_ids, all_scores, all_predictions, all_indices))
    results.sort(key=lambda x: x[3])  # Sort by original index

    sorted_sample_ids = [r[0] for r in results]
    sorted_scores = [r[1] for r in results]
    sorted_predictions = [r[2] for r in results]

    # Compute metrics
    pearson, rmse = compute_metrics(sorted_predictions, sorted_scores)

    print(f"\nTest Metrics:")
    print(f"  Pearson Correlation: {pearson:.4f}")
    print(f"  RMSE: {rmse:.4f}")

    # Write predictions to CSV
    results_df = pd.DataFrame({
        'sample_id': sorted_sample_ids,
        'true_score': sorted_scores,
        'predicted_score': sorted_predictions
    })

    results_df.to_csv(args.output_csv, index=False)
    print(f"\nPredictions saved to {args.output_csv}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Grammar Score Testing/Inference')

    # Data
    parser.add_argument('--test_csv', type=str, required=True, help='Path to test CSV')
    parser.add_argument('--audio_dir', type=str, required=True, help='Directory containing audio files')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_csv', type=str, default='preds.csv', help='Output predictions CSV')

    # Model
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--wav2vec2_model', type=str, default='facebook/wav2vec2-base-960h')
    parser.add_argument('--bert_model', type=str, default='bert-base-uncased')
    parser.add_argument('--max_audio_sec', type=int, default=60)

    # System
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)

    args = parser.parse_args()

    test(args)
