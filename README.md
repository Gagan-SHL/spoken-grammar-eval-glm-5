# Spoken Grammar Scoring Model

A PyTorch pipeline for scoring the grammar of spoken English (1-5 scale) from audio clips and transcripts.

## Architecture

### Audio Stream
- **Encoder**: Pre-trained wav2vec 2.0 (frozen)
- **Layer Combination**: Learnable softmax-weighted sum over all 13 hidden layers
- **Projection**: Linear → d_model (256)
- **Temporal Processing**: 1 Transformer encoder layer (4 heads) with key padding mask
- **Pooling**: Masked attention pooling (learnable query)

### Text Stream
- **Encoder**: Pre-trained BERT (frozen)
- **Layer Combination**: Learnable softmax-weighted sum over all 13 hidden layers
- **Projection**: Linear → d_model (256)
- **Temporal Processing**: Bidirectional GRU with packed sequences
- **Pooling**: Masked mean + max pooling, projected to d_model

### Cross-Modal Attention
- Text tokens attend to audio frames (queries from text, keys/values from audio)
- Residual connection + LayerNorm
- Masked attention pooling

### Fusion
- Three-way gated fusion of audio (a), text (t), and cross-modal (c) vectors
- Per-dimension gates with softmax across sources (weights sum to 1 for each dimension)

### Scoring Head
- MLP: d_model → d_model//2 → 1
- Output clamped to [1.0, 5.0]

## Loss Function

Weighted sum of:
- L1 loss (MAE)
- MSE loss

Weights configurable via `--l1_weight` and `--mse_weight` command-line arguments (default: 0.5 each).

**Justification**: L1 loss is robust to outliers, while MSE penalizes larger errors more heavily. Equal weighting provides a balanced approach.

## Training Configuration

### Parameter Groups (4 groups)
1. **Sequence decay**: Sequence layers (projections, transformer, GRU, cross-attention) with weight decay, lr=1e-5
2. **Sequence no-decay**: Biases and LayerNorm in sequence layers, no weight decay, lr=1e-5
3. **Head decay**: Layer-weight scalars, gate, MLP head with weight decay, lr=1e-3
4. **Head no-decay**: Biases and layer-weight scalars (no weight decay), lr=1e-3

### Optimizer
- AdamW with weight decay 0.01
- Weight decay not applied to: biases, LayerNorm parameters, layer-weight scalars

### Learning Rate Schedule
- Linear warmup (10% of total steps)
- Cosine decay thereafter

### Data Augmentation (training only)
- Random gain: ±6 dB
- Additive Gaussian noise: SNR 15-30 dB
- Reproducible with seed

## Files

- `train.py`: Training script with all model classes and training loop
- `test.py`: Inference script for loading checkpoints and generating predictions

## Usage

### Training

```bash
python train.py \
    --train_csv path/to/train.csv \
    --val_csv path/to/val.csv \
    --audio_dir path/to/audio/files \
    --epochs 10 \
    --batch_size 4 \
    --lr_sequence 1e-5 \
    --lr_head 1e-3 \
    --l1_weight 0.5 \
    --mse_weight 0.5 \
    --num_workers 2 \
    --seed 42 \
    --checkpoint_path checkpoint.pt
```

### Testing

```bash
python test.py \
    --test_csv path/to/test.csv \
    --audio_dir path/to/audio/files \
    --checkpoint_path checkpoint.pt \
    --output_csv preds.csv
```

## Data Format

CSV files should contain:
- `sample_id`: Unique identifier for each sample
- `audio_path`: Path to the .wav file (relative to audio_dir)
- `transcript`: Text transcript of the audio
- `score`: Grammar score (integer 1-5)

## Verification Tests Passed

1. ✓ Model initialization and parameter counting
2. ✓ Parameter groups configuration (4 groups)
3. ✓ Forward pass with variable-length sequences
4. ✓ Augmentation reproducibility with seeding
5. ✓ Worker seeding for DataLoader reproducibility
6. ✓ Checkpoint save and load
7. ✓ Pearson correlation and RMSE computation
8. ✓ Invalid file handling (returns None, filtered by collate)
9. ✓ Variable length sequence handling with masking
10. ✓ Learning rate schedule (warmup + cosine decay)

## Model Size

- Frozen parameters: ~204M (wav2vec2 + BERT)
- Trainable Parameters: ~3M (with d_model=256)

## Notes

- Audio should be mono 16kHz .wav files
- Maximum audio duration configurable via `--max_audio_sec` (default: 60s)
- Computes on CPU only
- Dropout kept at 0.1 for regularization
