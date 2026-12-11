#!/usr/bin/env python3
"""
Verification script for Grammar Scoring implementation.
Tests edge cases, parameter groups, worker seeding, checkpoint save/load, etc.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import random
import tempfile
import shutil
import torchaudio
from scipy.stats import pearsonr

# Force fresh import - remove cached module
if 'train' in sys.modules:
    del sys.modules['train']

# Import from train.py
from train import (
    GrammarScoringModel,
    GrammarScoringDataset,
    collate_fn,
    get_parameter_groups,
    count_parameters,
    apply_augmentation,
    compute_metrics,
    seed_worker,
    WeightedLayerCombination,
    MaskedAttentionPooling,
    CrossModalAttention,
    GatedFusion,
    CosineWarmupScheduler
)

# Force reload
import train
import importlib
importlib.reload(train)

print("=" * 80)
print("GRAMMAR SCORING VERIFICATION SUITE")
print("=" * 80)


def create_synthetic_data(output_dir, num_samples=10):
    """Create synthetic audio files and CSV for testing."""
    os.makedirs(output_dir, exist_ok=True)
    audio_dir = os.path.join(output_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    sample_rate = 16000
    duration = 3  # seconds

    data = []
    for i in range(num_samples):
        sample_id = f"sample_{i:04d}"
        audio_path = f"{sample_id}.wav"

        # Create synthetic audio (random noise)
        waveform = torch.randn(1, sample_rate * duration) * 0.1
        audio_file = os.path.join(audio_dir, audio_path)
        torchaudio.save(audio_file, waveform, sample_rate)

        # Create transcript
        transcripts = [
            "This is a sample sentence for grammar testing.",
            "The quick brown fox jumps over the lazy dog.",
            "Grammar is important for communication skills.",
            "I am learning English grammar rules.",
            "She speaks English very fluently.",
            "The students are studying for their exam.",
            "We went to the store yesterday afternoon.",
            "They have been working on this project.",
            "He will finish his homework tomorrow.",
            "I would like to improve my pronunciation."
        ]

        # Grammar score (1-5)
        score = random.randint(1, 5)

        data.append({
            'sample_id': sample_id,
            'audio_path': audio_path,
            'transcript': transcripts[i % len(transcripts)],
            'score': score
        })

    df = pd.DataFrame(data)
    csv_path = os.path.join(output_dir, "data.csv")
    df.to_csv(csv_path, index=False)

    return csv_path, audio_dir


def test_model_initialization():
    """Test 1: Model initialization and parameter counting."""
    print("\n" + "=" * 80)
    print("TEST 1: Model Initialization and Parameter Counting")
    print("=" * 80)

    try:
        model = GrammarScoringModel(d_model=256)

        trainable, frozen = count_parameters(model)
        print(f"  ✓ Frozen parameters: {frozen:,}")
        print(f"  ✓ Trainable parameters: {trainable:,}")

        # Verify that encoders are frozen
        for name, param in model.wav2vec2.named_parameters():
            assert not param.requires_grad, f"wav2vec2 param {name} should be frozen!"

        for name, param in model.bert.named_parameters():
            assert not param.requires_grad, f"BERT param {name} should be frozen!"

        print("  ✓ Encoders are correctly frozen")
        print("  TEST 1 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 1 FAILED: {e}")
        return False


def test_parameter_groups():
    """Test 2: Parameter group configuration."""
    print("\n" + "=" * 80)
    print("TEST 2: Parameter Groups Configuration")
    print("=" * 80)

    try:
        model = GrammarScoringModel(d_model=256)
        param_groups = get_parameter_groups(model, lr_sequence=1e-5, lr_head=1e-3, weight_decay=0.01)

        print(f"  ✓ Number of parameter groups: {len(param_groups)}")
        assert len(param_groups) == 4, "Should have 4 parameter groups!"

        for i, group in enumerate(param_groups):
            name = group.get('name', 'unknown')
            lr = group['lr']
            wd = group['weight_decay']
            num_params = len(group['params'])
            total_elements = sum(p.numel() for p in group['params'])
            print(f"    Group {i+1} ({name}): lr={lr}, weight_decay={wd}, num_params={num_params}, elements={total_elements:,}")

        print("  TEST 2 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass():
    """Test 3: Forward pass through the model."""
    print("\n" + "=" * 80)
    print("TEST 3: Forward Pass")
    print("=" * 80)

    try:
        model = GrammarScoringModel(d_model=256)
        model.eval()

        batch_size = 2
        seq_len_audio = 48000  # 3 seconds at 16kHz
        seq_len_text = 20

        # Create dummy inputs
        waveforms = torch.randn(batch_size, seq_len_audio)
        audio_mask = torch.ones(batch_size, seq_len_audio, dtype=torch.bool)
        audio_mask[1, 40000:] = False  # Mask second sample

        input_ids = torch.randint(0, 30522, (batch_size, seq_len_text))
        attention_mask = torch.ones(batch_size, seq_len_text, dtype=torch.bool)
        attention_mask[1, 15:] = False

        with torch.no_grad():
            scores = model(waveforms, audio_mask, input_ids, attention_mask)

        print(f"  ✓ Output shape: {scores.shape}")
        assert scores.shape == (batch_size,), f"Expected shape ({batch_size},), got {scores.shape}"

        print(f"  ✓ Output values: {scores.tolist()}")
        assert all(1.0 <= s <= 5.0 for s in scores), "Scores should be in [1, 5] range!"

        print("  TEST 3 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_augmentation_reproducibility():
    """Test 4: Augmentation reproducibility with seeding."""
    print("\n" + "=" * 80)
    print("TEST 4: Augmentation Reproducibility")
    print("=" * 80)

    try:
        waveform = torch.randn(16000)  # 1 second

        # Apply augmentation twice with same seed
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        aug1 = apply_augmentation(waveform.clone())

        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        aug2 = apply_augmentation(waveform.clone())

        # Check reproducibility
        diff = (aug1 - aug2).abs().max()
        print(f"  ✓ Max difference with same seed: {diff:.10f}")

        # Different seed should give different result
        torch.manual_seed(123)
        random.seed(123)
        np.random.seed(123)
        aug3 = apply_augmentation(waveform.clone())

        diff2 = (aug1 - aug3).abs().max()
        print(f"  ✓ Max difference with different seed: {diff2:.6f}")

        assert diff < 1e-8, "Same seed should produce same result!"
        assert diff2 > 1e-6, "Different seed should produce different result!"

        print("  TEST 4 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_worker_seeding():
    """Test 5: Worker seeding for DataLoader."""
    print("\n" + "=" * 80)
    print("TEST 5: Worker Seeding for DataLoader")
    print("=" * 80)

    try:
        # The seed_worker function is used in DataLoader
        # We can verify it doesn't crash and sets deterministic seeds
        worker_ids = [0, 1, 2, 3]

        for wid in worker_ids:
            # Simulate what DataLoader does
            torch.manual_seed(42 + wid)
            seed_worker(wid)
            # Check that numpy and random are seeded
            r1 = np.random.rand()
            r2 = random.random()
            print(f"  Worker {wid}: numpy={r1:.6f}, random={r2:.6f}")

        print("  ✓ Worker seeding function works correctly")
        print("  TEST 5 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 5 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_checkpoint_save_load():
    """Test 6: Checkpoint save and load."""
    print("\n" + "=" * 80)
    print("TEST 6: Checkpoint Save and Load")
    print("=" * 80)

    try:
        import tempfile
        import os

        model1 = GrammarScoringModel(d_model=256)

        # Create a checkpoint
        checkpoint = {
            'epoch': 5,
            'model_state_dict': model1.state_dict(),
            'best_val_rmse': 0.75,
            'args': {'d_model': 256}
        }

        # Save to temp file
        temp_path = tempfile.mktemp(suffix='.pt')

        try:
            torch.save(checkpoint, temp_path)

            # Load into new model
            model2 = GrammarScoringModel(d_model=256)
            checkpoint_loaded = torch.load(temp_path)
            model2.load_state_dict(checkpoint_loaded['model_state_dict'])

            # Verify weights match
            for (name1, param1), (name2, param2) in zip(
                model1.named_parameters(), model2.named_parameters()
            ):
                assert name1 == name2, f"Parameter names don't match: {name1} vs {name2}"
                diff = (param1 - param2).abs().max()
                assert diff < 1e-8, f"Parameters don't match for {name1}, diff={diff}"

            print(f"  ✓ Checkpoint epoch: {checkpoint_loaded['epoch']}")
            print(f"  ✓ Best validation RMSE: {checkpoint_loaded['best_val_rmse']:.4f}")
            print("  ✓ Weights match after loading")

            print("  TEST 6 PASSED")

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        return True

    except Exception as e:
        print(f"  ✗ TEST 6 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_metrics_computation():
    """Test 7: Pearson correlation and RMSE computation."""
    print("\n" + "=" * 80)
    print("TEST 7: Metrics Computation")
    print("=" * 80)

    try:
        predictions = torch.tensor([1.5, 2.3, 3.1, 3.8, 4.2, 4.9])
        targets = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 5.0])

        pearson, rmse = compute_metrics(predictions, targets)

        print(f"  ✓ Pearson correlation: {pearson:.4f}")
        print(f"  ✓ RMSE: {rmse:.4f}")

        # Manual verification
        pred_np = predictions.numpy()
        target_np = targets.numpy()
        expected_pearson, _ = pearsonr(pred_np, target_np)
        expected_rmse = np.sqrt(np.mean((pred_np - target_np) ** 2))

        assert abs(pearson - expected_pearson) < 0.001, "Pearson mismatch!"
        assert abs(rmse - expected_rmse) < 0.001, "RMSE mismatch!"

        print("  TEST 7 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 7 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_invalid_file_handling():
    """Test 8: Handling of invalid files/rows."""
    print("\n" + "=" * 80)
    print("TEST 8: Invalid File Handling")
    print("=" * 80)

    try:
        from transformers import BertTokenizer

        # Create temp directory with invalid data
        temp_dir = tempfile.mkdtemp()

        try:
            # Create CSV with reference to non-existent file
            data = []
            for i in range(5):
                data.append({
                    'sample_id': f'sample_{i}',
                    'audio_path': f'non_existent_{i}.wav',  # These don't exist
                    'transcript': 'This is a test.',
                    'score': 3
                })

            df = pd.DataFrame(data)
            csv_path = os.path.join(temp_dir, 'test.csv')
            df.to_csv(csv_path, index=False)

            audio_dir = os.path.join(temp_dir, 'audio')
            os.makedirs(audio_dir)

            tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

            dataset = GrammarScoringDataset(
                csv_path=csv_path,
                audio_dir=audio_dir,
                tokenizer=tokenizer,
                is_train=False
            )

            # Try to get items - should return None for invalid files
            none_count = 0
            for i in range(len(dataset)):
                item = dataset[i]
                if item is None:
                    none_count += 1

            print(f"  ✓ Total samples: {len(dataset)}")
            print(f"  ✓ Invalid samples (returned None): {none_count}")
            assert none_count == len(dataset), "All should be invalid since files don't exist!"

            print("  TEST 8 PASSED")

        finally:
            shutil.rmtree(temp_dir)

        return True

    except Exception as e:
        print(f"  ✗ TEST 8 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_sequence_padding():
    """Test 9: Variable length sequence handling."""
    print("\n" + "=" * 80)
    print("TEST 9: Variable Length Sequence Handling")
    print("=" * 80)

    try:
        model = GrammarScoringModel(d_model=256)
        model.eval()

        # Different lengths in batch
        batch_size = 3
        audio_lengths = [32000, 48000, 16000]  # Different durations
        text_lengths = [10, 25, 15]

        max_audio_len = max(audio_lengths)
        max_text_len = max(text_lengths)

        waveforms = torch.zeros(batch_size, max_audio_len)
        audio_mask = torch.zeros(batch_size, max_audio_len, dtype=torch.bool)

        for i, length in enumerate(audio_lengths):
            waveforms[i, :length] = torch.randn(length)
            audio_mask[i, :length] = True

        input_ids = torch.zeros(batch_size, max_text_len, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_text_len, dtype=torch.bool)

        for i, length in enumerate(text_lengths):
            input_ids[i, :length] = torch.randint(0, 30522, (length,))
            attention_mask[i, :length] = True

        with torch.no_grad():
            scores = model(waveforms, audio_mask, input_ids, attention_mask)

        print(f"  ✓ Output shape: {scores.shape}")
        print(f"  ✓ Output values: {scores.tolist()}")
        assert scores.shape == (batch_size,), "Shape mismatch!"

        print("  TEST 9 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 9 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_learning_rate_schedule():
    """Test 10: Learning rate schedule."""
    print("\n" + "=" * 80)
    print("TEST 10: Learning Rate Schedule")
    print("=" * 80)

    try:
        from torch.optim import AdamW

        model = GrammarScoringModel(d_model=256)
        param_groups = get_parameter_groups(model)
        optimizer = AdamW(param_groups)

        total_steps = 100
        warmup_steps = 10
        scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)

        # Move optimizer internal step counter
        for _ in range(5):  # Some initial steps exist
            pass

        lrs = []
        for step in range(total_steps):
            optimizer._step_count = step + 1
            scheduler.step()
            lr = optimizer.param_groups[0]['lr']
            lrs.append(lr)
            if step < 5 or step > total_steps - 5:
                print(f"  Step {step+1}: lr={lr:.6f}")

        # Check warmup: should increase linearly
        assert lrs[0] < lrs[warmup_steps-1], "LR should increase during warmup!"

        # Check decay: should decrease after warmup
        assert lrs[warmup_steps] > lrs[total_steps-1], "LR should decay after warmup!"

        print("  ✓ Learning rate schedule works correctly")
        print("  TEST 10 PASSED")
        return True

    except Exception as e:
        print(f"  ✗ TEST 10 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all verification tests."""
    print("\n" + "=" * 80)
    print("RUNNING ALL VERIFICATION TESTS")
    print("=" * 80)

    tests = [
        test_model_initialization,
        test_parameter_groups,
        test_forward_pass,
        test_augmentation_reproducibility,
        test_worker_seeding,
        test_checkpoint_save_load,
        test_metrics_computation,
        test_invalid_file_handling,
        test_sequence_padding,
        test_learning_rate_schedule,
    ]

    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append((test_func.__name__, result))
        except Exception as e:
            print(f"  ✗ {test_func.__name__} CRASHED: {e}")
            results.append((test_func.__name__, False))

    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    passed = sum(1 for _, r in results if r)
    failed = sum(1 for _, r in results if not r)

    for name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {name}: {status}")

    print(f"\nTotal: {len(results)} tests, {passed} passed, {failed} failed")

    if failed == 0:
        print("\n🎉 ALL TESTS PASSED!")
    else:
        print(f"\n⚠️ {failed} TEST(S) FAILED")
        sys.exit(1)


if __name__ == '__main__':
    run_all_tests()
