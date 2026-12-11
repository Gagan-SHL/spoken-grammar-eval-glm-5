#!/usr/bin/env python3
"""Debug test to find exact issue"""

import traceback
from train import GrammarScoringModel, count_parameters

print("Creating model...")
try:
    model = GrammarScoringModel(d_model=256)
    print("Model created successfully!")

    print("\nCounting parameters...")
    trainable, frozen = count_parameters(model)
    print(f"  Trainable: {trainable:,}")
    print(f"  Frozen: {frozen:,}")
except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
