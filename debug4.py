#!/usr/bin/env python3
"""Deep debug to find the issue"""

import torch
from train import GrammarScoringModel

model = GrammarScoringModel(d_model=256)

# Check specific parameters
print("Testing numel...")
params = list(model.parameters())
print(f"Number of params: {len(params)}")

# Try different approaches
print("\nApproach 1: list comprehension")
try:
    trainable = sum([p.numel() for p in params if p.requires_grad])
    print(f"  Trainable: {trainable:,}")
except Exception as e:
    print(f"  Error: {e}")

print("\nApproach 2: generator with explicit calling")
try:
    trainable = sum(p.numel() for p in params if p.requires_grad)
    print(f"  Trainable: {trainable:,}")
except Exception as e:
    print(f"  Error: {e}")

print("\nApproach 3: manual loop")
try:
    trainable = 0
    for p in params:
        if p.requires_grad:
            trainable += p.numel()
    print(f"  Trainable: {trainable:,}")
except Exception as e:
    print(f"  Error: {e}")

# Check if there are any methods masquerading as parameters
print("\nChecking for methods in parameters():")
for i, p in enumerate(params[:5]):
    print(f"  params[{i}] = {type(p)}, requires_grad={p.requires_grad}")
    n = p.numel()
    print(f"    numel() = {n}, type = {type(n)}")
