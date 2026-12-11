#!/usr/bin/env python3
"""Check the actual code in train.py"""

# Read and print lines around the error
with open("/train.py", "r") as f:
    lines = f.readlines()
    for i, line in enumerate(lines[505:515], start=506):
        print(f"{i}: {line}", end="")
