# Setup script for Colab
print("Installing packages...")
import subprocess
subprocess.run(['pip', 'install', 'torch', 'torchaudio', 'transformers', 'scipy', 'pandas', 'numpy', '--quiet'])
print("Packages installed successfully!")
