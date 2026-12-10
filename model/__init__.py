"""Member B deliverables: crop image classification models and utilities."""

import os

# Anaconda's MKL and PyTorch's bundled OpenMP runtime can both be loaded in
# this environment.  This must be set before importing torch.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
