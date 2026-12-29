"""Predict a leadfield for aligned tissue and electrode masks."""
import argparse
import torch
from brainlfnet.inference import predict, WEIGHTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tissue", required=True, help="RAS+ tissue labels (0–5)")
    parser.add_argument("--electrodes", required=True, help="Aligned 72-position cap labels")
    parser.add_argument("--valid-mask", help="Optional binary evaluation support")
    parser.add_argument("--only", nargs="+", help="Active names, e.g. C3 Fp2. Default: all 71")
    parser.add_argument("--checkpoint", default=WEIGHTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", required=True, help="New directory, must not already exist")
    print(predict(**vars(parser.parse_args())))
