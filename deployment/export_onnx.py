"""Export MIEU-M1-Nano Stage 1a (encode), 1.5 (conflict), and 1b (state_gate) to ONNX + INT8."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from mieu.memgate import (
    MemGateModel,
    ONNXMemGate,
    ONNXMemGateConflictWrapper,
    ONNXMemGateEncodeWrapper,
    ONNXMemGateStateWrapper,
)


def export_memgate_to_onnx(
    model: MemGateModel,
