"""Frozen legacy representation and boundary geometry."""
from alignment_common.constants import FPS, MIN_UNIT_FRAMES
TARGET_FPS = 4.0
IMG = 384
PATCH = 16
GRID = IMG // PATCH
TOKENS_PER_FRAME = GRID * GRID
TUBELET = 2
NUM_FRAMES = 64
T_PRIME = NUM_FRAMES // TUBELET
N_TOKENS = T_PRIME * TOKENS_PER_FRAME
TAU = 0.05
K_T_MIN = 24
