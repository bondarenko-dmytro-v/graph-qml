# The final command summarizes the results across all circuits for analysis.

# For baseline circuit "0": 30 parameter per layer!

# Experiment

BASE = "subgraph/node/data/datasets"

LAYERS_BY_TARGET = {
    15:  [4, 4, 4, 2, 2, 2, 5, 5, 5],
    30:  [7, 7, 7, 5, 5, 5, 10, 10, 10],
    60:  [15, 15, 15, 10, 10, 10, 20, 20, 20],
    90:  [22, 22, 22, 15, 15, 15, 30, 30, 30],
    120: [30, 30, 30, 20, 20, 20, 40, 40, 40],
}

MODEL_CONFIG = {
    "host": 6,
    "subgraph": 4,
    "layers": 10,
    "N": 0,
}

TRAIN_CONFIG = {
    "circuits": [
        #"1",
        #"2",
        "3",
        #"4",
        #"5",
        #"6",
        #"7",
        #"8",
        #"9"
    ],
    "target_params": 60,
    "find": "y",
    "epochs": 10,
    "samplings": 2,
    "train_data": 100,
    "train_file": "graph-6_subgraph-4_3000_iso_train.pt",
}

TEST_CONFIG = {
    "target_parameters": 60,
    "test_data": 2900,
    "test_file": "graph-6_subgraph-4_3000_iso_test.pt",
}

DATA_CONFIG = {
    "data_root": "subgraph/node/data/datasets",
}

OUTPUT_DIR = "subgraph/node/output/runs"
OUTPUT_NAME = 0

WANDB_CONFIG = {
    "enabled": True,
    "entity": "dmytro_bondarenko_phd",
}

"""

LAYERS = 10
QUBITS = 6
SUBSIZE = 4

N = 0

EPOCHS = 20
SAMPLINGS = 2
TRAIN_DATA = 100

# Analysis
TEST_DATA = 2900
TARGET_PARAMETERS = 60

# Paths, relative to the graph-qml project root
DATA_ROOT = "subgraph/node/data/datasets"
TRAIN_FILE = "graph-6_subgraph-4_3000_iso_train.pt"
TEST_FILE = "graph-6_subgraph-4_3000_iso_test.pt"
OUTPUT_ROOT = "subgraph/node/output/runs"
"""
