"""
Quantum Subgraph Identification Training Script

Main file used to run experiments using parameterized quantum circuits (PQC) for subgraph detection tasks.

Allows configuration of circuit architecture, subgraph size, training parameters, and dataset input.

Handles both standard and per-qubit evaluation modes,
saves predictions and targets as CSVs for further analysis.
"""

import math
import pathlib
import pandas as pd
import pennylane as qml
import torch

import json

from shared.circuit import build_subgraph_circuit
from .graph import performance_subgraph
from .node import performance_subgraph_node
from shared.directories import create_run_directory

from shared.utils import (
    get_metadata, 
    load_patterns_subgraph, 
    load_patterns_subgraph_per_qubit_train, 
    load_patterns_subgraph_isomorph_per_qubit_test
)

from subgraph.config import TRAIN_CONFIG, MODEL_CONFIG, TEST_CONFIG, BASE, OUTPUT_DIR, WANDB_CONFIG, OUTPUT_NAME
from subgraph.accuracy import *

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    metadata = get_metadata(device)
    with open(run_dir / "train_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    host = MODEL_CONFIG["host"]
    subgraph = MODEL_CONFIG["subgraph"]
    layers = MODEL_CONFIG["layers"]
    find = TRAIN_CONFIG["find"]
    epochs = TRAIN_CONFIG["epochs"]
    samplings = TRAIN_CONFIG["samplings"]

    run_params = [host, subgraph, layers, epochs, samplings]
    run_dir = create_run_directory(OUTPUT_DIR, run_params)

    base = pathlib.Path(BASE)

    weight_shapes: dict[str, tuple[int, ...]] = {}

    host = MODEL_CONFIG["host"]
    subgraph = MODEL_CONFIG["subgraph"]
    layers = MODEL_CONFIG["layers"]
    find = TRAIN_CONFIG["find"]
    epochs = TRAIN_CONFIG["epochs"]
    samplings = TRAIN_CONFIG["samplings"]

    dataset_train = (
    load_patterns_subgraph_per_qubit_train(
        base / TRAIN_CONFIG["train_file"], host, subgraph
    )
    if find == "y"
    else load_patterns_subgraph(
        base / TRAIN_CONFIG["train_file"], host, subgraph
    )
)

    dataset_test = (
        load_patterns_subgraph_isomorph_per_qubit_test(
            base / TEST_CONFIG["test_file"], host, subgraph
        )
        if find == "y"
        else load_patterns_subgraph(
            base / TEST_CONFIG["test_file"], host, subgraph
        )
    )

    for circuit_id in TRAIN_CONFIG["circuits"]:

        # build the circuit
        weight_shapes, circ, approach = build_subgraph_circuit(
            circuit_id, 
            layers, 
            host, 
            subgraph, 
            find
            )

        # create circuit's output directory
        approach_output = run_dir / f"approach_{approach}"
        approach_output.mkdir(parents=True, exist_ok=False)

        n_parameters = sum(math.prod(shape) for shape in weight_shapes.values())
        print("Number of parameters: ", n_parameters)

        # map to a quantum interface
        dev = qml.device("default.qubit", wires=host+subgraph)
        qnode = qml.QNode(circ, device=dev, interface="torch")

        torch.manual_seed(123)

        predictions, targets, weights = (
            performance_subgraph_node.fit(
                host, 
                subgraph,
                layers,
                n_parameters,
                find,
                approach,
                qnode,
                weight_shapes,
                dataset_train,
                dataset_test,
                samplings=samplings,
                epochs=epochs,
            )
            if find == "y"
            else performance_subgraph.fit(
                host, 
                subgraph,
                layers,
                n_parameters,
                find,
                approach,
                qnode,
                weight_shapes,
                dataset_train,  # dataset for training and testing are same in binary case
                samplings=samplings,
                epochs=epochs,
            )
        )

        kind = "node" if find == "y" else "graph"
        ext = (
            f"Subgraph_{kind}-approach-{approach}-{host}-{subgraph}-"
            f"{n_parameters}-sampling_{samplings}-epochs_{epochs}-"
        )

        pd.DataFrame(targets["train"], columns=["sampling", "target"]).explode(
            "target"
        ).to_csv(approach_output / (ext + f"targets-train-{OUTPUT_NAME}.csv"), index=False)

        pd.DataFrame(
            predictions["train"], columns=["sampling", "epoch", "prediction"]
        ).explode("prediction").to_csv(
            approach_output / (ext + f"predictions-train-{OUTPUT_NAME}.csv"), index=False
        )

        pd.DataFrame(targets["test"], columns=["sampling", "target"]).explode(
            "target"
        ).to_csv(approach_output / (ext + f"targets-test-{OUTPUT_NAME}.csv"), index=False)

        pd.DataFrame(
            predictions["test"], columns=["sampling", "epoch", "prediction"]
        ).explode("prediction").to_csv(
            approach_output / (ext + f"predictions-test-{OUTPUT_NAME}.csv"), index=False
        )

        print("Epochs flag: ", epochs)

if __name__ == "__main__":
    main()
