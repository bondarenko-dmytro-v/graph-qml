"""
Script for evaluating and visualizing prediction accuracy from quantum circuit experiments.

Generates accuracy plots for different circuit configurations,
with support for standard, per-qubit, and isomorphism-aware evaluation modes.

Also logs results to Weights & Biases (WandB) for experiment tracking and comparison.

Intended to be run after model training to asess performance across various experimental setups.
"""

import wandb
import argparse

from subgraph.accuracy import *

from pathlib import Path
import os

run_dir = Path(os.environ["RUN_DIR"])
run_dir.mkdir(parents=True, exist_ok=True)

print(run_dir)

params_15 = [15, 16, 16, 17, 12, 12, 13, 15, 15, 16]
params_30 = [30, 28, 28, 29, 30, 30, 31, 30, 30, 31]
params_60 = [60, 60, 60, 61, 60, 60, 61, 60, 60, 61]
params_90 = [90, 88, 88, 89, 90, 90, 91, 90, 90, 91]
params_120 = [120, 20, 120, 121, 120, 120, 121, 120, 120, 121]

default_params = params_60

param_dict = {
    15: params_15,
    30: params_30,
    60: params_60,
    90: params_90,
    120: params_120,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--qubits", help="Number of qubits", default=3, type=int)
    parser.add_argument(
        "-sub",
        "--subsize",
        help="Size of the subgraph to be found",
        default=4,
        type=int,
    )
    parser.add_argument(
        "-c",
        "--circuits",
        nargs="+",
        help="List of executed circuits",
        default=[0],
        type=int,
    )
    parser.add_argument(
        "-n",
        "--name",
        help="Number to add to filenames to prevent overrides",
        default=3,
        type=int,
    )
    parser.add_argument("-f", "--find", help="Find the subgraph or not", default="n")
    parser.add_argument("-e", "--epochs", help="Number of epochs", default=50, type=int)
    parser.add_argument(
        "-s", "--samplings", help="Number of samplings", default=30, type=int
    )
    parser.add_argument(
        "-i", "--inputs", help="Number of test inputs", default=2900, type=int
    )
    parser.add_argument(
        "-pt", "--target", help="Parameter target", default=15, type=int
    )

    flags = parser.parse_args()

# Location to store accuracies
ext_accuracies = (
    f"Subgraph/node/output/accuracies/"
    if flags.find == "y"
    else f"Subgraph/graph/output/accuracies/"
)

# location to store output tables
ext_output = (
    "/Users/dmytro_bondarenko_math_phd/QC_research/graph-qml/Subgraph/node/output"
    if flags.find == "y"
    else f"/Users/dmytro_bondarenko_math_phd/QC_research/graph-qml/Subgraph/graph/output"
)

parameters = param_dict.get(flags.target, default_params)

print(flags.target)
print(default_params)

target_file_names = []
prediction_file_names = []
summary_name = ""

print(parameters)

for i in range(len(flags.circuits)):
    j = flags.circuits[i]
    num_params = parameters[j]

    target_file_names.append(
        str(run_dir)
        + (
            "/Results_approach_" + str(j) + "/Subgraph_node-approach-"
            if flags.find == "y"
            else "Results_approach_" + str(j) + "/Subgraph_graph-approach-"
        )
        + str(j)
        + "-"
        + str(flags.qubits)
        + "-"
        + str(flags.subsize)
        + "-"
        + str(num_params)
        + "-sampling_"
        + str(flags.samplings)
        + "-epochs_"
        + str(flags.epochs)
        + "-targets-test-0.csv"
    )
    prediction_file_names.append(
        str(run_dir)
        + (
            "/Results_approach_" + str(j) + "/Subgraph_node-approach-"
            if flags.find == "y"
            else "Results_approach_" + str(j) + "/Subgraph_graph-approach-"
        )
        + str(j)
        + "-"
        + str(flags.qubits)
        + "-"
        + str(flags.subsize)
        + "-"
        + str(num_params)
        + "-sampling_"
        + str(flags.samplings)
        + "-epochs_"
        + str(flags.epochs)
        + "-predictions-test-0.csv"
    )

    summary_name += str(j) + "_"

summary_run = wandb.init(
    entity="dmytro_bondarenko_phd",
    project=(
        "Subgraph search per node"
        if flags.find == "y"
        else "Binary subgraph search"
    ),
    group="Summaries",
    name="Summary of circuit(s): " + summary_name + str(flags.target),
)

if flags.find == "y":
    accuracies = extract_prediction_accuracy_node_isomorph(
        prediction_file_names,
        target_file_names,
        flags.samplings,
        flags.epochs + 1,
        flags.inputs,
        flags.qubits,
        flags.circuits,
        ext_accuracies,
    )
else:
    accuracies = extract_prediction_accuracy(
        prediction_file_names,
        target_file_names,
        flags.samplings,
        flags.epochs + 1,
        flags.inputs,
        flags.circuits,
        ext_accuracies,
    )

table = wandb.Table(
    columns=["Circuit number", "Circuit diagram", "Parameters", "Accuracies"]
)

# Location of all circuit diagrams
ext_diag = (
    f"Subgraph/node/output/circuit_diagrams/circuit_"
    if flags.find == "y"
    else f"Subgraph/graph/output/circuit_diagrams/circuit_"
)

circuit_diagrams = []
for i in range(10):
    circuit_diagrams.append(ext_diag + str(i))

# print(circuit_diagrams)

for i in range(len(flags.circuits)):
    j = flags.circuits[i]
    diagram_img = wandb.Image(
        f"{circuit_diagrams[j]}.png"
    )  # j-1, not i, since 1, 3, 5 --> i will still give 0, 1, 2
    acc_img = wandb.Image(f"{accuracies[i]}.png")

    table.add_data(j, diagram_img, parameters[i], acc_img)

wandb.log({"Circuit summary": table})
wandb.finish()
