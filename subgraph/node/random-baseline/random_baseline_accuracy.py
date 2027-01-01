import random
import pandas as pd
import matplotlib.pyplot as plt
import wandb

from accuracy import extract_prediction_accuracy_per_qubit_isomorph


def baseline_random_performance(nodes_main, nodes_sub, samples, epochs, inputs):
    rows = []
    for sample in range(samples):
        for epoch in range(epochs + 1):
            for input in range(inputs):
                random_prediction = [1.0] * nodes_sub + [0.0] * (nodes_main - nodes_sub)
                random.shuffle(random_prediction)
                rows.append(
                    {
                        "sampling": sample,
                        "epoch": epoch,
                        "prediction": random_prediction,
                    }
                )

    predictions = pd.DataFrame(rows)
    return predictions


samples = 5
epochs = 50
inputs = 2900
nodes_main = 8
nodes_sub = 5

baseline_random_performance(nodes_main, nodes_sub, samples, epochs, inputs).to_csv(
    "output/subgraph_per_qubit/Random_baseline/Random_predictions_main-8_sub-5_samples-5_epochs-50_inputs-2900.csv",
    index=False,
)

# Data to compare:
random_prediction = f"output/subgraph_per_qubit/Random_baseline/Random_predictions_main-8_sub-4_samples-5_epochs-50_inputs-2900.csv"

target = f"output/subgraph_per_qubit/Random_baseline/Targets_main-8_sub-5_samples-5_epochs-50_inputs-2900.csv"

# Compose the WandB summary:

summary_run = wandb.init(
    project=("Subgraph search per qubit with Pennylane"),
    group="Random baselines",
    name="Random baseline accuracy main 8 sub 5",
)

accuracy = extract_prediction_accuracy_per_qubit_isomorph(
    random_prediction,
    target,
    samples,
    epochs + 1,
    inputs,
    nodes_main,
)

table = wandb.Table(columns=["Accuracy"])

acc_img = wandb.Image(accuracy)

table.add_data(acc_img)

wandb.log({"Random baseline accuracy": table})
wandb.finish()
