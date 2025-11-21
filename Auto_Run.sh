#!/bin/bash

# Values to test
fractions=(0.2 0.4 0.6 0.8 1.0)

# Ensure output folder exists
mkdir -p output

for frac in "${fractions[@]}"; do
    # Remove trailing .0 if present (so 1.0 -> 1)
    frac_label=$(echo $frac | sed 's/\.0$//')

    # Update CLIENT_FRACTION in python file
    sed -i "s/^CLIENT_FRACTION *= *.*/CLIENT_FRACTION  = $frac/" federated_share2local.py

    # Run the script and redirect output
    python3 federated_share2local.py > "${frac_label}.txt"

    # Make output directory
    mkdir -p "./output/${frac_label}"

    # Move result files
    mv global_acc_history_share2local.npy "./output/${frac_label}/"
    mv "${frac_label}.txt" "./output/${frac_label}/"
    mv server_best_share2local.pt "./output/${frac_label}/"

    echo "Finished run for CLIENT_FRACTION=${frac}, results in ./output/${frac_label}/"
done
