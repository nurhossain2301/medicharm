#!/bin/bash


learning_rates=(0.0001)
batch_sizes=(32)
label=concentration

# Loop over each learning rate
for bs in "${batch_sizes[@]}"
do
    for lr in "${learning_rates[@]}"
    do
    echo "Running with learning rate: $lr and batch size: $bs"
    # if [ "$lr" = 0.00001 ]; then
    #     lr='1e-05'
    # fi
    model_name="sbir_may_rr_lr_${lr}_batch_${bs}_${label}_augmented_.pt"
    python main_special.py --learning_rate "$lr" --batch_size "$bs"  
    # python evaluation.py --model "$model_name"
    done
done