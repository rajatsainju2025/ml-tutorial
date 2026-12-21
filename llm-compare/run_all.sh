#!/bin/bash
# 3 models x 3 seeds on 4 GPUs. Run it from the folder that holds train.py.
go() {
  gpu=$1; name=$2; shift 2
  for seed in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu python train.py $name $seed
  done
}
go 0 regular 0 1 2 &
go 1 small 0 1 2 &
go 2 dsv41 0 1 &
go 3 dsv41 2 &
wait
python compare.py
