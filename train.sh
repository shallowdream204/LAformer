#!/usr/bin/env bash

CONFIG=$1

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m torch.distributed.launch --nproc_per_node=8 --master_port=1234 basicsr/train.py -opt $CONFIG --launcher pytorch