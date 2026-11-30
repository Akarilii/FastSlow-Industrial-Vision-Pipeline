#!/bin/bash
# 确保在 cv_vlm 环境下执行
export CUDA_VISIBLE_DEVICES=1   # 如果 0 号卡忙，改成空闲的 1 或 2

yolo detect train \
  model=/data/jinhao/models/yolo11s.pt \
  data=/data/jinhao/datasets/PCB-DET/data.yaml \
  epochs=80 \
  imgsz=640 \
  batch=16 \
  device=0 \
  workers=4 \
  seed=42 \
  amp=True \
  project=/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/runs \
  name=exp0_baseline \
  exist_ok=True
