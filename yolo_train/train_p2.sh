#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

/data/jinhao/envs/cv_vlm/bin/yolo detect train \
  model=/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/yolo11s_p2.yaml \
  pretrained=/data/jinhao/models/yolo11s.pt \
  data=/data/jinhao/datasets/PCB-DET/data.yaml \
  epochs=80 \
  imgsz=640 \
  batch=16 \
  device=0 \
  workers=4 \
  seed=42 \
  amp=True \
  project=/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/runs \
  name=exp1_p2 \
  exist_ok=True
