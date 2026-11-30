#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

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
  close_mosaic=15 \
  flipud=0.5 \
  scale=0.35 \
  cos_lr=True \
  box=8.5 \
  dfl=2.0 \
  project=/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/runs \
  name=exp2_p2_aug \
  exist_ok=True
