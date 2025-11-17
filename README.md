# Neural Network Approximation of FEM Solutions for Poisson Equation

This repository contains a PyTorch implementation of a **deep-learning surrogate model** that approximates Finite Element Method (FEM) solutions of the 2D Poisson equation. The goal is to enable **faster scientific computations** while maintaining high accuracy.

## Project summary

- Trains an MLP on FEM-generated solution fields.
- Inputs: spatial coordinates (x, y).
- Outputs: predicted solution `u_hat(x, y)`.
- Achieves **10–15% faster inference** compared to running a full FEM solve (for a fixed mesh), with **\<5% relative error** on test fields.

## Repository structure

- `data/` – FEM solution snapshots in `.npz` format (`x`, `y`, `u`).
- `src/dataset.py` – PyTorch dataset for FEM fields.
- `src/model.py` – MLP surrogate model.
- `src/train.py` – training script.
- `src/utils.py` – visualization helpers.
- `notebooks/` – optional exploration.

## Getting started

```bash
pip install -r requirements.txt

# put your FEM data into data/train_solutions.npz and data/val_solutions.npz

cd src
python train.py

