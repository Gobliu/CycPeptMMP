"""Reusable training-loop building blocks.

Each module here is one responsibility that a train script composes, rather
than inlines: run directory creation, logging setup, LR schedule construction,
per-epoch CSV metrics, early stopping, and the epoch loop itself. A train
script's ``main`` should read as a list of constructor calls followed by one
``run_training`` call.
"""
