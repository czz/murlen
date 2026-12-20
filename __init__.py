"""MURLEN — Multi-Universe Learning/Reasoning Network.

It learns to predict sequences of symbols (integer ids):
prediction error is the learning signal, with no labels.

Modules: model (MultiUniverse: shared encoder + K universes),
bridge (symbols -> tokens, prediction training), store
(persistent rule memory).
"""
