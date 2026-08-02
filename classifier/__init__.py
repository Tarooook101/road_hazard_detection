"""
classifier/ — the Stage-1 "Road Safety Classifier" (SAFE vs UNSAFE), built
as a separate module from the existing YOLO pipeline so nothing in
inference/, api/, or dashboard/ is touched by this addition.

Implemented in PyTorch/torchvision (not TensorFlow/Keras) to match the
rest of this project's stack -- see docs/CLASSIFIER.md for why, and for
exactly what the exported ".h5" file actually contains (it is a raw
weights container, not a Keras SavedModel -- there is no Keras/TensorFlow
anywhere in this project).
"""
