"""
Exports/imports a PyTorch state_dict as an HDF5 (.h5) file, so the model
can be saved in the format the spec asked for.

IMPORTANT -- what this .h5 file actually is: this project is PyTorch/
torchvision end-to-end (see classifier/architectures.py), not TensorFlow/
Keras. `road_safety_classifier.h5` is therefore a raw container of the
model's weight tensors, one HDF5 dataset per parameter name, plus the
architecture name as an attribute -- it is NOT a Keras SavedModel and
cannot be opened with `keras.models.load_model()`. It can only be loaded
back with `load_state_dict_from_h5()` below, into a model built by
`classifier.architectures.build_model(arch, ...)`.

The primary artifact for actually running this project is
`road_safety_classifier.pt` (a standard PyTorch checkpoint including the
architecture name); the .h5 file is exported alongside it purely for
interoperability/archival, matching the file format named in the spec.
"""
import h5py
import torch


def save_state_dict_as_h5(state_dict: dict, arch: str, out_path: str) -> None:
    with h5py.File(out_path, "w") as f:
        f.attrs["architecture"] = arch
        f.attrs["framework"] = "pytorch"
        f.attrs["format_note"] = (
            "Raw PyTorch state_dict stored as HDF5 datasets -- not a Keras "
            "SavedModel. Load with classifier.h5_io.load_state_dict_from_h5()."
        )
        for name, tensor in state_dict.items():
            f.create_dataset(name, data=tensor.cpu().numpy())


def load_state_dict_from_h5(path: str) -> dict:
    state_dict = {}
    with h5py.File(path, "r") as f:
        for name in f.keys():
            state_dict[name] = torch.from_numpy(f[name][()])
    return state_dict
