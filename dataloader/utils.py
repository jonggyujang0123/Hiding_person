import json
import os

import numpy as np


def get_val_pair(path, name):
    """Read a verification set prepared by tools/prepare_agedb.py.

    Images: {path}/{name}/memfile/mem_file.dat (float32, N x 3 x 112 x 112, BGR, [-1, 1])
    Labels: {path}/{name}_list.npy (bool, N/2)
    """
    mem_file_name = os.path.join(path, name, "memfile", "mem_file.dat")
    if not os.path.exists(mem_file_name):
        raise FileNotFoundError(f"{mem_file_name} not found. Run scripts/1_download.sh first.")
    np_array = read_memmap(mem_file_name)
    issame = np.load(os.path.join(path, f"{name}_list.npy"))
    return np_array, issame


def make_memmap(mem_file_name, np_to_copy):
    shape, dtype = tuple(np_to_copy.shape), str(np_to_copy.dtype)
    json.dump({"shape": shape, "dtype": dtype}, open(mem_file_name + ".conf", "w"))
    mm = np.memmap(mem_file_name, mode="w+", shape=shape, dtype=dtype)
    mm[:] = np_to_copy[:]
    mm.flush()
    return mm


def read_memmap(mem_file_name):
    with open(mem_file_name + ".conf", "r") as file:
        cfg = json.load(file)
    return np.memmap(mem_file_name, mode="r+", shape=tuple(cfg["shape"]), dtype=cfg["dtype"])
