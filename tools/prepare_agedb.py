"""Convert InsightFace's agedb_30.bin into the memfile format read by dataloader/utils.py.

Same preprocessing as InsightFace_Pytorch's load_bin: decoded JPEG -> BGR, ToTensor, Normalize(0.5, 0.5)
  data/faces_emore/agedb_30/memfile/mem_file.dat(.conf)  float32 (12000, 3, 112, 112) in [-1, 1]
  data/faces_emore/agedb_30_list.npy                     bool (6000,) issame
"""
import os
import pickle
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataloader.utils import make_memmap  # noqa: E402


class SafeUnpickler(pickle.Unpickler):
    """The .bin is a pickle of (list[bytes], ndarray[bool]); refuse anything else."""
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
               ('numpy', 'ndarray'), ('numpy', 'dtype')}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def main(src, out_dir, name='agedb_30'):
    with open(src, 'rb') as f:
        bins, issame = SafeUnpickler(f, encoding='bytes').load()
    arr = np.zeros((len(bins), 3, 112, 112), np.float32)
    for i, b in enumerate(bins):
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)  # BGR
        assert img.shape == (112, 112, 3), img.shape
        arr[i] = (img.transpose(2, 0, 1).astype(np.float32) / 255. - 0.5) / 0.5
    mem_dir = os.path.join(out_dir, name, 'memfile')
    os.makedirs(mem_dir, exist_ok=True)
    make_memmap(os.path.join(mem_dir, 'mem_file.dat'), arr)
    np.save(os.path.join(out_dir, f'{name}_list.npy'), np.asarray(issame, dtype=bool))
    print(f'{name}: {len(bins)} images, {len(issame)} pairs -> {out_dir}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'data/faces_emore')
