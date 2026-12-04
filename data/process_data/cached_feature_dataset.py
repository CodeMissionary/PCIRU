import os
import h5py
import numpy as np
from collections import OrderedDict
from torch.utils.data import Dataset


CACHE_FILE = "X.npy"


def _read_h5_feature(path):
    with h5py.File(path, "r") as h:
        group_name = os.path.basename(path)
        g = h[group_name]
        return (
            g["data"][:].astype(np.float32),
            int(g["label"][()]),
            int(g.attrs["idx"]),
            str(g.attrs["filename"]),
        )


def temporal_reduce_np(x, stride=1, max_frames=0):
    stride = int(stride)
    max_frames = int(max_frames)
    if stride > 1:
        length = x.shape[0]
        pad = (-length) % stride
        if pad:
            x = np.pad(x, ((0, pad), (0, 0)), mode="edge")
        x = x.reshape(-1, stride, x.shape[1]).mean(axis=1)
    if max_frames > 0 and x.shape[0] > max_frames:
        x = x[:max_frames]
    return x.astype(np.float32, copy=False)


def build_cache_from_h5_dir(src_dir, out_dir, stride=1, max_frames=0, recursive=False):
    os.makedirs(out_dir, exist_ok=True)
    pattern_files = []
    if recursive:
        for root, _, files in os.walk(src_dir):
            for name in files:
                if name.endswith(".h5"):
                    pattern_files.append(os.path.join(root, name))
    else:
        pattern_files = [
            os.path.join(src_dir, name)
            for name in os.listdir(src_dir)
            if name.endswith(".h5")
        ]
    pattern_files = sorted(pattern_files)
    if not pattern_files:
        raise RuntimeError(f"no h5 files found in {src_dir}")

    xs, ys, idxs, filenames = [], [], [], []
    for path in pattern_files:
        x, y, idx, filename = _read_h5_feature(path)
        xs.append(temporal_reduce_np(x, stride=stride, max_frames=max_frames))
        ys.append(y)
        idxs.append(idx)
        filenames.append(filename)

    lengths = [x.shape[0] for x in xs]
    if len(set(lengths)) != 1:
        max_len = max(lengths)
        feat_dim = xs[0].shape[1]
        padded = np.zeros((len(xs), max_len, feat_dim), dtype=np.float32)
        for i, x in enumerate(xs):
            padded[i, : x.shape[0], :] = x
        x_arr = padded
    else:
        x_arr = np.stack(xs).astype(np.float32, copy=False)

    np.save(os.path.join(out_dir, "X.npy"), x_arr)
    np.save(os.path.join(out_dir, "y.npy"), np.asarray(ys, dtype=np.int64))
    np.save(os.path.join(out_dir, "idx.npy"), np.asarray(idxs, dtype=np.int64))
    np.save(os.path.join(out_dir, "filename.npy"), np.asarray(filenames))
    return len(xs), x_arr.shape


class CachedNPZDataset(Dataset):
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        x_path = os.path.join(cache_dir, "X.npy")
        if not os.path.exists(x_path):
            raise FileNotFoundError(x_path)
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(os.path.join(cache_dir, "y.npy"), mmap_mode="r")
        self.idx = np.load(os.path.join(cache_dir, "idx.npy"), mmap_mode="r")
        self.filename = np.load(os.path.join(cache_dir, "filename.npy"), allow_pickle=True)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # Copy the mmap slice before DataLoader converts it to a tensor.
        # This avoids non-writable NumPy warnings and low-level crashes.
        index = idx
        x = np.array(self.X[index], dtype=np.float32, copy=True)
        y = int(self.y[index])
        filename = str(self.filename[index])
        sample_idx = int(self.idx[index])
        return x, y, filename, sample_idx


    def close(self):
        for arr in (getattr(self, "X", None), getattr(self, "y", None), getattr(self, "idx", None)):
            mmap_obj = getattr(arr, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()


class CachedTrainAllDataset(Dataset):
    def __init__(self, root_dir, max_open_patients=4):
        self.root_dir = root_dir
        self.max_open_patients = max(1, int(max_open_patients))
        self.patient_dirs = sorted(
            d for d in os.listdir(root_dir)
            if os.path.exists(os.path.join(root_dir, d, CACHE_FILE))
        )
        self.patient_paths = [os.path.join(root_dir, d) for d in self.patient_dirs]
        self.lengths = []
        for path in self.patient_paths:
            y = np.load(os.path.join(path, "y.npy"), mmap_mode="r")
            self.lengths.append(len(y))
        self.index = []
        for ds_i, length in enumerate(self.lengths):
            self.index.extend((ds_i, item_i) for item_i in range(length))
        self._cache = OrderedDict()

    def __len__(self):
        return len(self.index)

    def _get_dataset(self, ds_i):
        ds = self._cache.get(ds_i)
        if ds is not None:
            self._cache.move_to_end(ds_i)
            return ds
        ds = CachedNPZDataset(self.patient_paths[ds_i])
        self._cache[ds_i] = ds
        if len(self._cache) > self.max_open_patients:
            _, old_ds = self._cache.popitem(last=False)
            old_ds.close()
        return ds

    def __getitem__(self, idx):
        ds_i, item_i = self.index[idx]
        return self._get_dataset(ds_i)[item_i]

    def __del__(self):
        for ds in getattr(self, "_cache", {}).values():
            ds.close()


class CachedTrainDataset(Dataset):
    def __init__(self, root_dir, partial_folder, include=False, max_open_patients=4):
        self.root_dir = root_dir
        self.partial_folder = partial_folder
        self.include = include
        self.max_open_patients = max(1, int(max_open_patients))
        patient_dirs = sorted(
            d for d in os.listdir(root_dir)
            if os.path.exists(os.path.join(root_dir, d, CACHE_FILE))
        )
        if include:
            patient_dirs = [d for d in patient_dirs if d == partial_folder]
        else:
            patient_dirs = [d for d in patient_dirs if d != partial_folder]
        self.patient_paths = [os.path.join(root_dir, d) for d in patient_dirs]
        self.lengths = []
        for path in self.patient_paths:
            y = np.load(os.path.join(path, "y.npy"), mmap_mode="r")
            self.lengths.append(len(y))
        self.index = []
        for ds_i, length in enumerate(self.lengths):
            self.index.extend((ds_i, item_i) for item_i in range(length))
        self._cache = OrderedDict()

    def __len__(self):
        return len(self.index)

    def _get_dataset(self, ds_i):
        ds = self._cache.get(ds_i)
        if ds is not None:
            self._cache.move_to_end(ds_i)
            return ds
        ds = CachedNPZDataset(self.patient_paths[ds_i])
        self._cache[ds_i] = ds
        if len(self._cache) > self.max_open_patients:
            _, old_ds = self._cache.popitem(last=False)
            old_ds.close()
        return ds

    def __getitem__(self, idx):
        ds_i, item_i = self.index[idx]
        return self._get_dataset(ds_i)[item_i]

    def __del__(self):
        for ds in getattr(self, "_cache", {}).values():
            ds.close()
