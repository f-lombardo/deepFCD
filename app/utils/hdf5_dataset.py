import math

import h5py
import keras
import numpy as np


class HDF5PatchDataset(keras.utils.PyDataset):
    def __init__(self, path, start, end, batch_size, shuffle=False):
        super().__init__(workers=1, use_multiprocessing=False, max_queue_size=2)
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self.path = path
        self.start = start
        self.end = end
        self.batch_size = batch_size
        self.shuffle = shuffle

        with h5py.File(self.path, "r") as dataset:
            self._data_shape = dataset["data"].shape
            self._labels_shape = dataset["labels"].shape

        if self._data_shape[0] != self._labels_shape[0]:
            raise ValueError("HDF5 data and labels must have the same number of rows")
        if not 0 <= self.start <= self.end <= self._data_shape[0]:
            raise ValueError("HDF5 dataset slice is outside the available rows")

        self.shape = (self.end - self.start, *self._data_shape[1:])
        self._batch_order = np.arange(len(self))
        if self.shuffle:
            np.random.shuffle(self._batch_order)

    def __len__(self):
        return math.ceil((self.end - self.start) / self.batch_size)

    def __getitem__(self, index):
        batch_index = self._batch_order[index]
        batch_start = self.start + batch_index * self.batch_size
        batch_end = min(batch_start + self.batch_size, self.end)

        with h5py.File(self.path, "r") as dataset:
            batch_data = np.asarray(dataset["data"][batch_start:batch_end])
            batch_labels = np.asarray(dataset["labels"][batch_start:batch_end])

        return batch_data, batch_labels

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self._batch_order)
