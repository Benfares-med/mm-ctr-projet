
# =========================================================================
# Copyright (C) 2024. The FuxiCTR Library. All rights reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
import pandas as pd
import torch
import pyarrow as pa
import pyarrow.parquet as pq

class ParquetDataset(Dataset):
    def __init__(self, data_path):
        self.column_index = dict()
        self.darray = self.load_data(data_path)
        
    def __getitem__(self, index):
        return self.darray[index, :]
    
    def __len__(self):
        return self.darray.shape[0]

    def load_data(self, data_path):
        # Lecture par morceaux, directement en int32 (au lieu de pandas + int64)
        pf = pq.ParquetFile(data_path)
        n = pf.metadata.num_rows
        out = None
        start = 0
        for batch in pf.iter_batches(batch_size=200_000):
            blocks = []
            idx = 0
            for name, col in zip(batch.schema.names, batch.columns):
                if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type):
                    arr = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1)
                    width = arr.shape[1]
                    if start == 0:
                        self.column_index[name] = [i + idx for i in range(width)]
                    idx += width
                else:
                    arr = col.to_numpy(zero_copy_only=False).reshape(-1, 1)
                    if start == 0:
                        self.column_index[name] = idx
                    idx += 1
                blocks.append(arr.astype(np.int32))
            block = np.hstack(blocks)
            if out is None:
                out = np.empty((n, block.shape[1]), dtype=np.int32)
            out[start:start + len(block)] = block
            start += len(block)
        return out


class MMCTRDataLoader(DataLoader):
    def __init__(self, feature_map, data_path, item_info, batch_size=32, shuffle=False,
                 num_workers=1, max_len=100, **kwargs):
        if not data_path.endswith(".parquet"):
            data_path += ".parquet"
        self.dataset = ParquetDataset(data_path)
        column_index = self.dataset.column_index
        super().__init__(dataset=self.dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=BatchCollator(feature_map, max_len, column_index, item_info))
        self.num_samples = len(self.dataset)
        self.num_blocks = 1
        self.num_batches = int(np.ceil(self.num_samples / self.batch_size))

    def __len__(self):
        return self.num_batches


class BatchCollator(object):
    def __init__(self, feature_map, max_len, column_index, item_info):
        self.feature_map = feature_map
        self.item_info = pd.read_parquet(item_info)
        self.max_len = max_len
        self.column_index = column_index

    def __call__(self, batch):
        batch_tensor = default_collate(batch).long()
        all_cols = set(list(self.feature_map.features.keys()) + self.feature_map.labels)
        batch_dict = dict()
        for col, idx in self.column_index.items():
            if col in all_cols:
                batch_dict[col] = batch_tensor[:, idx]
        batch_seqs = batch_dict["hist_seq"][:, -self.max_len:]
        del batch_dict["hist_seq"]
        mask = (batch_seqs > 0).float() # zeros for masked positions
        item_index = batch_dict["item_id"].numpy().reshape(-1, 1)
        del batch_dict["item_id"]
        batch_items = np.hstack([batch_seqs.numpy(), item_index]).flatten()
        item_info = self.item_info.iloc[batch_items]
        item_dict = dict()
        for col in item_info.columns:
            if col in all_cols:
                item_dict[col] = torch.from_numpy(np.array(item_info[col].to_list()))
        return batch_dict, item_dict, mask
