
import heapq
import numpy as np
import torch

from torch.utils.data import Dataset, Sampler


class CommonGroupBatchSampler(Sampler):

    def __init__(
        self,
        groups,
        n_samples,
        batch_size,
        seed=0,
        epoch=0,
        start_batch=0
    ):

        self.groups = groups
        self.n_samples = int(n_samples)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_batch = int(start_batch)

        assert self.n_samples > 0
        assert self.batch_size > 0
        assert self.seed >= 0
        assert self.epoch >= 0

        self.batches = self.build_batches()

        assert 0 <= self.start_batch <= len(self.batches)

    def build_batches(self):

        # 每個 Epoch 使用可重現的獨立 RNG
        rng = np.random.default_rng(
            [self.seed, self.epoch]
        )

        # ----------------------------------------------------
        # A. 驗證 Groups 完整性
        # ----------------------------------------------------

        assert all(len(group) > 0 for group in self.groups)

        flattened = [
            int(idx)
            for group in self.groups
            for idx in group
        ]

        assert len(flattened) == self.n_samples

        assert sorted(flattened) == list(
            range(self.n_samples)
        )

        assert max(map(len, self.groups)) <= self.batch_size

        # ----------------------------------------------------
        # B. 建立平衡的 Batch Capacity
        # ----------------------------------------------------

        n_batches = (
            self.n_samples + self.batch_size - 1
        ) // self.batch_size

        base_size, remainder = divmod(
            self.n_samples, n_batches
        )

        capacities = [
            base_size + int(i < remainder)
            for i in range(n_batches)
        ]

        rng.shuffle(capacities)

        batches = [[] for _ in range(n_batches)]

        # Max Heap：優先使用剩餘容量最大的 Batch
        heap = [
            (-capacity, batch_idx)
            for batch_idx, capacity in enumerate(capacities)
        ]

        heapq.heapify(heap)

        # ----------------------------------------------------
        # C. 隨機排列 Groups
        # ----------------------------------------------------

        order = rng.permutation(
            len(self.groups)
        ).tolist()

        # 先分配較大的 Group，降低拆分或溢位風險
        # 相同大小的 Group 維持隨機排列
        order.sort(
            key=lambda idx: len(self.groups[idx]),
            reverse=True
        )

        # ----------------------------------------------------
        # D. Group 不可拆分地分配至 Batch
        # ----------------------------------------------------

        for group_idx in order:

            group = [
                int(idx)
                for idx in self.groups[group_idx]
            ]

            negative_remaining, batch_idx = (
                heapq.heappop(heap)
            )

            remaining = -negative_remaining

            if len(group) > remaining:

                raise RuntimeError(
                    "Cannot pack all groups into the requested "
                    "batch capacities."
                )

            batches[batch_idx].extend(group)

            remaining -= len(group)

            heapq.heappush(
                heap,
                (-remaining, batch_idx)
            )

        assert all(
            remaining == 0
            for remaining, _ in heap
        )

        # ----------------------------------------------------
        # E. 隨機排列 Batch 內部樣本及 Batch 順序
        # ----------------------------------------------------

        for batch in batches:
            rng.shuffle(batch)

        batch_order = rng.permutation(
            len(batches)
        ).tolist()

        return [
            batches[i]
            for i in batch_order
        ]

    def __iter__(self):

        # Resume 時直接從指定 Batch 開始
        yield from self.batches[self.start_batch:]

    def __len__(self):

        return len(self.batches) - self.start_batch


# ============================================================
# Dataset Wrapper：保留原始 DataFrame Row Index
# ============================================================

class IndexedDataset(Dataset):

    def __init__(self, base_dataset):

        self.base_dataset = base_dataset

    def __len__(self):

        return len(self.base_dataset)

    def __getitem__(self, idx):

        x, targets, pad = self.base_dataset[idx]

        return idx, x, targets, pad


# ============================================================
# Batch Pair Lookup
# ============================================================

class BatchPairIndex:

    def __init__(self, pair_df):

        self.lookup = {}

        for row in pair_df.itertuples(index=False):

            swapped_idx = int(row.swapped_idx)

            assert swapped_idx not in self.lookup

            self.lookup[swapped_idx] = (
                int(row.parent_idx),
                int(row.padded_swap_idx)
            )

    def get_pairs(self, batch_indices):

        if torch.is_tensor(batch_indices):

            batch_indices = batch_indices.cpu().tolist()

        batch_indices = [
            int(idx)
            for idx in batch_indices
        ]

        # Dataset Row Index -> Batch Position
        position = {
            idx: pos
            for pos, idx in enumerate(batch_indices)
        }

        assert len(position) == len(batch_indices)

        parent_positions = []
        swapped_positions = []
        swap_positions = []

        for dataset_idx in batch_indices:

            if dataset_idx not in self.lookup:
                continue

            parent_idx, swap_idx = self.lookup[dataset_idx]

            if parent_idx not in position:

                raise RuntimeError(
                    f"Parent {parent_idx} is missing from "
                    f"the batch of swap {dataset_idx}."
                )

            parent_positions.append(
                position[parent_idx]
            )

            swapped_positions.append(
                position[dataset_idx]
            )

            swap_positions.append(swap_idx)

        return {
            "parent_pos": torch.tensor(
                parent_positions, dtype=torch.long
            ),
            "swapped_pos": torch.tensor(
                swapped_positions, dtype=torch.long
            ),
            "padded_swap_idx": torch.tensor(
                swap_positions, dtype=torch.long
            )
        }
