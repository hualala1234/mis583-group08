
import torch
import torch.nn.functional as F


def swap_local_relation_loss(
    original_r,
    swapped_r,
    padded_swap_idx,
    valid_mask,
    kind="relative",
    margin=0.1
):

    """
    Parameters
    ----------
    original_r : [P, N, N]
        Original outfit relation matrices.

    swapped_r : [P, N, N]
        Single-swap outfit relation matrices.

    padded_swap_idx : [P]
        Ground-truth replacement positions after padding.

    valid_mask : [P, N]
        Valid item mask shared by original and swapped outfits.

    kind : str
        "absolute" or "relative".

    margin : float
        Minimum required relation-score decrease.

    P denotes the number of parent-swap pairs.
    """

    assert kind in {"absolute", "relative"}
    assert margin >= 0

    P, N, N2 = original_r.shape

    assert N == N2
    assert N > 0
    assert swapped_r.shape == (P, N, N)
    assert valid_mask.shape == (P, N)
    assert padded_swap_idx.shape == (P,)

    valid_mask = valid_mask.bool()
    padded_swap_idx = padded_swap_idx.long()

    # --------------------------------------------------------
    # A. Valid Pair Mask
    # --------------------------------------------------------

    pair_mask = (
        valid_mask.unsqueeze(2)
        & valid_mask.unsqueeze(1)
    )

    # 只保留上三角，避免重複計算對稱關係
    pair_mask = torch.triu(
        pair_mask, diagonal=1
    )

    # --------------------------------------------------------
    # B. 確認替換位置是否合法
    # --------------------------------------------------------

    index_in_range = (
        (padded_swap_idx >= 0)
        & (padded_swap_idx < N)
    )

    safe_idx = padded_swap_idx.clamp(0, N - 1)

    swap_is_valid = (
        index_in_range
        & valid_mask.gather(
            1, safe_idx.unsqueeze(1)
        ).squeeze(1)
    )

    positions = torch.arange(
        N, device=original_r.device
    ).unsqueeze(0)

    swapped_item_mask = (
        positions == safe_idx.unsqueeze(1)
    )

    swapped_item_mask = (
        swapped_item_mask
        & valid_mask
        & swap_is_valid.unsqueeze(1)
    )

    # --------------------------------------------------------
    # C. 區分 Swap-related 與 Other Pairs
    # --------------------------------------------------------

    involves_swap = (
        swapped_item_mask.unsqueeze(2)
        | swapped_item_mask.unsqueeze(1)
    )

    swap_pair_mask = (
        pair_mask
        & involves_swap
        & swap_is_valid[:, None, None]
    )

    other_pair_mask = (
        pair_mask
        & (~involves_swap)
        & swap_is_valid[:, None, None]
    )

    swap_count = swap_pair_mask.sum(dim=(1, 2))
    other_count = other_pair_mask.sum(dim=(1, 2))

    # --------------------------------------------------------
    # D. Relation Decrease
    # --------------------------------------------------------

    # 不 detach，兩個分支均保留梯度
    relation_change = original_r - swapped_r

    D_swap = (
        relation_change.masked_fill(
            ~swap_pair_mask, 0.0
        ).sum(dim=(1, 2))
        / swap_count.clamp_min(1)
    )

    D_other = (
        relation_change.masked_fill(
            ~other_pair_mask, 0.0
        ).sum(dim=(1, 2))
        / other_count.clamp_min(1)
    )

    relative_gap = D_swap - D_other

    # Other Drift 衡量變動幅度，不考慮正負方向
    other_drift = (
        relation_change.abs().masked_fill(
            ~other_pair_mask, 0.0
        ).sum(dim=(1, 2))
        / other_count.clamp_min(1)
    )

    # --------------------------------------------------------
    # E. Eligible Samples
    # --------------------------------------------------------

    eligible_absolute = (
        swap_is_valid
        & (swap_count > 0)
    )

    eligible_relative = (
        eligible_absolute
        & (other_count > 0)
    )

    # --------------------------------------------------------
    # F. Absolute / Relative Hinge Loss
    # --------------------------------------------------------

    if kind == "absolute":

        eligible = eligible_absolute

        per_pair_loss = F.relu(
            margin - D_swap
        )

    else:

        eligible = eligible_relative

        per_pair_loss = F.relu(
            margin - relative_gap
        )

    # 不合法的監督樣本不計算 Loss
    per_pair_loss = per_pair_loss.masked_fill(
        ~eligible, 0.0
    )

    # 空集合時仍保留 computation graph
    loss = (
        per_pair_loss.sum()
        / eligible.sum().clamp_min(1)
    )

    # --------------------------------------------------------
    # G. Relation Diagnostics
    # --------------------------------------------------------

    return {
        "loss": loss,
        "per_pair_loss": per_pair_loss,
        "D_swap": D_swap,
        "D_other": D_other,
        "relative_gap": relative_gap,
        "other_drift": other_drift,
        "swap_pair_mask": swap_pair_mask,
        "other_pair_mask": other_pair_mask,
        "swap_count": swap_count,
        "other_count": other_count,
        "eligible_absolute": eligible_absolute,
        "eligible_relative": eligible_relative,
        "eligible": eligible,
        "hinge_active": (
            (per_pair_loss > 0) & eligible
        )
    }
