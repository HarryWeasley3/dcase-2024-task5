import numpy as np
import torch
from scipy.ndimage.filters import maximum_filter1d, minimum_filter
from torch.autograd import Variable
from torch.nn import functional as F
from torch.nn.modules import Module
from torch.utils.data import DataLoader
from tqdm import tqdm


def _select_background_weights(
    seq_embeddings: torch.Tensor,
    weights_pos: torch.Tensor,
    weights_bg: torch.Tensor,
    dists: torch.Tensor,
    strategy: str = "all_mean",
    hard_topk_ratio: float = 0.25,
    hard_bg_min_weight: float = 0.5,
):
    weights_bg = weights_bg.clamp(0.0, 1.0)
    stats = {
        "strategy": str(strategy),
        "candidate_count": 0.0,
        "selected_count": 0.0,
        "selected_mass": float(weights_bg.sum().detach().item()),
    }
    score_full = torch.zeros_like(weights_bg)
    if strategy == "all_mean":
        stats["candidate_count"] = float((weights_bg > 1e-6).sum().detach().item())
        stats["selected_count"] = stats["candidate_count"]
        return weights_bg, score_full, stats
    if strategy not in {"hard_topk_proto_close", "hard_topk_proto_gtlike"}:
        raise ValueError(f"Unsupported sequence_event_bg strategy: {strategy}")

    candidate_mask = weights_bg > float(hard_bg_min_weight)
    if int(candidate_mask.sum().detach().item()) == 0:
        candidate_mask = weights_bg > 1e-6
    candidate_idx = candidate_mask.nonzero(as_tuple=False).squeeze(1)
    if candidate_idx.numel() == 0:
        return weights_bg, score_full, stats

    k = int(np.ceil(float(candidate_idx.numel()) * float(hard_topk_ratio)))
    k = max(1, min(int(candidate_idx.numel()), int(k)))
    if strategy == "hard_topk_proto_close":
        score = -dists[candidate_idx]
    else:
        gt_mask = weights_pos > 0.5
        if int(gt_mask.sum().detach().item()) == 0:
            take = max(1, int(np.ceil(float(weights_pos.sum().detach().item()))))
            top_idx = torch.argsort(weights_pos, descending=True)[:take]
            gt_mask = torch.zeros_like(weights_pos, dtype=torch.bool)
            gt_mask[top_idx] = True
        gt_refs = seq_embeddings[gt_mask]
        center = seq_embeddings.mean(dim=0, keepdim=True)
        cand_vec = F.normalize(seq_embeddings[candidate_idx] - center, p=2.0, dim=-1)
        gt_vec = F.normalize(gt_refs - center, p=2.0, dim=-1)
        gt_like = torch.matmul(cand_vec, gt_vec.transpose(0, 1)).max(dim=1).values
        cand_d = dists[candidate_idx]
        cand_d_norm = (cand_d - cand_d.mean()) / (cand_d.std(unbiased=False) + 1e-6)
        gt_like_norm = (gt_like - gt_like.mean()) / (gt_like.std(unbiased=False) + 1e-6)
        score = -cand_d_norm + gt_like_norm
    order = torch.argsort(score, dim=0, descending=True)
    chosen_idx = candidate_idx[order[:k]]
    selected = torch.zeros_like(weights_bg)
    selected[chosen_idx] = weights_bg[chosen_idx]
    score_full[candidate_idx] = score
    if float(selected.sum().detach().item()) <= 1e-6:
        selected = weights_bg

    stats["candidate_count"] = float(candidate_idx.numel())
    stats["selected_count"] = float(chosen_idx.numel())
    stats["selected_mass"] = float(selected.sum().detach().item())
    return selected, score_full, stats


def _aggregate_background_distance(
    selected_weights: torch.Tensor,
    selected_scores: torch.Tensor,
    dists: torch.Tensor,
    aggregation: str = "mean",
    softmax_temperature: float = 1.0,
):
    selected_weights = selected_weights.clamp(0.0, 1.0)
    selected_mass = selected_weights.sum()
    selected_mask = selected_weights > 1e-6
    if int(selected_mask.sum().detach().item()) == 0:
        return dists.new_tensor(0.0), {
            "aggregation": str(aggregation),
            "effective_count": 0.0,
            "top1_weight": 0.0,
            "min_dist": 0.0,
        }
    selected_d = dists[selected_mask]
    min_dist = float(selected_d.min().detach().item())
    if aggregation == "mean":
        bg_value = (dists * selected_weights).sum() / selected_mass
        count = float(selected_mask.sum().detach().item())
        return bg_value, {
            "aggregation": str(aggregation),
            "effective_count": count,
            "top1_weight": 1.0 / max(count, 1.0),
            "min_dist": min_dist,
        }
    if aggregation != "selector_softmax":
        raise ValueError(f"Unsupported sequence_event_bg aggregation: {aggregation}")

    logits = selected_scores[selected_mask] / max(float(softmax_temperature), 1e-6)
    logits = logits + torch.log(selected_weights[selected_mask] + 1e-6)
    attn = torch.softmax(logits, dim=0)
    bg_value = torch.sum(attn * selected_d)
    effective_count = 1.0 / torch.sum(attn.pow(2))
    top1_weight = torch.max(attn)
    return bg_value, {
        "aggregation": str(aggregation),
        "effective_count": float(effective_count.detach().item()),
        "top1_weight": float(top1_weight.detach().item()),
        "min_dist": min_dist,
    }


def _tail_pool_distance(
    dists: torch.Tensor,
    weights: torch.Tensor,
    largest: bool,
    topk_ratio: float,
    min_hard_weight: float = 0.5,
):
    tail_idx, tail_weights, tail_stats = _select_tail_entries(
        dists=dists,
        weights=weights,
        largest=largest,
        topk_ratio=topk_ratio,
        min_hard_weight=min_hard_weight,
    )
    if tail_idx.numel() == 0:
        return dists.new_tensor(0.0), tail_stats
    tail_mass = tail_weights.sum()
    pooled = torch.sum(dists[tail_idx] * tail_weights) / tail_mass
    return pooled, tail_stats


def _select_tail_entries(
    dists: torch.Tensor,
    weights: torch.Tensor,
    largest: bool,
    topk_ratio: float,
    min_hard_weight: float = 0.5,
):
    weights = weights.clamp(0.0, 1.0)
    candidate_mask = weights > float(min_hard_weight)
    if int(candidate_mask.sum().detach().item()) == 0:
        candidate_mask = weights > 1e-6
    candidate_idx = candidate_mask.nonzero(as_tuple=False).squeeze(1)
    if candidate_idx.numel() == 0:
        return dists.new_tensor(0.0), {
            "candidate_count": 0.0,
            "tail_count": 0.0,
            "tail_mass": 0.0,
            "tail_top1_weight": 0.0,
            "tail_min_dist": 0.0,
            "tail_max_dist": 0.0,
        }

    k = int(np.ceil(float(candidate_idx.numel()) * float(topk_ratio)))
    k = max(1, min(int(candidate_idx.numel()), int(k)))
    cand_d = dists[candidate_idx]
    order = torch.argsort(cand_d, descending=bool(largest))
    tail_idx = candidate_idx[order[:k]]
    tail_weights = weights[tail_idx]
    tail_mass = tail_weights.sum()
    if float(tail_mass.detach().item()) <= 1e-6:
        tail_weights = torch.ones_like(tail_weights)
        tail_mass = tail_weights.sum()
    top1_weight = float((tail_weights.max() / tail_mass).detach().item())
    tail_d = dists[tail_idx]
    return tail_idx, tail_weights, {
        "candidate_count": float(candidate_idx.numel()),
        "tail_count": float(tail_idx.numel()),
        "tail_mass": float(tail_mass.detach().item()),
        "tail_top1_weight": top1_weight,
        "tail_min_dist": float(tail_d.min().detach().item()),
        "tail_max_dist": float(tail_d.max().detach().item()),
    }


def euclidean_dist(x, y):
    """Compute euclidean distance between two tensors."""
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    if d != y.size(1):
        raise Exception

    x = x.unsqueeze(1).expand(n, m, d)

    y = y.unsqueeze(0).expand(n, m, d)

    return torch.pow(x - y, 2).sum(2)
    # return torch.sqrt(torch.pow(x - y, 2).sum(2))


def cosine_dist(x, y):
    """Compute euclidean distance between two tensors."""
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    if d != y.size(1):
        raise Exception

    x = x.unsqueeze(1).expand(n, m, d)

    y = y.unsqueeze(0).expand(n, m, d)

    return -torch.nn.CosineSimilarity(dim=2, eps=1e-6)(x, y)


def prototypical_loss(_input, target, n_support):
    def supp_idxs(c):
        return target.eq(c).nonzero()[:n_support].squeeze(1)

    def query_idxs(c):
        return target.eq(c).nonzero()[n_support:]

    # Preparation
    classes = torch.unique(target)
    n_classes = len(classes)
    n_query = target.eq(classes[0].item()).sum().item() - n_support

    # Compute prototypes
    support_idxs = list(map(supp_idxs, classes))
    prototypes = torch.stack([_input[idx_list].mean(0) for idx_list in support_idxs])

    # Compute queries
    query_idxs = torch.stack(list(map(query_idxs, classes))).view(-1)
    query_samples = _input[query_idxs]
    # Compute distance between query and prototypes
    dists = euclidean_dist(
        query_samples, prototypes
    )  # torch.Size([50, 512]), torch.Size([10, 512])
    # dists = cosine_dist(query_samples, prototypes) # torch.Size([50, 512]), torch.Size([10, 512])
    log_p_y = F.log_softmax(-dists, dim=1).view(
        n_classes, n_query, -1
    )  # torch.Size([10, 5, 10]) (how many class, how many queries, how many target classes)
    dist_loss = torch.tensor([0.0]).cuda()
    target_inds = torch.arange(0, n_classes)
    target_inds = target_inds.view(n_classes, 1, 1)
    target_inds = target_inds.expand(n_classes, n_query, 1).long()
    target_inds = target_inds.to(log_p_y.device)
    loss = -log_p_y.gather(2, target_inds).squeeze().view(-1).mean()
    _, y_hat = log_p_y.max(2)
    # import ipdb; ipdb.set_trace()
    acc_val = y_hat.eq(target_inds.squeeze()).float().mean()
    return loss, acc_val, dist_loss


def prototypical_loss_filter_negative(_input, target, n_support):
    def all_idxs(c):
        return target.eq(c).nonzero().squeeze(1)

    def supp_idxs(c):
        return target.eq(c).nonzero()[:n_support].squeeze(1)

    def query_idxs(c):
        return target.eq(c).nonzero()[n_support:]

    # def get_positive_class_only(classes):
    # Preparation
    classes = torch.unique(target)
    # Do not calculate the distance of negtive class
    pos_classes = classes[~(classes % 2 == 1)]
    # pos_classes = classes

    n_classes = len(classes)
    n_query = target.eq(classes[0].item()).sum().item() - n_support

    # Compute prototypes
    support_idxs = list(map(supp_idxs, classes))
    prototypes = torch.stack([_input[idx_list].mean(0) for idx_list in support_idxs])

    # Compute intra class distance
    # all_id = list(map(all_idxs, pos_classes))
    # all_features = torch.stack([_input[idx_list] for idx_list in all_id])
    # dist_loss = prototype_dist_loss_SupCon(all_features)
    # dist_loss = prototype_dist_loss(all_features)
    dist_loss = torch.tensor([0.0]).cuda()

    # Compute queries
    query_idxs = torch.stack(list(map(query_idxs, pos_classes))).view(-1)
    query_samples = _input[query_idxs]

    # Compute distance between query and prototypes
    dists = euclidean_dist(
        query_samples, prototypes
    )  # torch.Size([50, 512]), torch.Size([10, 512])
    # dists = cosine_dist(query_samples, prototypes) # torch.Size([50, 512]), torch.Size([10, 512])
    log_p_y = F.log_softmax(-dists, dim=1).view(
        n_classes // 2, n_query, -1
    )  # torch.Size([10, 5, 10]) (how many positive class, how many queries, how many target classes)

    target_inds = torch.arange(0, n_classes // 2) * 2
    target_inds = target_inds.view(n_classes // 2, 1, 1)
    target_inds = target_inds.expand(n_classes // 2, n_query, 1).long()
    target_inds = target_inds.to(log_p_y.device)
    loss = -log_p_y.gather(2, target_inds).squeeze().view(-1).mean()
    _, y_hat = log_p_y.max(2)
    acc_val = y_hat.eq(target_inds.squeeze()).float().mean()
    return loss, acc_val, dist_loss


def sequence_event_alignment_loss(
    seq_embeddings,
    seq_mask,
    clip_embeddings,
    target,
    n_support,
    margin=0.2,
    variant="coupled_mean",
    push_balance_cap=4.0,
    normalize_embeddings=False,
    bg_strategy="all_mean",
    hard_topk_ratio=0.25,
    hard_bg_min_weight=0.5,
    bg_aggregation="mean",
    bg_softmax_temperature=1.0,
    tail_topk_ratio=0.5,
):
    """Make query event tokens closer to the class support prototype than same-clip background.

    Args:
        seq_embeddings: [B, T, D] query/support sequence embeddings in the same space as clip_embeddings.
        seq_mask: [B, T] soft event mask resized to the sequence length.
        clip_embeddings: [B, D] clip-level embeddings used for episodic prototypes.
        target: [B] episodic class ids.
        n_support: number of support examples per class in the episode.
        margin: desired background-vs-event distance gap.
    """
    classes = torch.unique(target)
    if normalize_embeddings:
        seq_embeddings = F.normalize(seq_embeddings, p=2.0, dim=-1)
        clip_embeddings = F.normalize(clip_embeddings, p=2.0, dim=-1)
    total_loss = clip_embeddings.new_tensor(0.0)
    valid_queries = 0
    pos_dists = []
    bg_dists = []
    gaps = []
    pull_terms = []
    push_terms = []
    coupled_terms = []
    push_balances = []
    pos_masses = []
    bg_masses = []
    bg_candidate_counts = []
    bg_selected_counts = []
    bg_selected_masses = []
    bg_selected_dists = []
    bg_objective_effective_counts = []
    bg_objective_top1_weights = []
    bg_objective_min_dists = []
    pos_tail_counts = []
    pos_tail_masses = []
    pos_tail_top1_weights = []
    bg_tail_counts = []
    bg_tail_masses = []
    bg_tail_top1_weights = []
    pos_objective_dists = []
    bg_objective_dists = []
    pair_tail_counts = []
    pair_violation_rates = []
    pair_margin_means = []
    pair_margin_p95s = []

    for cls in classes:
        cls_idx = target.eq(cls).nonzero().squeeze(1)
        support_idx = cls_idx[:n_support]
        query_idx = cls_idx[n_support:]
        if support_idx.numel() == 0 or query_idx.numel() == 0:
            continue

        proto = clip_embeddings[support_idx].mean(0)
        if normalize_embeddings:
            proto = F.normalize(proto.unsqueeze(0), p=2.0, dim=-1).squeeze(0)
        for qi in query_idx:
            weights_pos = seq_mask[qi].clamp(0.0, 1.0)
            weights_bg = (1.0 - weights_pos).clamp(0.0, 1.0)
            pos_mass = weights_pos.sum()
            bg_mass = weights_bg.sum()
            if float(pos_mass.detach().item()) <= 1e-6 or float(bg_mass.detach().item()) <= 1e-6:
                continue

            dists = torch.sum((seq_embeddings[qi] - proto.unsqueeze(0)) ** 2, dim=-1)
            pos_mean = (dists * weights_pos).sum() / pos_mass
            selected_bg_weights, selected_bg_scores, bg_select_stats = _select_background_weights(
                seq_embeddings[qi],
                weights_pos,
                weights_bg,
                dists,
                strategy=str(bg_strategy),
                hard_topk_ratio=float(hard_topk_ratio),
                hard_bg_min_weight=float(hard_bg_min_weight),
            )
            selected_bg_mass = selected_bg_weights.sum()
            if float(selected_bg_mass.detach().item()) <= 1e-6:
                selected_bg_weights = weights_bg
                selected_bg_scores = torch.zeros_like(dists)
                selected_bg_mass = bg_mass
            bg_mean, bg_objective_stats = _aggregate_background_distance(
                selected_bg_weights,
                selected_bg_scores,
                dists,
                aggregation=str(bg_aggregation),
                softmax_temperature=float(bg_softmax_temperature),
            )
            coupled_term = F.relu(margin + pos_mean - bg_mean)

            if variant == "coupled_mean":
                pos_obj = pos_mean
                bg_obj = bg_mean
                pull_term = coupled_term
                push_term = coupled_term
                push_balance = pos_mean.new_tensor(1.0)
                loss_term = coupled_term
            elif variant == "balanced_pushpull":
                pos_obj = pos_mean
                bg_obj = bg_mean
                pull_term = F.relu(margin + pos_mean - bg_mean.detach())
                push_term = F.relu(margin + pos_mean.detach() - bg_mean)
                push_balance = (bg_mass / pos_mass).detach().clamp(min=1.0, max=float(push_balance_cap))
                loss_term = (pull_term + push_balance * push_term) / (1.0 + push_balance)
            elif variant == "coupled_tail_topk":
                pos_obj, pos_tail_stats = _tail_pool_distance(
                    dists,
                    weights_pos,
                    largest=True,
                    topk_ratio=float(tail_topk_ratio),
                    min_hard_weight=0.5,
                )
                bg_obj, bg_tail_stats = _tail_pool_distance(
                    dists,
                    selected_bg_weights,
                    largest=False,
                    topk_ratio=float(tail_topk_ratio),
                    min_hard_weight=float(hard_bg_min_weight),
                )
                coupled_term = F.relu(margin + pos_obj - bg_obj)
                pull_term = coupled_term
                push_term = coupled_term
                push_balance = pos_mean.new_tensor(1.0)
                loss_term = coupled_term
                pos_tail_counts.append(float(pos_tail_stats["tail_count"]))
                pos_tail_masses.append(float(pos_tail_stats["tail_mass"]))
                pos_tail_top1_weights.append(float(pos_tail_stats["tail_top1_weight"]))
                bg_tail_counts.append(float(bg_tail_stats["tail_count"]))
                bg_tail_masses.append(float(bg_tail_stats["tail_mass"]))
                bg_tail_top1_weights.append(float(bg_tail_stats["tail_top1_weight"]))
                pair_tail_counts.append(float(pos_tail_stats["tail_count"] * bg_tail_stats["tail_count"]))
                pair_margin = (bg_obj - pos_obj).detach().view(1)
                pair_margin_means.append(float(pair_margin.item()))
                pair_margin_p95s.append(float(pair_margin.item()))
                pair_violation_rates.append(float((pair_margin < float(margin)).float().item()))
            elif variant == "pairwise_tail_hinge":
                gt_tail_idx, gt_tail_weights, pos_tail_stats = _select_tail_entries(
                    dists,
                    weights_pos,
                    largest=True,
                    topk_ratio=float(tail_topk_ratio),
                    min_hard_weight=0.5,
                )
                bg_tail_idx, bg_tail_weights, bg_tail_stats = _select_tail_entries(
                    dists,
                    selected_bg_weights,
                    largest=False,
                    topk_ratio=float(tail_topk_ratio),
                    min_hard_weight=float(hard_bg_min_weight),
                )
                gt_tail_d = dists[gt_tail_idx]
                bg_tail_d = dists[bg_tail_idx]
                gt_pair_weights = gt_tail_weights / gt_tail_weights.sum().clamp_min(1e-6)
                bg_pair_weights = bg_tail_weights / bg_tail_weights.sum().clamp_min(1e-6)
                pair_weights = gt_pair_weights.unsqueeze(1) * bg_pair_weights.unsqueeze(0)
                pair_margin = bg_tail_d.unsqueeze(0) - gt_tail_d.unsqueeze(1)
                pair_hinge = F.relu(float(margin) - pair_margin)
                loss_term = torch.sum(pair_weights * pair_hinge)
                pos_obj = torch.sum(gt_pair_weights * gt_tail_d)
                bg_obj = torch.sum(bg_pair_weights * bg_tail_d)
                pull_term = loss_term
                push_term = loss_term
                coupled_term = loss_term
                push_balance = pos_mean.new_tensor(1.0)
                pos_tail_counts.append(float(pos_tail_stats["tail_count"]))
                pos_tail_masses.append(float(pos_tail_stats["tail_mass"]))
                pos_tail_top1_weights.append(float(pos_tail_stats["tail_top1_weight"]))
                bg_tail_counts.append(float(bg_tail_stats["tail_count"]))
                bg_tail_masses.append(float(bg_tail_stats["tail_mass"]))
                bg_tail_top1_weights.append(float(bg_tail_stats["tail_top1_weight"]))
                pair_tail_counts.append(float(pair_margin.numel()))
                pair_margin_det = pair_margin.detach().reshape(-1)
                pair_margin_means.append(float(pair_margin_det.mean().item()))
                pair_margin_p95s.append(float(torch.quantile(pair_margin_det, 0.95).item()))
                pair_violation = (pair_hinge.detach().reshape(-1) > 1e-8).float()
                pair_violation_rates.append(float(pair_violation.mean().item()))
            else:
                raise ValueError(f"Unsupported sequence_event_loss variant: {variant}")

            if variant not in {"coupled_tail_topk", "pairwise_tail_hinge"}:
                coupled_term = F.relu(margin + pos_mean - bg_mean)
                pos_tail_counts.append(0.0)
                pos_tail_masses.append(0.0)
                pos_tail_top1_weights.append(0.0)
                bg_tail_counts.append(0.0)
                bg_tail_masses.append(0.0)
                bg_tail_top1_weights.append(0.0)
                pair_tail_counts.append(0.0)
                pair_violation_rates.append(0.0)
                pair_margin_means.append(0.0)
                pair_margin_p95s.append(0.0)

            total_loss = total_loss + loss_term
            valid_queries += 1
            pos_obj_det = float(pos_obj.detach().item())
            bg_obj_det = float(bg_obj.detach().item())
            pos_dists.append(pos_obj_det)
            bg_dists.append(bg_obj_det)
            gaps.append(float((bg_obj - pos_obj).detach().item()))
            pull_terms.append(float(pull_term.detach().item()))
            push_terms.append(float(push_term.detach().item()))
            coupled_terms.append(float(coupled_term.detach().item()))
            push_balances.append(float(push_balance.detach().item()))
            pos_masses.append(float(pos_mass.detach().item()))
            bg_masses.append(float(bg_mass.detach().item()))
            bg_candidate_counts.append(float(bg_select_stats["candidate_count"]))
            bg_selected_counts.append(float(bg_select_stats["selected_count"]))
            bg_selected_masses.append(float(selected_bg_mass.detach().item()))
            bg_selected_dists.append(float(bg_mean.detach().item()))
            bg_objective_effective_counts.append(float(bg_objective_stats["effective_count"]))
            bg_objective_top1_weights.append(float(bg_objective_stats["top1_weight"]))
            bg_objective_min_dists.append(float(bg_objective_stats["min_dist"]))
            pos_objective_dists.append(pos_obj_det)
            bg_objective_dists.append(bg_obj_det)

    if valid_queries == 0:
        stats = {
            "variant": str(variant),
            "normalize_embeddings": bool(normalize_embeddings),
            "bg_strategy": str(bg_strategy),
            "hard_topk_ratio": float(hard_topk_ratio),
            "hard_bg_min_weight": float(hard_bg_min_weight),
            "bg_aggregation": str(bg_aggregation),
            "bg_softmax_temperature": float(bg_softmax_temperature),
            "tail_topk_ratio": float(tail_topk_ratio),
            "valid_queries": 0,
            "pos_dist_mean": 0.0,
            "bg_dist_mean": 0.0,
            "gap_mean": 0.0,
            "pull_term_mean": 0.0,
            "push_term_mean": 0.0,
            "coupled_term_mean": 0.0,
            "push_balance_mean": 0.0,
            "pos_mass_mean": 0.0,
            "bg_mass_mean": 0.0,
            "bg_candidate_count_mean": 0.0,
            "bg_selected_count_mean": 0.0,
            "bg_selected_mass_mean": 0.0,
            "bg_selected_dist_mean": 0.0,
            "bg_objective_effective_count_mean": 0.0,
            "bg_objective_top1_weight_mean": 0.0,
            "bg_objective_min_dist_mean": 0.0,
            "pos_tail_count_mean": 0.0,
            "pos_tail_mass_mean": 0.0,
            "pos_tail_top1_weight_mean": 0.0,
            "bg_tail_count_mean": 0.0,
            "bg_tail_mass_mean": 0.0,
            "bg_tail_top1_weight_mean": 0.0,
            "pos_objective_dist_mean": 0.0,
            "bg_objective_dist_mean": 0.0,
            "pair_tail_count_mean": 0.0,
            "pair_violation_rate_mean": 0.0,
            "pair_margin_mean": 0.0,
            "pair_margin_p95_mean": 0.0,
        }
        return clip_embeddings.new_tensor(0.0), stats

    stats = {
        "variant": str(variant),
        "normalize_embeddings": bool(normalize_embeddings),
        "bg_strategy": str(bg_strategy),
        "hard_topk_ratio": float(hard_topk_ratio),
        "hard_bg_min_weight": float(hard_bg_min_weight),
        "bg_aggregation": str(bg_aggregation),
        "bg_softmax_temperature": float(bg_softmax_temperature),
        "tail_topk_ratio": float(tail_topk_ratio),
        "valid_queries": int(valid_queries),
        "pos_dist_mean": float(np.mean(pos_dists)),
        "bg_dist_mean": float(np.mean(bg_dists)),
        "gap_mean": float(np.mean(gaps)),
        "pull_term_mean": float(np.mean(pull_terms)),
        "push_term_mean": float(np.mean(push_terms)),
        "coupled_term_mean": float(np.mean(coupled_terms)),
        "push_balance_mean": float(np.mean(push_balances)),
        "pos_mass_mean": float(np.mean(pos_masses)),
        "bg_mass_mean": float(np.mean(bg_masses)),
        "bg_candidate_count_mean": float(np.mean(bg_candidate_counts)),
        "bg_selected_count_mean": float(np.mean(bg_selected_counts)),
        "bg_selected_mass_mean": float(np.mean(bg_selected_masses)),
        "bg_selected_dist_mean": float(np.mean(bg_selected_dists)),
        "bg_objective_effective_count_mean": float(np.mean(bg_objective_effective_counts)),
        "bg_objective_top1_weight_mean": float(np.mean(bg_objective_top1_weights)),
        "bg_objective_min_dist_mean": float(np.mean(bg_objective_min_dists)),
        "pos_tail_count_mean": float(np.mean(pos_tail_counts)),
        "pos_tail_mass_mean": float(np.mean(pos_tail_masses)),
        "pos_tail_top1_weight_mean": float(np.mean(pos_tail_top1_weights)),
        "bg_tail_count_mean": float(np.mean(bg_tail_counts)),
        "bg_tail_mass_mean": float(np.mean(bg_tail_masses)),
        "bg_tail_top1_weight_mean": float(np.mean(bg_tail_top1_weights)),
        "pos_objective_dist_mean": float(np.mean(pos_objective_dists)),
        "bg_objective_dist_mean": float(np.mean(bg_objective_dists)),
        "pair_tail_count_mean": float(np.mean(pair_tail_counts)),
        "pair_violation_rate_mean": float(np.mean(pair_violation_rates)),
        "pair_margin_mean": float(np.mean(pair_margin_means)),
        "pair_margin_p95_mean": float(np.mean(pair_margin_p95s)),
    }
    return total_loss / valid_queries, stats


def prototype_dist_loss(features):
    prototypes = torch.mean(features, dim=1, keepdim=True)
    dist = torch.mean(torch.abs(features - prototypes), dim=-1)
    return dist.mean()


def prototype_dist_loss_SupCon(features):
    from src.utils.supconloss import SupConLoss

    supcon = SupConLoss()
    labels = torch.tensor(list(range(0, features.size(0)))).cuda()
    return supcon(torch.nn.functional.normalize(features, p=2.0, dim=2), labels)


if __name__ == "__main__":
    import ipdb

    ipdb.set_trace()
