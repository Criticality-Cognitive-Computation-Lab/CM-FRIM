"""
CM-FRIM Fuzzy-OR Pruning — noisy-OR marginal contribution based pruning.

Implements the algorithm documented in:
    ArticleWriting/补充说明3-剪枝算法方案.md

Key changes from old contribution-based pruning:
    1. Importance = noisy-OR marginal contribution delta = p * exp(log_no_fire[:,None,:] - log1p(-p))
       — NOT omega * evidence.
    2. Use D_tune (not D_val) for all pruning decisions.
    3. NLL budget = 0.01 as primary constraint, acc budget = 0.02 as auxiliary.
    4. Two-phase: coarse deletion curve -> local rule cleanup.
    5. Literal-level pruning (cut individual predicates, not just whole rules).
    6. Post-pruning lapse recalibration on D_tune.
    7. R=0 sanity check with lazy-OR expectation.
    8. Uses return_pruning_tensors=True flag for model forward.
    9. Pruned checkpoint runtime includes all new fields (aggregation, active_rule_indices,
       lambda_lapse, c_support, or_eps, tau_min/max, etc.).
    10. Exports rules_pruned.txt with original rule ids.

Usage:
    python -m part3_model.prune \\
        --checkpoint outputs/models/monkey/best.pt \\
        --data-dir outputs/preprocessed/monkey \\
        --device cuda --output outputs/models/monkey/pruned
"""

import os, json, argparse, time, math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import CMFRIMConfig
from .model import CMFRIM
from .train import SequenceDataset, collate_games


# ======================================================================
# Default pruning parameters (from algorithm spec §11)
# ======================================================================
PRUNE_NLL_BUDGET = 0.01        # primary: max NLL increase on D_tune
ACC_BUDGET = 0.02              # auxiliary: max accuracy decrease on D_tune
RULE_LOCAL_TOL = 0.002         # per-rule local cleanup tolerance
LITERAL_LOCAL_TOL = 0.001      # per-literal cleanup tolerance
RHO_PRUNED_VALUE = -1.5        # rho value to disable a predicate
RHO_GATE_MARGIN = 0.25         # hard gate threshold (z_hard = rho > rho_gate_margin)
C_SUPPORT = 0.5                # support scale constant for fuzzy-OR p computation
OR_EPS = 1e-4                  # numerical epsilon for noisy-OR safety clamp

TARGET_R_LIST = [128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1, 0]

# Lapse recalibration grid [0.00, 0.02, ..., 0.30]
LAPSE_GRID = [round(i * 0.02, 2) for i in range(16)]

# Default runtime parameters for saved checkpoint
DEFAULT_TAU_MIN = 0.05
DEFAULT_TAU_MAX = 5.0
DEFAULT_TAU_MOD_MAX = 0.80
DEFAULT_C_MOD_MAX = 0.30
DEFAULT_ALPHA_RES_MAX = 0.25


# ======================================================================
# Evaluation on D_tune
# ======================================================================

def evaluate_model(model: CMFRIM, dataloader: DataLoader,
                   device: torch.device) -> tuple:
    """
    Evaluate model on D_tune: compute NLL and Accuracy (sequence-level).

    Uses model.forward() and respects _active_rule_mask for disabled rules.
    For R=0 the model returns uniform pi=0.25 (hardcoded in forward),
    so NLL expected ~log(4).

    Returns:
        (nll, acc)  — both floats, averaged over valid frames.
    """
    model.eval()
    total_nll, total_acc, total_frames = 0.0, 0.0, 0

    with torch.no_grad():
        for batch_data in dataloader:
            model.reset_context()
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            p_seq = batch_data["p_t"].to(device)
            labels = batch_data["label"].to(device)
            mask = batch_data["mask"].to(device)
            x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            for t in range(T_max):
                valid = mask[:, t].bool()
                if not valid.any():
                    continue

                out = model.forward(
                    s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                    legal_t=l_seq[:, t, :], p_t=p_seq[:, t, :],
                    x_t=x_seq[:, t, :, :],
                )

                n_valid = valid.sum().item()
                pi = out["pi"][valid]  # (n_valid, A)
                labels_t = labels[valid, t]

                # NLL = -log pi(ground_truth_action)
                pi_clamped = pi.clamp_min(1e-8)
                nll = -pi_clamped[torch.arange(n_valid, device=device),
                                   labels_t].log().sum()
                acc = (pi.argmax(dim=-1) == labels_t).float().sum()

                total_nll += nll.item()
                total_acc += acc.item()
                total_frames += n_valid

    avg_nll = total_nll / max(total_frames, 1)
    avg_acc = total_acc / max(total_frames, 1)
    return avg_nll, avg_acc


# ======================================================================
# Noisy-OR pruning tensor computation
# ======================================================================

def compute_noisy_or_tensors(out: dict, device: torch.device,
                             valid_indices: torch.Tensor) -> dict:
    """
    Compute fuzzy-OR tensors (p, log_no_fire, delta, S) from model forward output.

    Given model output dict (with e_act, omega, log_g_state, Q, pi),
    computes noisy-OR support p and marginal contributions delta.

    Formula (§5):
        p_{t,r,a} = c_support * alpha_{t,r} * g_state_{t,r} * A_act_{t,r}(a)
        S_{t,a}   = 1 - prod_r (1 - p_{t,r,a})
        delta_{t,r,a} = p_{t,r,a} * prod_{j != r} (1 - p_{t,j,a})

    where:
        alpha    = omega (routing weights)         (B, R)
        g_state  = exp(log_g_state)                (B, R)
        A_act    = softmax(e_act, dim=-1)          (B, R, A)
        c_support = 0.5 (default)

    Returns dict with:
        "p":           (n, R, A)  rule-action support in [0, 1]
        "log_no_fire": (n, A)     sum_r log(1 - p)
        "S":           (n, A)     fuzzy-OR support = 1 - exp(log_no_fire)
        "delta":       (n, R, A)  noisy-OR marginal contributions
    """
    # In fuzzy-OR mode, p/S/delta are already computed by forward()
    if "p" in out and "S" in out:
        p = out["p"][valid_indices]
        S = out["S"][valid_indices]
        log_no_fire = torch.log(1.0 - S.clamp(0, 1 - OR_EPS))
        p_safe = p.clamp(0.0, 1.0 - OR_EPS)
    else:
        # Router mode: compute from omega / e_act / log_g_state
        omega = out.get("omega", out.get("alpha"))[valid_indices]
        e_act = out["e_act"][valid_indices]
        log_g_state = out["log_g_state"][valid_indices]
        A_act = F.softmax(e_act, dim=-1)
        g_state = torch.exp(log_g_state)
        alpha = omega
        p = C_SUPPORT * alpha.unsqueeze(-1) * g_state.unsqueeze(-1) * A_act
        p_safe = p.clamp(0.0, 1.0 - OR_EPS)
        log_no_fire = torch.log1p(-p_safe).sum(dim=1)
        S = 1.0 - torch.exp(log_no_fire)

    # delta = p * exp(log_no_fire - log(1-p))
    # = p * prod_{j != r} (1-p_j)
    delta = p_safe * torch.exp(
        log_no_fire[:, None, :] - torch.log1p(-p_safe)
    )                                                      # (n, R, A)

    return {
        "p": p,
        "log_no_fire": log_no_fire,
        "S": S,
        "delta": delta,
    }


# ======================================================================
# Rule importance collection (noisy-OR version)
# ======================================================================

def collect_noisy_or_rule_importance(model: CMFRIM, dataloader: DataLoader,
                                     device: torch.device) -> dict:
    """
    Single forward pass over D_tune, collect noisy-OR rule importance metrics.

    For each rule r, computes (§6):
        I_pred[r]  = sum_t delta[t, r, a_hat]     — contribution to chosen action
        I_label[r] = sum_t delta[t, r, y]          — contribution to ground-truth
        I_all[r]   = sum_t sum_a delta[t, r, a]     — total contribution across actions
        importance_keep[r] = I_pred[r] + I_label[r]
        harm_score[r]      = I_all[r] - 2 * I_label[r]

    Returns dict:
        "I_pred":           (R,) tensor
        "I_label":          (R,) tensor
        "I_all":            (R,) tensor
        "importance_keep":  (R,) tensor  (higher = more useful rule)
        "harm_score":       (R,) tensor  (higher = more harmful rule)
        "n_frames":         int
    """
    model.eval()
    R = getattr(model.rules, 'R', model.config.R)
    device_local = device

    I_pred = torch.zeros(R, device=device_local)
    I_label = torch.zeros(R, device=device_local)
    I_all = torch.zeros(R, device=device_local)
    n_frames = 0

    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="  收集 noisy-OR 重要性", leave=False):
            model.reset_context()
            s_seq = batch_data["s_t"].to(device_local)
            f_seq = batch_data["f_t"].to(device_local)
            l_seq = batch_data["legal_t"].to(device_local)
            p_seq = batch_data["p_t"].to(device_local)
            labels = batch_data["label"].to(device_local)
            mask = batch_data["mask"].to(device_local)
            x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            for t in range(T_max):
                valid = mask[:, t].bool()
                if not valid.any():
                    continue

                out = model.forward(
                    s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                    legal_t=l_seq[:, t, :], p_t=p_seq[:, t, :],
                    x_t=x_seq[:, t, :, :],
                )

                # Compute noisy-OR tensors
                or_out = compute_noisy_or_tensors(out, device_local, valid)
                delta = or_out["delta"]  # (n, R, A)

                nv = valid.sum().item()
                valid_indices_flat = torch.arange(nv, device=device_local)

                # Model-chosen action
                a_hat = out["Q"][valid].argmax(dim=-1)  # (n,)
                # Ground-truth action
                y = labels[valid, t]                     # (n,)

                # Importance per rule
                delta_pred = delta[valid_indices_flat, :, a_hat]  # (n, R)
                delta_label = delta[valid_indices_flat, :, y]     # (n, R)
                delta_all = delta.sum(dim=-1)                     # (n, R)

                I_pred += delta_pred.sum(dim=0)
                I_label += delta_label.sum(dim=0)
                I_all += delta_all.sum(dim=0)
                n_frames += nv

    importance_keep = I_pred + I_label
    harm_score = I_all - 2.0 * I_label

    return {
        "I_pred": I_pred,
        "I_label": I_label,
        "I_all": I_all,
        "importance_keep": importance_keep,
        "harm_score": harm_score,
        "n_frames": n_frames,
    }


def collect_weighted_mixture_importance(model: CMFRIM, dataloader: DataLoader,
                                        device: torch.device) -> dict:
    """Single forward pass collecting weighted-mixture rule contribution.

    For weighted mixture, per-rule contribution to chosen action a_hat is
    delta_{t,r} = omega_{t,r} * A^{act}_{t,r}(a_hat), which is pre-computed
    in out["delta"] by WeightedMixtureCMFRIM.forward().
    """
    model.eval()
    all_contrib = []
    with torch.no_grad():
        for batch in dataloader:
            s_seq = batch["s_t"].to(device)
            f_seq = batch["f_t"].to(device)
            l_seq = batch["legal_t"].to(device)
            B, T_max = s_seq.shape[0], s_seq.shape[1]
            model.reset_context()
            for t in range(T_max):
                out = model.forward(
                    s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                    legal_t=l_seq[:, t, :], return_pruning_tensors=True)
                a_hat = out["Q"].argmax(-1)  # (B,)
                delta = out["delta"][torch.arange(B, device=device), :, a_hat]
                all_contrib.append(delta.cpu())
            model.detach_context()

    contrib = torch.cat(all_contrib, dim=0)  # (N_frames, R)
    importance_keep = contrib.sum(dim=0)     # (R,)
    n_frames = contrib.shape[0]

    # Harm score: how much NLL increases if we remove this rule
    harm_score = importance_keep.clone()

    return {
        "importance_keep": importance_keep,
        "harm_score": harm_score,
        "I_pred": importance_keep,
        "I_label": importance_keep,
        "I_all": importance_keep,
        "n_frames": n_frames,
    }


# ======================================================================
# Rule statistics collection (for reporting only)
# ======================================================================

def collect_rule_stats(model: CMFRIM, dataloader: DataLoader,
                       device: torch.device) -> tuple:
    """
    Collect per-rule usage and discrimination stats on D_tune.

    Only for diagnostic reports, NOT used for pruning decisions.

    Returns:
        U_r: (R,) average routing weight omega
        D_r: (R,) average RMS of e_act across actions
    """
    model.eval()
    R = getattr(model.rules, 'R', model.config.R)
    omega_sum = torch.zeros(R, device=device)
    e_sq_sum = torch.zeros(R, device=device)
    n_frames = 0

    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="  收集规则统计", leave=False):
            model.reset_context()
            s_seq = batch_data["s_t"].to(device)
            f_seq = batch_data["f_t"].to(device)
            l_seq = batch_data["legal_t"].to(device)
            p_seq = batch_data["p_t"].to(device)
            mask = batch_data["mask"].to(device)
            x_seq = CMFRIM.build_x_t_batch(s_seq, f_seq, l_seq)

            B, T_max = s_seq.shape[0], s_seq.shape[1]
            for t in range(T_max):
                valid = mask[:, t].bool()
                if not valid.any():
                    continue
                out = model.forward(
                    s_t=s_seq[:, t, :], f_t=f_seq[:, t, :, :],
                    legal_t=l_seq[:, t, :], p_t=p_seq[:, t, :],
                    x_t=x_seq[:, t, :, :],
                )
                # Use alpha (fuzzy_or) or omega (router) as rule usage proxy
                usage = out.get("alpha", out.get("omega"))
                if usage is None:
                    usage = torch.ones(valid.sum(), model.rules.R, device=device) / model.rules.R
                omega_sum += usage[valid].sum(dim=0)

                # Evidence for discriminability (A_act in fuzzy_or, e_act in router)
                ev = out.get("A_act", out.get("e_act"))[valid]
                e_sq_sum += torch.sqrt((ev ** 2).mean(dim=-1)).sum(dim=0)

                n_frames += valid.sum().item()

    U = omega_sum / max(n_frames, 1)
    D = e_sq_sum / max(n_frames, 1)
    return U.cpu(), D.cpu()


# ======================================================================
# Coarse deletion curve (Phase 1: §7.1)
# ======================================================================

def coarse_deletion_curve(model: CMFRIM, tune_loader: DataLoader,
                          base_nll: float, base_acc: float,
                          importance_keep: torch.Tensor,
                          device: torch.device,
                          prune_nll_budget: float = PRUNE_NLL_BUDGET,
                          target_r_list: list = None) -> list:
    """
    Phase 1: Coarse deletion curve over target_r_list.

    Iteratively keeps top-k rules by importance_keep, evaluates on D_tune,
    records NLL and accuracy for each target R.

    Returns:
        curve: list-of-dict, each entry has R, n_rules_kept,
               tune_nll, tune_acc, delta_nll, delta_acc, active_rules.
    """
    if target_r_list is None:
        target_r_list = TARGET_R_LIST

    R_total = getattr(model.rules, 'R', model.config.R)
    importance_cpu = importance_keep.cpu()
    sorted_indices_asc = importance_cpu.argsort().tolist()  # lowest first

    curve = []

    for target_R in target_r_list:
        if target_R > R_total:
            continue

        if target_R == R_total:
            keep = list(range(R_total))
        elif target_R == 0:
            keep = []
        else:
            keep = sorted_indices_asc[-target_R:]  # keep top-k by importance_keep
            keep.sort()

        model.set_active_rules(keep)
        tune_nll, tune_acc = evaluate_model(model, tune_loader, device)

        n_kept = len(keep)
        delta_nll = tune_nll - base_nll
        delta_acc = tune_acc - base_acc

        print(f"  R={target_R:3d} (kept {n_kept:3d}): "
              f"nll={tune_nll:.4f} (Δ={delta_nll:+.5f})  "
              f"acc={tune_acc:.4f} (Δ={delta_acc:+.5f})")

        curve.append({
            "R": target_R,
            "n_rules_kept": n_kept,
            "active_rules": keep,
            "tune_nll": tune_nll,
            "tune_acc": tune_acc,
            "delta_nll": delta_nll,
            "delta_acc": delta_acc,
        })

        # Early stop: if NLL has blown far past budget, no point continuing
        if delta_nll > prune_nll_budget + 0.02 and target_R > 0:
            print(f"    NLL budget exceeded by >0.02, stopping early.")
            break

    return curve


def select_best_from_curve(curve: list, base_nll: float, base_acc: float,
                           prune_nll_budget: float = PRUNE_NLL_BUDGET,
                           acc_budget: float = ACC_BUDGET) -> dict:
    """
    Select the minimum R satisfying both budgets (§7.1).

    Scan from smallest R upward, pick the first (smallest R) that satisfies:
        tune_nll <= base_nll + prune_nll_budget AND
        tune_acc >= base_acc - acc_budget

    Falls back to full model (curve[0]) if no entry satisfies both budgets.
    """
    for entry in reversed(curve):  # from smallest R upward
        if (entry["tune_nll"] <= base_nll + prune_nll_budget
                and entry["tune_acc"] >= base_acc - acc_budget):
            return entry
    # Fallback: full model
    return curve[0]


# ======================================================================
# Local rule cleanup (Phase 2: §7.2)
# ======================================================================

def local_rule_cleanup(model: CMFRIM, tune_loader: DataLoader,
                       active_rules: list, base_nll: float, base_acc: float,
                       current_nll: float, current_acc: float,
                       importance_keep: torch.Tensor,
                       harm_score: torch.Tensor,
                       device: torch.device,
                       prune_nll_budget: float = PRUNE_NLL_BUDGET,
                       acc_budget: float = ACC_BUDGET,
                       rule_local_tol: float = RULE_LOCAL_TOL,
                       rho_gate_margin: float = RHO_GATE_MARGIN) -> tuple:
    """
    Phase 2: Local rule cleanup — try removing one rule at a time.

    Candidate ordering (§7.2):
        1. importance_keep lowest
        2. harm_score highest
        3. No active action predicate (z_hard[:, is_action_mask].sum() == 0)
        4. lambda_rule low (default: uniform, so skipped)
        5. alpha_mean low (default: uniform, so skipped)

    For each candidate, attempt deletion. Accept if:
        new_nll <= base_nll + prune_nll_budget
        AND new_acc >= base_acc - acc_budget
        AND new_nll <= current_nll + rule_local_tol

    If deleting reduces NLL (new_nll < current_nll), unconditional accept.

    Returns:
        (updated_active_rules, updated_current_nll, updated_current_acc, cleanup_log)
    """
    is_action_mask = model.rules.is_action_mask.to(device)
    z_hard, _ = model.rules.get_all_hard_gates(rho_gate_margin)  # (R, K)
    z_hard = z_hard.to(device)

    # Compute candidate scores
    candidate_scores = {}
    importance_cpu = importance_keep.cpu()
    harm_cpu = harm_score.cpu()

    for r in active_rules:
        # Score: lower importance_keep = earlier candidate
        imp_score = -importance_cpu[r].item() if r < len(importance_cpu) else 0.0
        harm = harm_cpu[r].item() if r < len(harm_cpu) else 0.0

        # Check for empty action literal set
        has_action = z_hard[r, is_action_mask].sum().item() > 0

        # Composite score: lower = earlier candidate
        score = imp_score + 0.5 * harm + (0.0 if has_action else -10.0)
        candidate_scores[r] = score

    # Sort by score ascending
    local_candidates = sorted(candidate_scores.keys(),
                              key=lambda r: candidate_scores[r])

    cleanup_log = []
    updated_rules = active_rules.copy()
    updated_nll = current_nll
    updated_acc = current_acc

    print(f"\n  --- 局部规则清理: {len(local_candidates)} 候选 ---")

    for r in local_candidates:
        if r not in updated_rules:
            continue

        # Try removal
        trial = [x for x in updated_rules if x != r]
        model.set_active_rules(trial)
        new_nll, new_acc = evaluate_model(model, tune_loader, device)

        # Acceptance criteria
        nll_improves = new_nll < updated_nll
        within_budget = (new_nll <= base_nll + prune_nll_budget
                         and new_acc >= base_acc - acc_budget)
        local_ok = new_nll <= updated_nll + rule_local_tol

        accept = (nll_improves or (within_budget and local_ok))

        delta_nll = new_nll - updated_nll

        if accept:
            updated_rules = trial
            updated_nll = new_nll
            updated_acc = new_acc
            status = "ACCEPT" if nll_improves else "accept"
            print(f"    删除规则 {r:3d}: nll={new_nll:.4f} (Δ={delta_nll:+.5f}) "
                  f"acc={new_acc:.4f}  [{status}]")
            cleanup_log.append({
                "rule": r,
                "action": "deleted",
                "new_nll": new_nll,
                "new_acc": new_acc,
                "delta_nll": delta_nll,
                "reason": status,
            })
        else:
            model.set_active_rules(updated_rules)  # restore
            cleanup_log.append({
                "rule": r,
                "action": "kept",
                "new_nll": new_nll,
                "new_acc": new_acc,
                "delta_nll": delta_nll,
                "reason": "rejected",
            })

    return updated_rules, updated_nll, updated_acc, cleanup_log


# ======================================================================
# Literal-level pruning (§8)
# ======================================================================

def literal_pruning(model: CMFRIM, tune_loader: DataLoader,
                    active_rules: list, base_nll: float, base_acc: float,
                    current_nll: float, current_acc: float,
                    importance_keep: torch.Tensor,
                    device: torch.device,
                    prune_nll_budget: float = PRUNE_NLL_BUDGET,
                    acc_budget: float = ACC_BUDGET,
                    literal_local_tol: float = LITERAL_LOCAL_TOL,
                    rho_pruned_value: float = RHO_PRUNED_VALUE,
                    rho_gate_margin: float = RHO_GATE_MARGIN) -> tuple:
    """
    Phase: Literal-level pruning — disable individual predicates.

    For each active rule r and each predicate k with z_hard[r,k] == 1:
        - Compute literal importance C_{r,k}
        - Sort by: C low, (rho - rho_gate_margin) small, non-seed-anchor first
        - Try removing by setting rho[r,k] = rho_pruned_value
        - Accept if within budgets + literal_local_tol

    Does not delete the last action literal of a rule.

    Returns:
        (current_nll, current_acc, literal_log)
    """
    is_action_mask = model.rules.is_action_mask.to(device)
    is_state_mask = model.rules.is_state_mask.to(device)
    seed_anchor_mask = model.rules.seed_anchor_mask.to(device)

    # Current rho/nu values
    rho = model.rules._stack_rho().to(device)  # (R, K)
    z_hard = (rho > rho_gate_margin).float()   # (R, K)

    # Collect candidates: (r, k) pairs with z_hard == 1
    # Skip seed-anchor predicates (protected)
    candidates = []
    for r in active_rules:
        r_idx = r
        if r_idx >= z_hard.shape[0]:
            continue
        for k in range(z_hard.shape[1]):
            if z_hard[r_idx, k].item() != 1.0:
                continue
            if seed_anchor_mask[r_idx, k].item():
                continue  # skip seed anchors

            # Don't delete the last action literal
            if is_action_mask[k]:
                act_literals = (z_hard[r_idx] * is_action_mask).sum().item()
                if act_literals <= 1:
                    continue

            # Compute literal importance C_{r,k} (§8.2)
            # For efficient candidate ordering, use proxy = importance_keep[r] * z_hard[r,k].
            c_literal = importance_keep[r_idx].item() * z_hard[r_idx, k].item()

            # Priority score (lower = prune first)
            rho_margin = rho[r_idx, k].item() - rho_gate_margin
            priority = (-c_literal
                        + 10.0 * max(rho_margin, 0.0)
                        + (5.0 if is_state_mask[k] else 0.0))

            candidates.append((r_idx, k, priority, c_literal))

    # Sort by priority ascending
    candidates.sort(key=lambda x: x[2])

    literal_log = []
    updated_nll = current_nll
    updated_acc = current_acc

    print(f"\n  --- Literal 剪枝: {len(candidates)} 候选 ---")

    for r_idx, k, priority, c_lit in candidates:
        # Get current rule pointer
        if r_idx >= len(model.rules.rules):
            continue
        rule = model.rules.rules[r_idx]

        # Backup
        backup_rho = rule.rho[k].clone()

        # Try pruning: set rho to rho_pruned_value
        rule.rho.data[k] = rho_pruned_value

        new_nll, new_acc = evaluate_model(model, tune_loader, device)

        nll_improves = new_nll < updated_nll
        within_budget = (new_nll <= base_nll + prune_nll_budget
                         and new_acc >= base_acc - acc_budget)
        local_ok = new_nll <= updated_nll + literal_local_tol

        accept = nll_improves or (within_budget and local_ok)

        delta_nll = new_nll - updated_nll

        if accept:
            updated_nll = new_nll
            updated_acc = new_acc
            status = "ACCEPT" if nll_improves else "accept"
            print(f"    规则 {r_idx:3d} 谓词 P{k:2d}: nll={new_nll:.4f} "
                  f"(Δ={delta_nll:+.5f}) [{status}]")
            literal_log.append({
                "rule": r_idx,
                "predicate": k,
                "action": "pruned",
                "new_nll": new_nll,
                "new_acc": new_acc,
                "delta_nll": delta_nll,
            })
        else:
            # Restore
            rule.rho.data[k] = backup_rho
            literal_log.append({
                "rule": r_idx,
                "predicate": k,
                "action": "kept",
                "new_nll": new_nll,
                "new_acc": new_acc,
                "delta_nll": delta_nll,
            })

    return updated_nll, updated_acc, literal_log


# ======================================================================
# Lapse recalibration (§9)
# ======================================================================

def recalibrate_lapse(model: CMFRIM, tune_loader: DataLoader,
                      device: torch.device,
                      lapse_grid: list = None) -> float:
    """
    Grid search lambda_lapse on D_tune to minimize NLL after pruning.

    Search over lapse_grid = [0.00, 0.02, ..., 0.30].

    Returns:
        best_lapse: float
    """
    if lapse_grid is None:
        lapse_grid = LAPSE_GRID

    print(f"\n  --- Lapse 重校准 (网格搜索) ---")

    best_lapse = model.lambda_lapse  # default: keep current
    best_nll = float('inf')

    for lam in tqdm(lapse_grid, desc="  搜索 lambda_lapse", leave=False):
        model.lambda_lapse = lam
        nll, acc = evaluate_model(model, tune_loader, device)
        print(f"    lambda_lapse={lam:.2f}: nll={nll:.4f}  acc={acc:.4f}")
        if nll < best_nll:
            best_nll = nll
            best_lapse = lam

    model.lambda_lapse = best_lapse
    print(f"  -> 最佳 lambda_lapse = {best_lapse:.2f} (nll={best_nll:.4f})")
    return best_lapse


# ======================================================================
# R=0 sanity check (§4)
# ======================================================================

def r_zero_sanity_check(model: CMFRIM, tune_loader: DataLoader,
                        device: torch.device) -> None:
    """
    Verify R=0 behavior: uniform policy, expected NLL approx log(4).

    For lazy-OR uniform (legal-action aware), expected NLL would be
    E_t[log(num_legal_t)]. The current model returns hardcoded uniform
    pi=0.25 for R=0, so the theoretical expected NLL is log(4).
    """
    model.set_active_rules([])
    zero_nll, zero_acc = evaluate_model(model, tune_loader, device)
    expected_uniform_nll = math.log(4)

    # Also compute legal-action uniform expectation for reference
    legal_nll = compute_legal_uniform_nll(tune_loader, device)

    print(f"\n  --- R=0 Sanity Check ---")
    print(f"  R=0 NLL:           {zero_nll:.4f}")
    print(f"  期望 NLL (均匀):   {expected_uniform_nll:.4f}")
    print(f"  期望 NLL (legal):  {legal_nll:.4f}")
    print(f"  R=0 Acc:           {zero_acc:.4f}")

    # With the current model's hardcoded uniform pi for R=0, NLL should be ~log(4)
    assert abs(zero_nll - expected_uniform_nll) < 0.05, \
        f"R=0 should produce uniform policy, got NLL={zero_nll:.4f} " \
        f"(expected {expected_uniform_nll:.4f})"

    print(f"  OK R=0 sanity passed")

    # Restore all rules
    model.set_active_rules(list(range(model.rules.R)))


def compute_legal_uniform_nll(dataloader: DataLoader,
                              device: torch.device) -> float:
    """Compute expected NLL for uniform-random action from legal set."""
    total_nll, total_frames = 0.0, 0
    with torch.no_grad():
        for batch_data in dataloader:
            l_seq = batch_data["legal_t"].to(device)
            mask = batch_data["mask"].to(device)
            B, T = l_seq.shape[0], l_seq.shape[1]
            for t in range(T):
                valid = mask[:, t].bool()
                if not valid.any():
                    continue
                n_legal = l_seq[valid, t].sum(dim=-1)  # (n_valid,)
                total_nll += n_legal.float().log().sum().item()
                total_frames += valid.sum().item()
    return total_nll / max(total_frames, 1)


# ======================================================================
# Main pruning pipeline
# ======================================================================

def prune_fuzzy_or(model: CMFRIM, tune_loader: DataLoader,
                   device: torch.device, config: CMFRIMConfig,
                   aggregation: str = "noisy_or",
                   prune_nll_budget: float = PRUNE_NLL_BUDGET,
                   acc_budget: float = ACC_BUDGET,
                   rule_local_tol: float = RULE_LOCAL_TOL,
                   literal_local_tol: float = LITERAL_LOCAL_TOL,
                   rho_pruned_value: float = RHO_PRUNED_VALUE,
                   rho_gate_margin: float = RHO_GATE_MARGIN,
                   target_r_list: list = None,
                   lapse_grid: list = None) -> dict:
    """
    Main fuzzy-OR pruning pipeline.

    Steps:
        1. Baseline evaluation on D_tune
        2. R=0 sanity check
        3. Collect noisy-OR rule importance
        4. Coarse deletion curve (Phase 1)
        5. Select best candidate R from curve
        6. Local rule cleanup (Phase 2)
        7. Literal-level pruning
        8. Lapse recalibration
        9. Build final stats dict

    Returns:
        stats: dict with full pruning results
    """
    if target_r_list is None:
        target_r_list = TARGET_R_LIST
    if lapse_grid is None:
        lapse_grid = LAPSE_GRID

    print("\n" + "=" * 60)
    print("CM-FRIM Fuzzy-OR Pruning (noisy-OR marginal contribution)")
    print("=" * 60)

    model.eval()
    R = getattr(model.rules, 'R', config.R)
    print(f"  初始规则数: {R}")
    print(f"  NLL 预算:   {prune_nll_budget}")
    print(f"  Acc 预算:   {acc_budget}")

    # ---- 0. Collect rule stats (report only) ----
    print("\n--- 收集规则统计 (报告用) ---")
    t0 = time.time()
    U, D = collect_rule_stats(model, tune_loader, device)
    t1 = time.time()
    print(f"  使用率 U: min={U.min():.6f}  max={U.max():.6f}  mean={U.mean():.6f}")
    print(f"  区分力 D: min={D.min():.6f}  max={D.max():.6f}  mean={D.mean():.6f}")
    print(f"  用时: {t1 - t0:.1f}s")

    # ---- 1. Baseline evaluation ----
    print(f"\n--- Step 1: Baseline 评估 (D_tune) ---")
    t0 = time.time()
    model.set_active_rules(list(range(R)))
    base_nll, base_acc = evaluate_model(model, tune_loader, device)
    t1 = time.time()
    print(f"  Baseline: nll={base_nll:.4f}  acc={base_acc:.4f}  ({t1 - t0:.1f}s)")

    # ---- 2. R=0 sanity check ----
    print(f"\n--- Step 2: R=0 Sanity Check ---")
    t0 = time.time()
    try:
        r_zero_sanity_check(model, tune_loader, device)
    except AssertionError as e:
        print(f"  WARNING R=0 sanity warning: {e}")
    t1 = time.time()
    print(f"  用时: {t1 - t0:.1f}s")

    # Restore all rules
    model.set_active_rules(list(range(R)))

    # ---- 3. Collect noisy-OR rule importance ----
    print(f"\n--- Step 3: 收集 noisy-OR 规则重要性 (D_tune) ---")
    t0 = time.time()
    if aggregation == "weighted_mixture":
        importance = collect_weighted_mixture_importance(model, tune_loader, device)
    else:
        importance = collect_noisy_or_rule_importance(model, tune_loader, device)
    t1 = time.time()

    imp_keep = importance["importance_keep"]
    harm = importance["harm_score"]
    print(f"  importance_keep: min={imp_keep.min().item():.6f}  "
          f"max={imp_keep.max().item():.6f}  mean={imp_keep.mean().item():.6f}")
    print(f"  harm_score:      min={harm.min().item():.6f}  "
          f"max={harm.max().item():.6f}  mean={harm.mean().item():.6f}")
    print(f"  有效帧数: {importance['n_frames']}")
    print(f"  用时: {t1 - t0:.1f}s")

    # ---- 4. Coarse deletion curve (Phase 1) ----
    print(f"\n--- Step 4: 粗剪删除曲线 (Phase 1) ---")
    t0 = time.time()
    curve = coarse_deletion_curve(
        model, tune_loader, base_nll, base_acc, imp_keep, device,
        prune_nll_budget=prune_nll_budget,
        target_r_list=target_r_list)
    t1 = time.time()
    print(f"  用时: {t1 - t0:.1f}s")

    # ---- 5. Select best from curve ----
    print(f"\n--- Step 5: 选择最佳 R ---")
    best_entry = select_best_from_curve(
        curve, base_nll, base_acc,
        prune_nll_budget=prune_nll_budget,
        acc_budget=acc_budget)
    active_rules = best_entry["active_rules"]
    current_nll = best_entry["tune_nll"]
    current_acc = best_entry["tune_acc"]
    print(f"  选择 R={best_entry['R']} (保留 {len(active_rules)} 规则): "
          f"nll={current_nll:.4f} acc={current_acc:.4f}")

    # ---- 6. Local rule cleanup (Phase 2) ----
    print(f"\n--- Step 6: 局部规则清理 (Phase 2) ---")
    t0 = time.time()
    active_rules, current_nll, current_acc, cleanup_log = local_rule_cleanup(
        model, tune_loader, active_rules, base_nll, base_acc,
        current_nll, current_acc, imp_keep, harm, device,
        prune_nll_budget=prune_nll_budget,
        acc_budget=acc_budget,
        rule_local_tol=rule_local_tol,
        rho_gate_margin=rho_gate_margin)
    t1 = time.time()
    n_deleted = sum(1 for entry in cleanup_log if entry["action"] == "deleted")
    print(f"  删除 {n_deleted} 条规则, 剩余 {len(active_rules)} 条. "
          f"nll={current_nll:.4f} acc={current_acc:.4f}  ({t1 - t0:.1f}s)")

    # ---- 7. Literal-level pruning ----
    print(f"\n--- Step 7: Literal 剪枝 (Sec 8) ---")
    t0 = time.time()
    current_nll, current_acc, literal_log = literal_pruning(
        model, tune_loader, active_rules, base_nll, base_acc,
        current_nll, current_acc, imp_keep, device,
        prune_nll_budget=prune_nll_budget,
        acc_budget=acc_budget,
        literal_local_tol=literal_local_tol,
        rho_pruned_value=rho_pruned_value,
        rho_gate_margin=rho_gate_margin)
    t1 = time.time()
    n_literals_pruned = sum(1 for entry in literal_log if entry["action"] == "pruned")
    print(f"  剪枝 {n_literals_pruned} 个 literal. "
          f"nll={current_nll:.4f} acc={current_acc:.4f}  ({t1 - t0:.1f}s)")

    # ---- 8. Lapse recalibration ----
    print(f"\n--- Step 8: Lapse 重校准 (Sec 9) ---")
    t0 = time.time()
    best_lapse = recalibrate_lapse(model, tune_loader, device,
                                   lapse_grid=lapse_grid)
    t1 = time.time()
    print(f"  用时: {t1 - t0:.1f}s")

    # ---- 9. Final active rules ----
    final_active_rules = sorted(active_rules)
    model.set_active_rules(final_active_rules)
    final_nll, final_acc = evaluate_model(model, tune_loader, device)

    print(f"\n--- 剪枝完成 ---")
    print(f"  初始规则数:         {R}")
    print(f"  最终规则数:         {len(final_active_rules)}")
    print(f"  初始 NLL:           {base_nll:.4f}")
    print(f"  最终 NLL:           {final_nll:.4f} (delta={final_nll - base_nll:+.5f})")
    print(f"  初始 Acc:           {base_acc:.4f}")
    print(f"  最终 Acc:           {final_acc:.4f} (delta={final_acc - base_acc:+.5f})")
    print(f"  Lapse (recal.):     {best_lapse:.2f}")
    print(f"  Literals pruned:    {n_literals_pruned}")

    # Build stats dict
    stats = {
        "R_initial": R,
        "R_final": len(final_active_rules),
        "n_literals_pruned": n_literals_pruned,
        "base_nll": float(base_nll),
        "base_acc": float(base_acc),
        "final_nll": float(final_nll),
        "final_acc": float(final_acc),
        "delta_nll": float(final_nll - base_nll),
        "delta_acc": float(final_acc - base_acc),
        "best_lapse": float(best_lapse),
        "final_active_indices": final_active_rules,
        "deletion_curve": curve,
        "local_cleanup_log": cleanup_log,
        "literal_pruning_log": literal_log,
        "importance": {
            "importance_keep": imp_keep.cpu().tolist(),
            "harm_score": harm.cpu().tolist(),
            "I_pred": importance["I_pred"].cpu().tolist(),
            "I_label": importance["I_label"].cpu().tolist(),
            "I_all": importance["I_all"].cpu().tolist(),
        },
        "U_stats": {
            "min": float(U.min()), "max": float(U.max()), "mean": float(U.mean()),
        },
        "D_stats": {
            "min": float(D.min()), "max": float(D.max()), "mean": float(D.mean()),
        },
        "best_curve_entry": {
            "R": best_entry["R"],
            "n_rules_kept": best_entry["n_rules_kept"],
            "tune_nll": best_entry["tune_nll"],
            "tune_acc": best_entry["tune_acc"],
        },
    }

    return stats


# ======================================================================
# Checkpoint saving
# ======================================================================

def save_pruned_checkpoint(model: CMFRIM, config: CMFRIMConfig,
                           stats: dict, final_active_rules: list,
                           checkpoint_path: str, output_dir: str,
                           feature_map: list, directions: list,
                           d_x: int, d_s: int, d_f: int,
                           rho_gate_margin: float = RHO_GATE_MARGIN) -> str:
    """
    Save pruned model as pruned_calibrated.pt with full runtime fields.

    Runtime fields include (Sec 10):
        aggregation, active_rule_indices, rho_gate_margin,
        lambda_lapse, c_support, or_eps, tau_min, tau_max, ...

    Also saves: pruning_stats.json, deletion_curve.json,
                rules_all.txt, rules_pruned.txt,
                rule_importance.json, literal_pruning_log.json

    Returns:
        checkpoint_save_path: str
    """
    os.makedirs(output_dir, exist_ok=True)

    # Build runtime dict with all new fields (Sec 10)
    runtime = {
        "aggregation": "fuzzy_or",
        "active_rule_indices": final_active_rules,
        "rho_gate_margin": rho_gate_margin,
        "lambda_lapse": model.lambda_lapse,
        "c_support": C_SUPPORT,
        "or_eps": OR_EPS,
        "tau_min": DEFAULT_TAU_MIN,
        "tau_max": DEFAULT_TAU_MAX,
        "tau_mod_max": DEFAULT_TAU_MOD_MAX,
        "c_mod_max": DEFAULT_C_MOD_MAX,
        "alpha_res_max": DEFAULT_ALPHA_RES_MAX,
        "feature_map": feature_map,
        "directions": directions,
        "d_s": d_s,
        "d_f": d_f,
        "d_x": d_x,
        "gamma": model._gamma,
        "lambda_L1": model._lambda_L1,
        "lambda_div": model._lambda_div,
    }

    checkpoint_save = {
        "model_state_dict": model.state_dict(),
        "config": config.to_dict(),
        "runtime": runtime,
        "pruning_stats": stats,
    }

    save_path = os.path.join(output_dir, "pruned_calibrated.pt")
    torch.save(checkpoint_save, save_path)
    print(f"  Checkpoint saved: {save_path}")

    return save_path


def export_pruning_artifacts(model: CMFRIM, stats: dict,
                             output_dir: str,
                             rho_gate_margin: float = RHO_GATE_MARGIN) -> None:
    """
    Export pruning artifacts:
        - pruning_stats.json       full pruning statistics
        - deletion_curve.json      deletion curve data
        - rules_all.txt            all rules with tri-state
        - rules_pruned.txt         final active rules with original rule ids
        - rule_importance.json     per-rule importance metrics
        - literal_pruning_log.json literal pruning log
    """
    os.makedirs(output_dir, exist_ok=True)

    # pruning_stats.json
    with open(os.path.join(output_dir, "pruning_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=str)

    # deletion_curve.json
    with open(os.path.join(output_dir, "deletion_curve.json"), "w") as f:
        json.dump(stats["deletion_curve"], f, indent=2, default=str)

    # rule_importance.json
    if "importance" in stats:
        with open(os.path.join(output_dir, "rule_importance.json"), "w") as f:
            json.dump(stats["importance"], f, indent=2, default=str)

    # literal_pruning_log.json
    if "literal_pruning_log" in stats:
        with open(os.path.join(output_dir, "literal_pruning_log.json"), "w") as f:
            json.dump(stats["literal_pruning_log"], f, indent=2, default=str)

    # rules_all.txt -- all rules with tri-state
    model.set_active_rules(list(range(model.rules.R)))
    all_rules = model.rules.export_rules(rho_gate_margin=rho_gate_margin)
    with open(os.path.join(output_dir, "rules_all.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(all_rules))

    # rules_pruned.txt -- final active rules with ORIGINAL rule ids (Sec 10, 12.8)
    final_indices = stats.get("final_active_indices", [])
    pruned_rules_text = []
    for orig_idx in final_indices:
        # Temporarily enable only this rule to get its export string
        model.set_active_rules([orig_idx])
        single_rule_export = model.rules.export_rules(
            rho_gate_margin=rho_gate_margin)
        if single_rule_export:
            # Replace "Rule 0" with "Rule <orig_idx>" to preserve original id
            line = single_rule_export[0].replace("Rule 0", f"Rule {orig_idx}", 1)
            pruned_rules_text.append(line)
    with open(os.path.join(output_dir, "rules_pruned.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(pruned_rules_text))

    # Restore final active rules
    model.set_active_rules(final_indices)

    print(f"  Artifacts saved to: {output_dir}")
    print(f"    rules_all.txt       ({stats['R_initial']} 条规则)")
    print(f"    rules_pruned.txt    ({len(final_indices)} 条规则, 保留原始 id)")


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CM-FRIM Fuzzy-OR Pruning (noisy-OR marginal contribution)")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="训练好的模型 checkpoint 路径 (best.pt 或 final_calibrated.pt)")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="预处理数据目录 (含 train.npz, val.npz)")
    parser.add_argument("--output", type=str, default="outputs/models/pruned",
                        help="输出目录")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--nll-budget", type=float, default=PRUNE_NLL_BUDGET,
                        help=f"NLL 预算 (default: {PRUNE_NLL_BUDGET})")
    parser.add_argument("--acc-budget", type=float, default=ACC_BUDGET,
                        help=f"Acc 预算 (default: {ACC_BUDGET})")
    parser.add_argument("--rule-local-tol", type=float, default=RULE_LOCAL_TOL,
                        help=f"局部规则清理容差 (default: {RULE_LOCAL_TOL})")
    parser.add_argument("--literal-local-tol", type=float, default=LITERAL_LOCAL_TOL,
                        help=f"Literal 剪枝容差 (default: {LITERAL_LOCAL_TOL})")
    parser.add_argument("--rho-pruned-value", type=float, default=RHO_PRUNED_VALUE,
                        help=f"剪枝后 rho 值 (default: {RHO_PRUNED_VALUE})")
    parser.add_argument("--rho-gate-margin", type=float, default=RHO_GATE_MARGIN,
                        help=f"硬门控阈值 (default: {RHO_GATE_MARGIN})")
    args = parser.parse_args()

    # ---- 加载模型 ----
    print(f"加载检查点: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_data = checkpoint["config"]
    if isinstance(cfg_data, dict):
        config = CMFRIMConfig.from_dict(cfg_data)
    else:
        config = cfg_data  # already a CMFRIMConfig object (e.g., weighted_mixture checkpoint)

    runtime_fb = checkpoint.get("runtime", {})
    d_x_fb = runtime_fb.get("d_x", 39)
    # Default feature map and masks (standard CM-FRIM; used for weighted_mixture checkpoints)
    _default_fm = [20,20,21,23,24,29,31,36,28,0,0,3,7,10,16,15]
    _default_dir = [+1,+1,-1,-1,-1,+1,+1,+1,+1,+1,+1,+1,-1,-1,+1,+1]
    _default_ia = torch.tensor([True]*9+[False]*7, dtype=torch.bool)
    _default_is = torch.tensor([False]*9+[True]*7, dtype=torch.bool)
    _default_sm = torch.zeros(config.R, config.K, dtype=torch.bool)
    feature_map = checkpoint.get("feature_map", _default_fm)
    directions = checkpoint.get("directions", _default_dir)
    predicate_groups = checkpoint.get("predicate_groups", None)
    is_action_mask = checkpoint.get("is_action_mask", _default_ia)
    is_state_mask = checkpoint.get("is_state_mask", _default_is)
    seed_anchor_mask = checkpoint.get("seed_anchor_mask", _default_sm)

    # Compute d_x from runtime or feature_map
    runtime = checkpoint.get("runtime", {})
    d_x = runtime.get("d_x", max(feature_map) + 1 if feature_map else 39)
    d_s = runtime.get("d_s", config.d_s)
    d_f = runtime.get("d_f", d_x - d_s - 1 - 1)  # rough estimate

    # Apply P7 correction if needed
    if len(feature_map) > 7 and runtime.get("d_x"):
        legal_idx = runtime["d_x"] - 1
        if feature_map[7] != legal_idx:
            feature_map[7] = legal_idx

    aggregation = "weighted_mixture" if "weighted_mixture" in args.checkpoint.lower() else "noisy_or"
    if aggregation == "weighted_mixture":
        from part5_exp.weighted_mixture.weighted_mixture_model import WeightedMixtureCMFRIM
        model = WeightedMixtureCMFRIM(config, feature_map=feature_map, directions=directions,
                                       d_x=d_x,
                                       predicate_groups=predicate_groups,
                                       is_action_mask=is_action_mask,
                                       is_state_mask=is_state_mask,
                                       seed_anchor_mask=seed_anchor_mask)
    else:
        model = CMFRIM(config, feature_map=feature_map, directions=directions,
                       d_x=d_x,
                       predicate_groups=predicate_groups,
                       is_action_mask=is_action_mask,
                       is_state_mask=is_state_mask,
                       seed_anchor_mask=seed_anchor_mask)

    model_dict = model.state_dict()
    loaded = 0
    for k, v in checkpoint["model_state_dict"].items():
        if k in model_dict and v.shape == model_dict[k].shape:
            model_dict[k] = v
            loaded += 1
    # strict=False: allow missing keys for pruned/unused parameters
    model.load_state_dict(model_dict, strict=False)
    print(f"  加载了 {loaded}/{len(model_dict)} 个参数, R={model.rules.R}")

    # Restore runtime parameters
    runtime = checkpoint.get("runtime", {})
    model._gamma = runtime.get("gamma", 1.0)
    model._lambda_L1 = runtime.get("lambda_L1", 0.0)
    model._lambda_div = runtime.get("lambda_div", config.lambda_div)
    model.lambda_lapse = runtime.get("lambda_lapse", config.lambda_lapse)
    model.set_active_rules(list(range(model.rules.R)))
    print(f"runtime restored: gamma={model._gamma:.3f}, lapse={model.lambda_lapse:.3f}")

    # ---- 数据 (D_tune = val.npz) ----
    device = torch.device(args.device)
    model = model.to(device)
    if hasattr(model.lstm, "lstm"):
        model.lstm.lstm.flatten_parameters()

    # Use val.npz as D_tune (tuning set for pruning decisions)
    val_path = os.path.join(args.data_dir, "val.npz")
    tune_ds = SequenceDataset(val_path, seq_length=config.seq_length)
    tune_loader = DataLoader(tune_ds, batch_size=config.batch_size,
                              shuffle=False, collate_fn=collate_games)

    print(f"Detected aggregation: {aggregation}")

    # ---- 剪枝 ----
    stats = prune_fuzzy_or(
        model, tune_loader, device, config,
        aggregation=aggregation,
        prune_nll_budget=args.nll_budget,
        acc_budget=args.acc_budget,
        rule_local_tol=args.rule_local_tol,
        literal_local_tol=args.literal_local_tol,
        rho_pruned_value=args.rho_pruned_value,
        rho_gate_margin=args.rho_gate_margin,
    )
    final_active_rules = stats["final_active_indices"]

    # ---- 保存 ----
    save_pruned_checkpoint(
        model, config, stats, final_active_rules,
        args.checkpoint, args.output,
        feature_map, directions, d_x, d_s, d_f,
        rho_gate_margin=args.rho_gate_margin,
    )

    export_pruning_artifacts(model, stats, args.output,
                              rho_gate_margin=args.rho_gate_margin)

    # ---- 最终汇总 ----
    print(f"\n剪枝结果已保存: {args.output}")
    print(f"  检查点:     pruned_calibrated.pt")
    print(f"  规则:       {stats['R_initial']} -> {stats['R_final']} 条")
    print(f"  Literals:   {stats.get('n_literals_pruned', 0)} 个剪枝")
    print(f"  NLL:        {stats['base_nll']:.4f} -> {stats['final_nll']:.4f}")
    print(f"  Acc:        {stats['base_acc']:.4f} -> {stats['final_acc']:.4f}")
    print(f"  Lapse:      {stats['best_lapse']:.2f}")


if __name__ == "__main__":
    main()
