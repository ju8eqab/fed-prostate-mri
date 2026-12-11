from __future__ import annotations

import argparse
import hashlib
import secrets
from datetime import timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from .artifacts import file_digest, restore_round, save_round, write_csv, write_json
from .comparators import Arm
from .experiment import FoldExperiment, Inputs, assign_generator, feature_matrix
from .head import Array, BinomialSite, Curvature, SiteHead, fixed_design, newton_fit
from .optimization import set_seed
from .rounds import Layout, RoundSpec
from .settings import Settings


def numbers(value: int) -> tuple[int, ...]:
    local = torch.tensor([value], dtype=torch.long)
    outputs = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(outputs, local)
    return tuple(int(v.item()) for v in outputs)


def exchange_names(site: str) -> tuple[str, ...]:
    encoded = site.encode("ascii")
    if len(encoded) > 64:
        raise ValueError("Anonymous hospital code too long")
    local = torch.tensor(list(encoded.ljust(64, b"\x00")), dtype=torch.uint8)
    outputs = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(outputs, local)
    names = tuple(bytes(v.tolist()).rstrip(b"\x00").decode("ascii") for v in outputs)
    if len(set(names)) != len(names):
        raise ValueError("Each rank must own one distinct hospital")
    return names


def agree(digest: str) -> None:
    local = torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8)
    outputs = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(outputs, local)
    if any(not torch.equal(local, x) for x in outputs):
        raise ValueError("Sites disagree on the training assets or protocol")


def pair_material(names: tuple[str, ...]) -> dict[str, bytes]:
    rank = dist.get_rank()
    result: dict[str, bytes] = {}
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            if rank == left:
                value = secrets.token_bytes(32)
                dist.send(torch.tensor(list(value), dtype=torch.uint8), dst=right)
                result[names[right]] = value
            elif rank == right:
                buffer = torch.empty(32, dtype=torch.uint8)
                dist.recv(buffer, src=left)
                result[names[left]] = bytes(buffer.tolist())
    return result


def aggregate_ring(
    spec: RoundSpec, local: dict[str, Tensor], names: tuple[str, ...]
) -> dict[str, Tensor]:
    current = names[dist.get_rank()]
    packet = spec.mask(current, local, pair_material(names))
    ring = torch.from_numpy(packet.addend.view(np.int32))
    dist.all_reduce(ring, op=dist.ReduceOp.SUM)
    aggregate = ring.double().numpy() / spec.scale
    return spec.layout.unpack(aggregate, local)


def sum_array(value: Array) -> Array:
    tensor = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float64)).clone()
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.numpy()


def federated_head(local: BinomialSite, sites: Sequence[str], ridge: float, steps: int) -> SiteHead:
    width = local.width
    if len(set(numbers(width))) != 1:
        raise ValueError("Sites disagree on the clinical head width")
    counts = sum_array(np.asarray([len(local.labels), local.labels.sum()]))
    total, cases = int(counts[0]), int(counts[1])
    if min(cases, total - cases) < 1:
        raise ValueError("Head requires both reference classes across hospitals")
    penalty = np.full(width, ridge)
    penalty[0] = 0

    def derivatives(beta: Array) -> Curvature:
        site = local.derivatives(beta)
        triangle = np.triu_indices(width)
        packet = np.r_[site.loss, site.gradient, site.hessian[triangle]]
        combined = sum_array(packet)
        curvature = np.zeros((width, width))
        curvature[triangle] = combined[1 + width :]
        curvature[(triangle[1], triangle[0])] = curvature[triangle]
        curvature += np.diag(penalty)
        regular = penalty * beta
        return Curvature(
            float(combined[0] + 0.5 * (regular @ beta)),
            combined[1 : 1 + width] + regular,
            curvature,
            total,
        )

    def objective(beta: Array) -> float:
        combined = sum_array(np.array([local.objective(beta)]))
        return float(combined[0] + 0.5 * ((penalty * beta) @ beta))

    fit = newton_fit(width, steps, 1e-8, derivatives, objective)
    if not fit.converged:
        raise ValueError("Federated head fit did not converge")
    return SiteHead(sites, width - len(sites), fit)


def last_complete(root: Path, limit: int) -> int:
    turns = {
        int(p.stem.removeprefix("round-"))
        for p in root.glob("round-*.pt")
        if p.stem.removeprefix("round-").isdigit()
    }
    last = 0
    while last + 1 in turns:
        last += 1
    if last > limit:
        raise ValueError("Round store exceeds configured schedule")
    return min(numbers(last))


def train_site(experiment: FoldExperiment, output: Path, resume: bool) -> None:
    if len(experiment.registers) != 1:
        raise ValueError("Each training rank must own a single site directory")
    if dist.get_world_size() < 2 or experiment.arm in (Arm.POOLED, Arm.LOCAL, Arm.CLINICAL):
        raise ValueError("Site training requires multiple hospitals and a federated image arm")
    register = experiment.registers[0]
    settings = experiment.settings
    names = exchange_names(register.site)
    assets = [
        file_digest(p) if p is not None else None
        for p in (
            experiment.inputs.vocabulary,
            experiment.inputs.clinical_weights,
            experiment.inputs.axes,
        )
    ]
    common = repr((settings.digest, experiment.holdout, experiment.arm.value, assets))
    agree(hashlib.sha256(common.encode()).hexdigest())
    experiment.prepare()
    if experiment.model is None:
        raise RuntimeError("Missing local tower")
    model = experiment.model
    counts = dict(zip(names, numbers(experiment.counts[register.site]), strict=True))
    if min(counts.values()) < 1:
        raise ValueError("One hospital has no eligible training examples")
    identity = hashlib.sha256(repr((experiment.fingerprint(), names, counts)).encode()).hexdigest()
    state_dir = output / "rounds"
    if not resume and any(numbers(int(any(state_dir.glob("round-*.pt"))))):
        raise FileExistsError("Existing site state; choose resume or a fresh destination")
    start = last_complete(state_dir, settings.protocol.rounds) if resume else 0
    if start:
        restore_round(state_dir / f"round-{start}.pt", model, settings, identity)
    else:
        generator = assign_generator(
            settings.engineering.seed, register.site, 0, experiment.holdout
        )
        set_seed(generator.initial_seed())
    layout = Layout(model.state_dict())
    for turn in range(start, settings.protocol.rounds):
        order = assign_generator(settings.engineering.seed, register.site, turn, experiment.holdout)
        experiment.update[register.site](model, order)
        spec = RoundSpec(counts, layout, turn)
        model.load_state_dict(aggregate_ring(spec, dict(model.state_dict()), names))
        save_round(state_dir / f"round-{turn+1}.pt", model, settings, turn + 1, identity)
        dist.barrier()
    training = register.partition(experiment.holdout, True, True)
    features, labels = feature_matrix(
        model.image, register, training, settings, experiment.directions, experiment.device
    )
    sites = tuple(sorted(names))
    local = BinomialSite(fixed_design(features, register.site, sites), labels)
    head = federated_head(
        local, sites, settings.engineering.head_ridge, settings.engineering.head_iterations
    )
    heldout = register.partition(experiment.holdout, False, True)
    x, _ = feature_matrix(
        model.image, register, heldout, settings, experiment.directions, experiment.device
    )
    risks = head.heldout_probabilities(x, register.site)
    rows = [
        {
            "site": register.site,
            "lesion": r.lesion,
            "patient": r.patient,
            "period": r.period.value,
            "fold": r.fold,
            "label": r.target,
            "risk_" + experiment.arm.value: float(p),
        }
        for r, p in zip(heldout, risks, strict=True)
    ]
    write_csv(output / "heldout.csv", tuple(rows[0]), rows)
    write_json(
        output / "coefficients.json",
        {"beta": head.fit.beta.tolist(), "sites": sites, "width": head.width},
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="site-training")
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--arm",
        choices=[a.value for a in Arm if a not in (Arm.POOLED, Arm.LOCAL, Arm.CLINICAL)],
        default="aligned",
    )
    parser.add_argument("--vocabulary", type=Path)
    parser.add_argument("--clinical-weights", type=Path)
    parser.add_argument("--axes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        inputs = Inputs((args.site,), args.vocabulary, args.clinical_weights, args.axes)
        experiment = FoldExperiment(
            Settings.read(args.config), inputs, args.fold, Arm(args.arm), torch.device(args.device)
        )
        train_site(experiment, args.output, args.resume)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
