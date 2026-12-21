"""Prepare each game in order with --prepare, then train with --train 5.
Existing time splits are reused. Missing splits use the original per-game seeds.
"""

import argparse
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from basketball.config import CLASSIFIERS, KINETICS_WEIGHTS, training_dir
from basketball.dataset import (
    FOLDERS,
    ROOT,
    holdout_windows,
    mining_windows,
    prepare_games,
    read_review_rows,
    read_training_review,
    reviewed_training_ids,
    uniform_clips,
    uniform_indices,
    validation_windows,
)
from basketball.event_split import MADE_TAIL_SECONDS
from basketball.features import SCORE_THRESHOLD
from basketball.json_io import read_json
from basketball.modeling import train_augmented as aug
from basketball.modeling import video_tuning as vt
from basketball.modeling.evaluate import evaluate_windows, validation_metrics


def dataset(
    n: int, *, extra_negatives: bool = False, original_windows: bool = False
) -> tuple[list, list, dict]:
    if n != 5:
        raise ValueError("Training requires all five games")
    train, val, truth = [], [], {}
    for g in range(1, n + 1):
        key = f"G0{g}"
        doc = read_json(ROOT / (key + ".json"))
        tail = doc.get("made_tail_seconds", 0)
        if tail != MADE_TAIL_SECONDS and not (original_windows and tail == 0):
            raise ValueError(f"{key}: run make data before training")
        if original_windows and tail:
            # Model5 used all original positives first, including withdrawn labels.
            train.extend([g, start, 1] for start in doc["original_positive_starts"])
            train.extend(row for row in doc["train"] if row[2] == 0)
        else:
            train.extend(doc["train"])
        if extra_negatives:
            extra = doc.get("extra_negatives")
            if extra is None or any(
                game != g or label != 0 for game, _, label in extra
            ):
                raise ValueError(f"{key}: re-run python -m basketball.dataset")
            train.extend(extra)
        val.extend(doc["val"])
        truth[key] = doc["truth"]
    if sum(row[2] for row in train) != (169 if original_windows else 168):
        raise ValueError("Unexpected count of training positives, run make data")
    if sum(len(game["events"]) for game in truth.values()) != 35:
        raise ValueError("Unexpected validation event count")
    return train, val, truth


@torch.no_grad()
def pool(net, batch, n, *, batch_size=4):
    return torch.cat(
        [net(batch(range(i, min(i + batch_size, n)))) for i in range(0, n, batch_size)]
    )


def uniform_features(net: torch.nn.Module, clips: list, frames: int) -> torch.Tensor:
    rows = [(g, (start, end), label) for g, start, end, label in clips]
    batch = vt.video_inputs(
        rows, FOLDERS, sample=lambda times: uniform_indices(*times, frames)
    )
    return pool(net, lambda ids: batch(ids).bfloat16(), len(rows), batch_size=1).float()


class TemporalCache:
    """Keep the two frozen inputs to the final temporal convolution and residual sum."""

    def __init__(self) -> None:
        self.residuals = []
        self.inputs = []

    def encode(self, net: torch.nn.Module, clips: list) -> torch.Tensor:
        block = net.layer4[1]
        with (
            block.register_forward_pre_hook(lambda _, x: self.residuals.append(x[0])),
            block.conv2[0][3].register_forward_pre_hook(
                lambda _, x: self.inputs.append(x[0])
            ),
        ):
            pooled = uniform_features(net, clips, 48)
        return pooled

    def batch(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        indices = ids.tolist()
        return (
            torch.cat([self.inputs[i] for i in indices]),
            torch.cat([self.residuals[i] for i in indices]),
        )

    @torch.no_grad()
    def scores(self, tail: torch.nn.Module, start: int, count: int) -> list[float]:
        ids = torch.arange(start, start + count)
        logits = torch.cat([tail(*self.batch(chunk)) for chunk in ids.split(8)])
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite temporal logits")
        return logits.softmax(1)[:, 1].tolist()


def _training_pairs() -> list:
    return [row for g in range(1, 6) for row in uniform_clips(g, "train")]


def _fit_uniform(
    frames: int, weights: Path, *, cache: TemporalCache | None = None
) -> tuple:
    train = _training_pairs()
    if len(train) != 336:
        raise ValueError("Expected 168 training pairs")
    net = vt.model_for(weights)
    head = net.fc
    net.fc = torch.nn.Identity()
    net.bfloat16()
    print(f"{frames} frames, {len(train)} train", flush=True)
    features = (
        cache.encode(net, train) if cache else uniform_features(net, train, frames)
    )
    labels = torch.tensor([r[-1] for r in train])
    net.fc = head
    vt.probe(net, features, labels)
    net.fc = torch.nn.Identity()
    return net, head, features, labels


def mine_training_candidates(*, dense: bool = False) -> list[dict]:
    """Rank unseen training windows for human review, without assigning a label."""
    net, head, _, _ = _fit_uniform(48, KINETICS_WEIGHTS)
    candidates = []
    for game in range(1, 6):
        windows = mining_windows(game, step=2) if dense else mining_windows(game)
        if not windows:
            continue
        features = uniform_features(net, windows, 48)
        scores = _probabilities(head, features)
        print(
            f"G0{game}: {len(windows)} windows, {int((scores > SCORE_THRESHOLD).sum())} above threshold",
            flush=True,
        )
        rows = [
            dict(game=game, start=start, end=end, score=score)
            for (_, start, end, _), score in zip(windows, scores.tolist(), strict=True)
        ]
        high = [row for row in rows if row["score"] > SCORE_THRESHOLD]
        if dense and not high:
            # Include a small, explicitly marked comparison set for a quiet game.
            high = sorted(rows, key=lambda row: -row["score"])[:5]
        candidates.extend(high)
    return sorted(candidates, key=lambda row: -row["score"])


def uniform_probe(frames: int, weights: Path) -> list[dict]:
    """Train only the linear head, in memory, without motion proposals."""
    val = [row for g in range(1, 6) for row in uniform_clips(g, "val")]
    if len(val) != 70:
        raise ValueError("Expected 35 validation pairs")
    start = perf_counter()
    net, head, _, _ = _fit_uniform(frames, weights)
    features = uniform_features(net, val, frames)
    elapsed = perf_counter() - start
    scores = _probabilities(head, features)
    made = torch.tensor([bool(r[-1]) for r in val])
    predicted = scores > SCORE_THRESHOLD
    counts = dict(
        tp=int((made & predicted).sum()),
        fp=int((~made & predicted).sum()),
        fn=int((made & ~predicted).sum()),
    )
    print(
        "clips",
        dict(
            frames=frames,
            feature_seconds=round(elapsed, 2),
            **validation_metrics([counts]),
        ),
        flush=True,
    )
    reports = []
    start = perf_counter()
    for game in range(1, 6):
        windows, truth = validation_windows(game)
        features = uniform_features(net, windows, frames)
        probs = _probabilities(head, features).tolist()
        result = evaluate_windows(truth, windows, probs)
        reports.append(result)
        print(
            f"G0{game}, {len(windows)} windows",
            validation_metrics([result]),
            flush=True,
        )
    print(
        "scan",
        dict(
            frames=frames,
            seconds=round(perf_counter() - start, 2),
            **validation_metrics(reports),
        ),
        flush=True,
    )
    return reports


def run(
    n: int,
    weights: Path | None,
    *,
    extra_negatives: bool = False,
    original_windows: bool = False,
) -> None:
    train, val, truth = dataset(
        n, extra_negatives=extra_negatives, original_windows=original_windows
    )
    folder = training_dir(
        extra_negatives=extra_negatives, extended=not original_windows
    )
    name = "5-extra" if extra_negatives else "5"
    best_path = CLASSIFIERS[name if original_windows else name + "-tail"]
    if best_path.exists() and not any(
        (folder / name).exists() for name in ("summary.json", "resume.pt")
    ):
        raise FileExistsError(f"Back up the existing classifier first: {best_path}")
    folder.mkdir(parents=True, exist_ok=True)
    data = train, val, truth
    initial = folder / "initial.pt"
    folders = FOLDERS
    batch = vt.video_inputs(train + val, folders)
    if not initial.exists():
        if weights is None and KINETICS_WEIGHTS.is_file():
            weights = KINETICS_WEIGHTS
        net = vt.model_for(weights)
        net.fc = torch.nn.Identity()
        features = pool(net, batch, len(train) + len(val))
        net.fc = torch.nn.Linear(512, 2)
        torch.nn.init.zeros_(net.fc.weight)
        torch.nn.init.zeros_(net.fc.bias)
        vt.probe(net, features[: len(train)], torch.tensor([r[2] for r in train]))
        vt.score(
            "linear", 2, net.fc(features[len(train) :]).detach(), val, truth, out=folder
        )
        aug.save(net.state_dict(), initial)
        del net
    baseline = read_json(folder / "linear_2.json")["summary"]
    if not (folder / "summary.json").exists():
        aug.main(
            folder,
            4,
            3,
            (folder / "resume.pt").exists(),
            data=data,
            folders=folders,
            baseline=baseline,
            initial=initial,
            best_path=best_path,
        )
    net = vt.r2plus1d_18(num_classes=2).eval().to(memory_format=vt.LAYOUT)
    net.load_state_dict(
        torch.load(folder / "pair_1.pt", map_location="cpu", weights_only=True)
    )
    logits = vt.validation_logits(net, batch, len(train), len(val))
    vt.score("replay", 4, logits, val, truth, out=folder)
    if (
        read_json(folder / "replay_4.json")["details"]
        != read_json(folder / "paired_4.json")["details"]
    ):
        raise ValueError("Replayed predictions differ from paired epoch 4")


@torch.no_grad()
def _probabilities(head: torch.nn.Module, features: torch.Tensor) -> torch.Tensor:
    scores = head(features).softmax(1)[:, 1]
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite window score")
    return scores


def _replace_background(
    selected: torch.Tensor,
    games: list[int],
    misses: list[tuple[int, int | torch.Tensor]],
) -> torch.Tensor:
    """Replace the last available draws from each corresponding game."""
    result = selected.clone()
    positions = {}
    for index, game in enumerate(games):
        positions.setdefault(game, []).append(index)
    for game, feature in misses:
        if not positions.get(game):
            raise ValueError(f"Insufficient same-game negatives for G0{game}")
        result[positions[game].pop()] = feature
    return result


def compare_ratios(
    weights: Path,
    *,
    review_tsv: Path | None = None,
    partial: bool = False,
    dense: bool = False,
    compare_focal: bool = False,
) -> None:
    """Share frozen features across the ratio comparison or temporal trials."""
    dense = dense or compare_focal
    if dense:
        if review_tsv is None:
            raise ValueError("Dense trials require a training review")
        reviewed = read_review_rows(review_tsv, dense=True)
    else:
        reviewed = read_training_review(review_tsv) if review_tsv else {}
    if (partial or dense) and not any(row[-1] == 0 for row in reviewed.values()):
        raise ValueError("Temporal trials require confirmed negatives")
    cache = TemporalCache() if partial or dense else None
    base, background = _training_features(weights, cache, reviewed if dense else {})
    validation = []
    for game in range(1, 6):
        windows, truth = validation_windows(game)
        x = (
            cache.encode(base[0], windows)
            if cache
            else uniform_features(base[0], windows, 48)
        )
        validation.append((windows, truth, x))
        print(f"G0{game} validation: {len(windows)}", flush=True)
    if dense:
        compare_dense_reviews(
            base, background, validation, reviewed, cache, compare_focal=compare_focal
        )
    else:
        compare_features(base, background, validation, reviewed, cache=cache)


def _training_features(
    weights: Path, cache: TemporalCache | None, dense_reviews: dict
) -> tuple:
    """Encode the original pairs, background grid and shifted reviews in that order."""
    base = (
        _fit_uniform(48, weights, cache=cache) if cache else _fit_uniform(48, weights)
    )
    net = base[0]
    background = []
    for game in range(1, 6):
        windows = mining_windows(game)
        existing = set(windows)
        windows.extend(
            (g, a, b, None)
            for g, a, b in sorted(dense_reviews)
            if g == game and (g, a, b, None) not in existing
        )
        if windows:
            x = (
                cache.encode(net, windows)
                if cache
                else uniform_features(net, windows, 48)
            )
            background.append((windows, x))
    return base, background


def _background_ids(
    background: list, baseline: torch.nn.Module, reviewed: dict, offset: int
) -> tuple:
    """Only low scores enter the random pool. Keep reviewed high scores separate."""
    pool, games, misses, makes = [], [], [], []
    remaining = reviewed.copy()
    for windows, extra in background:
        scores = _probabilities(baseline, extra).tolist()
        before = len(pool)
        for i, ((game, a, b, _), predicted) in enumerate(
            zip(windows, scores, strict=True)
        ):
            key = game, a, b
            if predicted <= SCORE_THRESHOLD:
                pool.append(offset + i)
                games.append(game)
            elif key in remaining:
                score, label = remaining.pop(key)
                if not isclose(score, predicted, abs_tol=1e-5):
                    raise ValueError(f"Review score no longer matches {key}")
                if label:
                    makes.append(offset + i)
                else:
                    misses.append((game, offset + i))
        offset += len(windows)
        print(
            f"G{windows[0][0]:02} background pool: {len(pool) - before}/{len(windows)}",
            flush=True,
        )
    if remaining:
        raise ValueError("Review contains unmatched training windows")
    return torch.tensor(pool, dtype=torch.long), games, misses, makes


def _temporal_trial(
    net: torch.nn.Module,
    cache: TemporalCache,
    validation: list,
    train_ids: torch.Tensor,
    labels: torch.Tensor,
    seed: int,
    validation_start: int,
    *,
    compare_focal: bool = False,
) -> None:
    """Validation IDs follow all original and background training windows in the cache."""
    if len(cache.inputs) != len(cache.residuals) or len(cache.inputs) != (
        validation_start + sum(len(windows) for windows, _, _ in validation)
    ):
        raise ValueError("Temporal cache length does not match the split")

    def evaluate(tail):
        results = []
        start = validation_start
        for windows, truth, _ in validation:
            scores = cache.scores(tail, start, len(windows))
            results.append(evaluate_windows(truth, windows, scores))
            start += len(windows)
        return dict(
            positives=int(labels.sum()),
            negatives=int((labels == 0).sum()),
            games=[(r["tp"], r["fp"], r["fn"]) for r in results],
            **validation_metrics(results),
        )

    aug.tune_temporal(net, net.fc, cache.batch, train_ids, labels, seed, evaluate)
    if compare_focal:
        # Each call clones the same initial tail and resets AdamW and shuffling.
        aug.tune_temporal(
            net, net.fc, cache.batch, train_ids, labels, seed, evaluate, focal=True
        )


def _fit_head(net: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> None:
    net.fc = torch.nn.Linear(x.size(1), 2)
    torch.nn.init.zeros_(net.fc.weight)
    torch.nn.init.zeros_(net.fc.bias)
    vt.probe(net, x, y)


def _dense_trials(base: tuple, background: list, reviewed: dict, *, full_only: bool):
    _, baseline, features, labels = base
    paired = _training_pairs()
    if [row[3] for row in paired] != labels.tolist():
        raise ValueError("Cached training pairs do not match the split")
    windows = [row for rows, _ in background for row in rows]
    extra = torch.cat([x for _, x in background])
    scores = _probabilities(baseline, extra).tolist()
    positives, misses, pool = reviewed_training_ids(paired, windows, scores, reviewed)
    training = torch.cat([features, extra])
    n = len(positives)
    total = len(misses) + len(pool)
    if not full_only and (len(misses) > n or total < 5 * n):
        raise ValueError("Insufficient distinct clips for nested 1:1 to 1:5 trials")
    counts = (total,) if full_only else dict.fromkeys((n, 3 * n, 5 * n, total))
    print(
        f"{n} positives, {len(misses)} reviewed negatives, {len(pool)} backgrounds",
        flush=True,
    )
    for seed in (42, 43, 44):
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(pool), generator=generator).tolist()
        negatives = misses + [pool[i] for i in order]
        for count in counts:
            ids = torch.tensor(positives + negatives[:count])
            y = torch.tensor([1] * n + [0] * count)
            yield seed, ids, y, training


def compare_dense_reviews(
    base: tuple,
    background: list,
    validation: list,
    reviewed: dict,
    cache: TemporalCache,
    *,
    compare_focal: bool = False,
) -> None:
    """Compare nested negative pools or pair two objectives on the full pool."""
    net = base[0]
    for seed, ids, y, training in _dense_trials(
        base, background, reviewed, full_only=compare_focal
    ):
        x = training[ids]
        _fit_head(net, x, y)
        if compare_focal:
            # Inspect how strongly gamma=2 will downweight the fitted probe.
            with torch.no_grad():
                pt = net.fc(x).softmax(1).gather(1, y[:, None])
            print(
                f"Seed {seed} before fine-tuning: {int((pt >= 0.9).sum())}"
                f"/{len(ids)} training clips with p_t >= 0.9, min={pt.min().item():.4f}",
                flush=True,
            )
        _temporal_trial(
            net,
            cache,
            validation,
            ids,
            y,
            seed,
            len(training),
            compare_focal=compare_focal,
        )


def fit_holdout_models(
    base: tuple, background: list, reviewed: dict, cache: TemporalCache
) -> dict[int, torch.nn.Module]:
    """Rebuild the selected full-pool CE models without validation or test feedback."""
    net = base[0]
    models = {}
    for seed, ids, labels, training in _dense_trials(
        base, background, reviewed, full_only=True
    ):
        if len(ids) != 1078 or int(labels.sum()) != 174:
            raise ValueError(
                "Expected the reviewed 174-positive, 904-negative training set"
            )
        if len(cache.inputs) != len(training) or len(cache.residuals) != len(training):
            raise ValueError("Expected a train-only temporal cache")
        _fit_head(net, training[ids], labels)
        tail = aug.fit_temporal(net, net.fc, cache.batch, ids, labels, seed, epochs=2)
        models[seed] = tail.eval().requires_grad_(False)
        print(f"Seed {seed}: finished two training epochs", flush=True)
    net.fc = torch.nn.Identity()
    return models


@torch.no_grad()
def evaluate_holdout(net: torch.nn.Module, models: dict[int, torch.nn.Module]) -> dict:
    """Scan unseen intervals once per game and score each fixed model separately."""
    results = {seed: [] for seed in models}
    for game in range(1, 6):
        windows, truth = holdout_windows(game)
        cache = TemporalCache()
        if windows:
            cache.encode(net, windows)
        for seed, tail in models.items():
            scores = cache.scores(tail, 0, len(windows)) if windows else []
            report = evaluate_windows(truth, windows, scores)
            results[seed].append(report)
        print(
            f"G0{game} test: {len(windows)} windows, {len(truth['events'])} events",
            flush=True,
        )
    summaries = []
    for seed, reports in results.items():
        metrics = validation_metrics(reports)
        summaries.append(metrics)
        counts = [(r["tp"], r["fp"], r["fn"]) for r in reports]
        print(dict(split="test", seed=seed, games=counts, **metrics), flush=True)
    averages = {key: mean(row[key] for row in summaries) for key in summaries[0]}
    print(dict(split="test", seed="mean", **averages), flush=True)
    return results


def run_holdout(weights: Path, review_tsv: Path) -> None:
    reviewed = read_review_rows(review_tsv, dense=True)
    cache = TemporalCache()
    base, background = _training_features(weights, cache, reviewed)
    models = fit_holdout_models(base, background, reviewed, cache)
    evaluate_holdout(base[0], models)


def compare_features(
    base: tuple,
    background: list,
    validation: list,
    reviewed: dict,
    *,
    cache: TemporalCache | None = None,
) -> None:
    """Use identical example IDs for the frozen classifier and partial fine-tuning."""
    net, baseline, features, labels = base
    extra, pool_games, misses, makes = _background_ids(
        background, baseline, reviewed, len(labels)
    )
    if cache and not misses:
        raise ValueError("Temporal trials require confirmed negatives")
    training = torch.cat([features] + [x for _, x in background])

    def report(head, ratio, seed, variant="baseline"):
        results = [
            evaluate_windows(truth, windows, _probabilities(head, x).tolist())
            for windows, truth, x in validation
        ]
        metrics = dict(ratio=ratio, seed=seed, **validation_metrics(results))
        if reviewed:
            metrics.update(
                variant=variant,
                positives=int(labels.sum())
                + (len(makes) if variant == "all_reviewed" else 0),
                negatives=int(labels.sum()) * ratio,
                games=[(r["tp"], r["fp"], r["fn"]) for r in results],
            )
        print(metrics, flush=True)

    def trial(negatives, ratio, seed, variant, *, add_makes=False):
        ids = torch.cat([torch.arange(len(labels)), negatives])
        y = torch.cat([labels, labels.new_zeros(len(negatives))])
        if add_makes:
            ids = torch.cat([ids, torch.tensor(makes)])
            y = torch.cat([y, labels.new_ones(len(makes))])
        _fit_head(net, training[ids], y)
        if cache:
            _temporal_trial(net, cache, validation, ids, y, seed, len(training))
        else:
            report(net.fc, ratio, seed, variant)

    if not cache:
        report(baseline, 1, None)
    positives = int(labels.sum())
    if len(extra) < 4 * positives:
        raise ValueError(
            "Insufficient distinct training windows for the 1:5 comparison"
        )
    ratios = (3, 5) if reviewed else (2, 3, 5)
    for seed in (42, 43, 44):
        order = torch.randperm(
            len(extra), generator=torch.Generator().manual_seed(seed)
        )
        for ratio in (5,) if cache else ratios:
            n = positives * (ratio - 1)
            selected = extra[order[:n]]
            if not cache:
                trial(selected, ratio, seed, "baseline")
            if misses:
                games = [pool_games[i] for i in order[:n].tolist()]
                selected = _replace_background(selected, games, misses)
                trial(selected, ratio, seed, "reviewed_negatives")
            if makes and not cache:
                trial(selected, ratio, seed, "all_reviewed", add_makes=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--review-tsv",
        type=Path,
        help="Use confirmed training windows for ratio comparisons or partial training",
    )
    parser.add_argument(
        "--original-windows",
        action="store_true",
        help="Reproduce model5 or 5-extra without extending the made-shot search",
    )
    parser.add_argument(
        "--extra-negatives",
        action="store_true",
        help="Use the extra training negatives with --train 5",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=int, choices=range(1, 6))
    action.add_argument("--train", type=int, choices=(5,))
    action.add_argument(
        "--compare-ratios",
        action="store_true",
        help="Compare 1:1, 1:2, 1:3 and 1:5 training ratios on 48-frame windows",
    )
    action.add_argument(
        "--partial48",
        action="store_true",
        help="Fine-tune the last temporal convolution and head in memory at 1:5",
    )
    action.add_argument(
        "--partial48-all",
        action="store_true",
        help="Deduplicate the full review and compare 1:1, 1:3, 1:5 and all backgrounds",
    )
    action.add_argument(
        "--compare-focal",
        action="store_true",
        help="Compare cross entropy and focal loss (gamma=2) on all reviewed training data",
    )
    action.add_argument(
        "--test48",
        action="store_true",
        help="Evaluate the fixed two-epoch full-pool cross-entropy models on held-out test intervals",
    )
    action.add_argument(
        "--uniform-probe",
        type=int,
        choices=(16, 48, 100),
        help="Fit an in-memory classifier on uniformly sampled whole clips",
    )
    args = parser.parse_args()
    partial = args.partial48 or args.partial48_all or args.compare_focal
    comparison = args.compare_ratios or partial
    if args.review_tsv and not (comparison or args.test48):
        parser.error(
            "--review-tsv requires --compare-ratios, --partial48, --partial48-all, --compare-focal or --test48"
        )
    if (partial or args.test48) and not args.review_tsv:
        parser.error("Partial training or --test48 requires --review-tsv")
    if (args.extra_negatives or args.original_windows) and args.train != 5:
        parser.error("--extra-negatives and --original-windows require --train 5")
    torch.set_num_threads(6)
    if args.test48:
        run_holdout(args.weights or KINETICS_WEIGHTS, args.review_tsv)
    elif comparison:
        compare_ratios(
            args.weights or KINETICS_WEIGHTS,
            review_tsv=args.review_tsv,
            partial=args.partial48,
            dense=args.partial48_all,
            compare_focal=args.compare_focal,
        )
    elif args.uniform_probe:
        uniform_probe(args.uniform_probe, args.weights or KINETICS_WEIGHTS)
    elif args.prepare:
        prepare_games(args.prepare)
    else:
        run(
            args.train,
            args.weights,
            extra_negatives=args.extra_negatives,
            original_windows=args.original_windows,
        )


if __name__ == "__main__":
    main()
