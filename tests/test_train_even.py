import unittest
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if find_spec("torchvision") is None:
    raise unittest.SkipTest("requires detection extra")

import torch
from torch import nn

from basketball import dataset as prepare_even
from basketball.json_io import read_json, write_json
from basketball.modeling import train as train_even


class TrainingTests(unittest.TestCase):
    def test_holdout_windows_only_cover_complete_test_intervals(self):
        spans = [
            dict(role="train", start=0, end=10, events=[dict(id=1)]),
            dict(role="test", start=10, end=17.5, events=[dict(id=2)]),
            dict(role="val", start=17.5, end=24.5, events=[dict(id=3)]),
            dict(role="test", start=24.5, end=28.5, events=[dict(id=4)]),
        ]
        with patch.object(prepare_even, "read_json", return_value=spans):
            windows, truth = prepare_even.holdout_windows(1)
            validation, _ = prepare_even.validation_windows(1)
        self.assertEqual(windows, [(1, t, t + 4, None) for t in (10, 12, 24.5)])
        self.assertEqual([event["id"] for event in truth["events"]], [2, 4])
        self.assertEqual([row[1] for row in validation], [17.5, 19.5])

    def test_holdout_cli_finishes_fixed_training_before_scanning_test(self):
        net = nn.Module()
        net.fc = nn.Identity()
        ids = torch.arange(1078)
        labels = (ids < 174).long()
        training = torch.zeros(1078, 2)
        trials = [(s, ids, labels, training) for s in (42, 43, 44)]

        def prepare(weights, cache, reviewed):
            cache.inputs = [None] * len(ids)
            cache.residuals = [None] * len(ids)
            return (net,), []

        def holdout(game):
            self.assertEqual(fit.call_count, 3)
            truth = dict(source="test", events=[dict(id=1, start=101, end=103)])
            return [(game, 100, 104, None)], truth

        with (
            patch("sys.argv", ["train", "--test48", "--review-tsv", "all.tsv"]),
            patch.object(train_even.torch, "set_num_threads"),
            patch.object(train_even, "read_review_rows", return_value={}) as read,
            patch.object(train_even, "_training_features", side_effect=prepare),
            patch.object(train_even, "_dense_trials", return_value=trials) as draws,
            patch.object(train_even, "_fit_head"),
            patch.object(train_even, "validation_windows", side_effect=AssertionError),
            patch.object(train_even.aug, "tune_temporal", side_effect=AssertionError),
            patch.object(
                train_even.aug,
                "fit_temporal",
                side_effect=lambda *a, **kw: nn.Identity(),
            ) as fit,
            patch.object(train_even, "holdout_windows", side_effect=holdout) as scan,
            patch.object(train_even.TemporalCache, "encode") as encode,
            patch.object(
                train_even.TemporalCache,
                "scores",
                side_effect=[[0.9], [0.5], [0.9]] * 5,
            ) as scores,
            patch("torch.save", side_effect=AssertionError),
            patch("builtins.print") as output,
        ):
            train_even.main()
        read.assert_called_once_with(Path("all.tsv"), dense=True)
        self.assertTrue(draws.call_args.kwargs["full_only"])
        self.assertEqual([c.args[5] for c in fit.call_args_list], [42, 43, 44])
        self.assertTrue(all(c.kwargs == {"epochs": 2} for c in fit.call_args_list))
        self.assertEqual([c.args[0] for c in scan.call_args_list], list(range(1, 6)))
        self.assertEqual(encode.call_count, 5)
        self.assertEqual(scores.call_count, 15)
        summary = output.call_args.args[0]
        self.assertEqual(summary["split"], "test")
        self.assertAlmostEqual(summary["f1"], 2 / 3)

    def test_training_review_accepts_only_confirmed_train_windows(self):
        header = "場次\t切分\t原片起點秒\t原片終點秒\t進球分數\t人工判斷\t48幀編號\n"

        def line(start, verdict):
            frames = prepare_even.uniform_indices(start, start + 4, 48)
            return (
                f"G01\ttrain\t{start}\t{start + 4}\t0.9\t{verdict}\t"
                + ",".join(map(str, frames))
                + "\n"
            )

        def read(rows):
            windows = [(1, t, t + 4, None) for t in range(0, 24, 4)]
            with (
                patch.object(
                    prepare_even,
                    "mining_windows",
                    side_effect=[windows, [], [], [], []],
                ),
                patch.object(Path, "open", return_value=StringIO(header + rows)),
            ):
                return prepare_even.read_training_review(Path("training.tsv"))

        miss = line(0, "沒進 · 彈框")
        hit = line(4, "4 秒內有進")
        rows = (
            miss
            + hit
            + line(8, "只有後 1 秒進")
            + line(12, "待確認")
            + line(16, "看不清楚")
        )
        self.assertEqual(read(rows), {(1, 0, 4): (0.9, 0), (1, 4, 8): (0.9, 1)})
        for invalid in (
            miss + miss,
            miss.replace("train", "val"),
            miss.replace("0.9", "nan"),
            miss.replace("彈框", "unknown"),
            miss.replace("0,", "1,", 1),
            line(24, "沒進 · 麵包球"),
            line(16, "待確認"),
        ):
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                read(invalid)

    def test_shifted_and_supplemental_reviews_require_dense_mode(self):
        header = "場次\t切分\t原片起點秒\t原片終點秒\t進球分數\t人工判斷\t48幀編號\n"
        frames = ",".join(map(str, prepare_even.uniform_indices(2, 6, 48)))
        export = header + f"G01\ttrain\t2\t6\t0.29\t沒進 · 其他\t{frames}\n"
        path = Path("train48-all-review.tsv")
        with (
            patch.object(
                prepare_even,
                "mining_windows",
                side_effect=lambda g, step: (
                    [(1, 2, 6, None)] if g == 1 and step == 2 else []
                ),
            ),
            patch.object(
                Path, "open", side_effect=[StringIO(export), StringIO(export)]
            ),
        ):
            self.assertEqual(
                prepare_even.read_review_rows(path, dense=True),
                {(1, 2, 6): (0.29, "沒進 · 其他", 0)},
            )
            with self.assertRaises(ValueError):
                prepare_even.read_training_review(path)

    def test_dense_review_filters_both_original_and_mined_backgrounds(self):
        paired = [(1, 0, 4, 1), (1, 5, 9, 0), (2, 5, 9, 0)]
        starts = (10, 12, 16, 24, 26, 28, 32, 40, 48, 56, 60)
        candidates = [(1, t, t + 4, None) for t in starts]
        scores = [0.9, 0.8, 0.1, 0.1, 0.7, 0.2, 0.3, 0.6, 0.1, 0.2, 0.8]
        reviewed = {
            (1, 10, 14): (0.9, "4 秒內有進", 1),
            (1, 12, 16): (0.8, "4 秒內有進", 1),
            (1, 26, 30): (0.7, "沒進 · 彈框", 0),
            (1, 28, 32): (0.2, "沒進 · 彈框", 0),
            (1, 32, 36): (0.3, "沒進 · 麵包球", 0),
            (1, 40, 44): (0.6, "只有後 1 秒進", None),
        }
        select = prepare_even.reviewed_training_ids
        # The unreviewed high score, tail and duplicates cannot return as background.
        expected = ([0, 3], [7, 9], [2, 12])
        self.assertEqual(select(paired, candidates, scores, reviewed), expected)
        reversed_rows = dict(reversed(list(reviewed.items())))
        self.assertEqual(select(paired, candidates, scores, reversed_rows), expected)
        with self.assertRaisesRegex(ValueError, "score or interval"):
            select(paired, candidates, [0.7] + scores[1:], reviewed)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select(paired, candidates * 2, scores * 2, reviewed)

    def test_dense_trials_keep_misses_fixed_and_draw_nested_backgrounds(self):
        paired = [(1, 0, 4, 1), (1, 8, 12, 0)]
        base = nn.Module(), nn.Identity(), torch.eye(2), torch.tensor([1, 0])
        windows = [(1, t, t + 4, None) for t in (16, 20, *range(28, 68, 4))]
        scores = [0.9, 0.2] + [0.1] * 10
        reviews = {
            (1, 16, 20): (0.9, "4 秒內有進", 1),
            (1, 20, 24): (0.2, "沒進 · 彈框", 0),
        }
        with (
            patch.object(train_even, "_training_pairs", return_value=paired),
            patch.object(
                train_even, "_probabilities", return_value=torch.tensor(scores)
            ),
            patch.object(train_even.vt, "probe"),
            patch.object(train_even, "_temporal_trial") as run,
            patch("torch.save", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            train_even.compare_dense_reviews(
                base,
                [(windows, torch.zeros(12, 2))],
                [],
                reviews,
                train_even.TemporalCache(),
            )
        self.assertEqual(run.call_count, 12)
        for i, seed in enumerate((42, 43, 44)):
            previous = [0, 2, 3]
            for j, count in enumerate((2, 6, 10, 11)):
                args = run.call_args_list[i * 4 + j].args
                ids, labels = args[3].tolist(), args[4].tolist()
                self.assertEqual(args[5:], (seed, 14))
                self.assertEqual(labels, [1, 1] + [0] * count)
                self.assertEqual(ids[: len(previous)], previous)
                self.assertNotIn(1, ids)
                self.assertEqual(len(set(ids)), len(ids))
                previous = ids

    def test_focal_cli_pairs_both_losses_on_identical_full_training_sets(self):
        net = nn.Module()
        paired = [(1, 0, 4, 1), (1, 8, 12, 0)]
        base = (net, nn.Identity(), torch.eye(2), torch.tensor([1, 0]))
        review = {(1, 20, 24): (0.9, "沒進 · 彈框", 0)}
        windows = [(1, 20, 24, None), (1, 24, 28, None)]
        val = [(1, 40, 44, None)]
        cache = train_even.TemporalCache()
        cache.inputs = [
            None
        ] * 9  # Four training clips followed by five validation clips.
        cache.residuals = [None] * 9
        with (
            patch("sys.argv", ["train", "--compare-focal", "--review-tsv", "all.tsv"]),
            patch.object(train_even.torch, "set_num_threads"),
            patch.object(train_even, "read_review_rows", return_value=review) as read,
            patch.object(train_even, "_training_pairs", return_value=paired),
            patch.object(train_even, "_fit_uniform", return_value=base),
            patch.object(
                train_even, "mining_windows", side_effect=[windows, [], [], [], []]
            ),
            patch.object(train_even, "validation_windows", return_value=(val, {})),
            patch.object(train_even, "TemporalCache", return_value=cache),
            patch.object(cache, "encode", return_value=torch.eye(2)),
            patch.object(
                train_even, "_probabilities", return_value=torch.tensor([0.9, 0.1])
            ),
            patch.object(train_even.vt, "probe") as probe,
            patch.object(train_even.aug, "tune_temporal") as tune,
            patch("torch.save", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            train_even.main()
        read.assert_called_once_with(Path("all.tsv"), dense=True)
        self.assertEqual(probe.call_count, 3)
        self.assertEqual(tune.call_count, 6)
        for i, seed in enumerate((42, 43, 44)):
            ce, focal = tune.call_args_list[2 * i : 2 * i + 2]
            self.assertFalse(ce.kwargs.get("focal", False))
            self.assertTrue(focal.kwargs["focal"])
            self.assertIs(ce.args[1], focal.args[1])
            self.assertEqual(ce.args[5], focal.args[5])
            self.assertEqual(ce.args[5], seed)
            self.assertEqual(sorted(ce.args[3].tolist()), [0, 1, 2, 3])
            self.assertEqual(ce.args[4].tolist(), [1, 0, 0, 0])
            for arg in (3, 4):
                self.assertTrue(torch.equal(ce.args[arg], focal.args[arg]))

    def test_full_review_cli_encodes_shifted_clips_once_before_validation(self):
        rows = {(1, 0, 4): (0.9, "沒進 · 彈框", 0), (1, 2, 6): (0.8, "4 秒內有進", 1)}
        original = (1, 0, 4, None)
        shifted = (1, 2, 6, None)
        validation = [(1, 50, 54, None)]
        base = (nn.Module(), nn.Identity(), torch.eye(2), torch.tensor([0, 1]))
        with (
            patch(
                "sys.argv", ["train", "--partial48-all", "--review-tsv", "review.tsv"]
            ),
            patch.object(train_even.torch, "set_num_threads"),
            patch.object(train_even, "read_review_rows", return_value=rows) as read,
            patch.object(train_even, "_fit_uniform", return_value=base) as fit,
            patch.object(
                train_even, "mining_windows", side_effect=[[original], [], [], [], []]
            ),
            patch.object(
                train_even, "validation_windows", return_value=(validation, {})
            ),
            patch.object(train_even.TemporalCache, "encode") as encode,
            patch.object(train_even, "compare_dense_reviews") as run,
            patch("builtins.print"),
        ):
            train_even.main()
        read.assert_called_once_with(Path("review.tsv"), dense=True)
        self.assertEqual(
            [c.args[1] for c in encode.call_args_list],
            [[original, shifted]] + [validation] * 5,
        )
        self.assertIs(run.call_args.args[-1], fit.call_args.kwargs["cache"])
        self.assertEqual(run.call_args.args[-2], rows)

    def test_background_replacement_preserves_game_counts_and_control(self):
        control = torch.arange(4).reshape(-1, 1)
        misses = [(2, torch.tensor([7])), (2, torch.tensor([8]))]
        changed = train_even._replace_background(control, [2, 1, 2, 2], misses)
        self.assertEqual(changed.flatten().tolist(), [0, 1, 8, 7])
        self.assertEqual(control.flatten().tolist(), [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "same-game"):
            train_even._replace_background(control, [1, 1, 2, 1], misses)

    def test_reviewed_comparison_adds_makes_only_in_last_arm(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        initial = nn.Module(), nn.Identity(), features, torch.tensor([0, 1])
        truth = dict(source="test", events=[dict(id=1, start=1, end=2)])
        pool = torch.tensor(
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [0.0, 5.0], [0.0, 6.0]]
        )
        scores = pool.softmax(1)[:, 1].tolist()
        reviews = {(1, 16, 20): (scores[4], 0), (1, 20, 24): (scores[5], 1)}
        windows = [(1, t, t + 4, None) for t in range(0, 24, 4)]
        with (
            patch.object(train_even, "_fit_uniform", return_value=initial),
            patch.object(train_even, "read_training_review", return_value=reviews),
            patch.object(
                train_even, "mining_windows", side_effect=[windows, [], [], [], []]
            ),
            patch.object(
                train_even,
                "validation_windows",
                return_value=([(1, 0, 4, None)], truth),
            ),
            patch.object(
                train_even, "uniform_features", side_effect=[pool] + [features[:1]] * 5
            ),
            patch.object(train_even.vt, "probe") as fit,
            patch("torch.save", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            train_even.compare_ratios(
                Path("kinetics.pth"), review_tsv=Path("review.tsv")
            )
        self.assertEqual(fit.call_count, 18)
        for i in range(0, 18, 3):
            control, hard, both = [c.args[1:] for c in fit.call_args_list[i : i + 3]]
            self.assertTrue(torch.equal(control[1], hard[1]))
            self.assertTrue(torch.equal(control[0][:-1], hard[0][:-1]))
            self.assertEqual(hard[0][-1].tolist(), [0.0, 5.0])
            self.assertEqual(hard[1][-1].item(), 0)
            self.assertTrue(torch.equal(both[0][:-1], hard[0]))
            self.assertEqual(both[0][-1].tolist(), [0.0, 6.0])
            self.assertEqual(both[1][-1].item(), 1)

    def test_mining_excludes_existing_clips_labels_and_review_tail_leaks(self):
        spans = [
            dict(role="train", start=0, end=64, events=[dict(start=14, end=16)]),
            dict(role="val", start=64, end=80, events=[]),
            dict(role="test", start=80, end=96, events=[]),
        ]
        with (
            patch.object(prepare_even, "read_json", return_value=spans),
            patch.object(
                prepare_even, "_withdrawn", return_value=[dict(start=36, end=39)]
            ),
            patch.object(
                prepare_even, "uniform_clips", return_value=[(2, 4, 8, 0)]
            ) as pairs,
            patch.object(
                prepare_even, "reviewed_misses", return_value=[dict(start=49, end=51)]
            ),
            patch.object(prepare_even, "motion_curve", side_effect=AssertionError),
        ):
            windows = prepare_even.mining_windows(2)
            pairs.assert_called_once_with(2, "train")
            dense = prepare_even.mining_windows(2, step=2)
            self.assertEqual(
                [row[1] for row in dense], [22, 24, 26, 44, 52, 54, 56, 58]
            )
            with self.assertRaises(ValueError):
                prepare_even.mining_windows(2, step=0)
        self.assertEqual(windows, [(2, t, t + 4, None) for t in (24, 44, 52, 56)])

    def test_dense_review_supplements_only_games_without_high_scores(self):
        windows = [[(g, t, t + 4, None) for t in range(0, 12, 2)] for g in (1, 2)]
        with (
            patch.object(
                train_even,
                "_fit_uniform",
                return_value=(None, nn.Identity(), None, None),
            ),
            patch.object(
                train_even, "mining_windows", side_effect=windows + [[], [], []]
            ) as mine,
            patch.object(
                train_even,
                "uniform_features",
                side_effect=[
                    torch.tensor([[0.0, 1.0]] + [[0.0, -1.0]] * 5),
                    torch.tensor([[0.0, -float(i)] for i in range(6)]),
                ],
            ),
            patch.object(train_even, "validation_windows", side_effect=AssertionError),
        ):
            rows = train_even.mine_training_candidates(dense=True)
        self.assertTrue(all(c.kwargs == {"step": 2} for c in mine.call_args_list))
        self.assertEqual([row["game"] for row in rows], [1] + [2] * 5)
        self.assertEqual([row["start"] for row in rows[1:]], [0, 2, 4, 6, 8])

    def test_partial_trials_use_same_reviewed_misses_and_exclude_makes(self):
        features, labels = torch.eye(2), torch.tensor([0, 1])
        base = nn.Module(), nn.Identity(), features, labels
        pool = torch.tensor([[1.0, 0.0]] * 4 + [[0.0, 5.0], [0.0, 6.0]])
        scores = pool.softmax(1)[:, 1].tolist()
        reviews = {(1, 16, 20): (scores[4], 0), (1, 20, 24): (scores[5], 1)}
        windows = [(1, t, t + 4, None) for t in range(0, 24, 4)]
        with (
            patch.object(train_even.vt, "probe"),
            patch.object(train_even, "_temporal_trial") as run,
            patch("torch.save", side_effect=AssertionError),
        ):
            train_even.compare_features(
                base, [(windows, pool)], [], reviews, cache=train_even.TemporalCache()
            )
        self.assertEqual([c.args[5] for c in run.call_args_list], [42, 43, 44])
        for call in run.call_args_list:
            ids, y = call.args[3:5]
            self.assertEqual(y.tolist(), [0, 1, 0, 0, 0, 0])
            self.assertEqual(ids[-1].item(), 6)
            self.assertNotIn(7, ids.tolist())
            self.assertEqual(call.args[6], 8)

    def test_miner_does_not_assign_labels_or_fit_on_validation(self):
        net, head = nn.Identity(), nn.Identity()
        windows = [(1, t, t + 4, None) for t in (0, 4, 8)]
        with (
            patch.object(
                train_even, "_fit_uniform", return_value=(net, head, None, 0)
            ) as fit,
            patch.object(
                train_even, "mining_windows", side_effect=[windows, [], [], [], []]
            ),
            patch.object(
                train_even,
                "uniform_features",
                return_value=torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]),
            ),
            patch.object(train_even, "validation_windows", side_effect=AssertionError),
            patch("torch.save", side_effect=AssertionError),
        ):
            rows = train_even.mine_training_candidates()
        fit.assert_called_once_with(48, train_even.KINETICS_WEIGHTS)
        self.assertEqual([row["start"] for row in rows], [8, 4])
        self.assertTrue(all("label" not in row for row in rows))

    def test_uniform_frames_cover_the_whole_label_without_duplicates(self):
        from basketball.features import FPS

        for frames in (16, 48, 100):
            indices = prepare_even.uniform_indices(80, 84, frames)
            self.assertEqual(len(indices), frames)
            self.assertEqual(indices[0], round(80 * FPS))
            self.assertEqual(indices[-1], round(84 * FPS) - 1)
            steps = indices[1:] - indices[:-1]
            self.assertGreater(steps.min(), 0)
            self.assertLessEqual(steps.max() - steps.min(), 1)
        with self.assertRaises(ValueError):
            prepare_even.uniform_indices(80, 81, 100)

    def test_uniform_pairs_ignore_motion_and_withdrawn_ranges(self):
        withdrawn = dict(id=17, start=18, end=20)
        spans = [
            dict(
                role="train",
                start=0,
                end=32,
                events=[dict(id=1, start=5, end=8), withdrawn],
            ),
            dict(role="val", start=32, end=48, events=[dict(id=2, start=39, end=42)]),
            dict(role="test", start=48, end=64, events=[]),
        ]
        labels = dict(excluded_training_ranges=[withdrawn])
        with (
            patch.object(prepare_even, "read_json", side_effect=[spans, labels, spans]),
            patch.object(prepare_even, "motion_curve", side_effect=AssertionError),
        ):
            self.assertEqual(
                prepare_even.uniform_clips(1, "train"), [(1, 5, 9, 1), (1, 28, 32, 0)]
            )
            windows, truth = prepare_even.validation_windows(1)
        self.assertEqual(truth["events"], spans[1]["events"])
        self.assertEqual(windows, [(1, t, t + 4, None) for t in range(32, 45, 2)])
        with self.assertRaises(ValueError):
            prepare_even.uniform_clips(1, "test")

    def test_uniform_probe_uses_only_training_rows_to_fit_the_head(self):
        def clips(game, role):
            count = (34 if game < 5 else 32) if role == "train" else 7
            return [(game, 1, 5, label) for _ in range(count) for label in (0, 1)]

        net = nn.Module()
        net.fc = nn.Linear(512, 2)
        features = torch.zeros(406, 512)
        truth = dict(source="x", events=[dict(id=1, start=1, end=3)])
        with (
            patch.object(train_even, "uniform_clips", side_effect=clips),
            patch.object(train_even.vt, "model_for", return_value=net),
            patch.object(train_even.vt, "probe") as fit,
            patch.object(
                train_even,
                "uniform_features",
                side_effect=[features[:336], features[336:]] + [features[:1]] * 5,
            ),
            patch.object(
                train_even,
                "validation_windows",
                return_value=([(1, 0, 4, None)], truth),
            ),
            patch("torch.save", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            train_even.uniform_probe(48, Path("kinetics.pth"))
        fit.assert_called_once()
        self.assertEqual(fit.call_args.args[1].shape, (336, 512))
        self.assertEqual(fit.call_args.args[2].tolist(), [0, 1] * 168)

    def test_ratio_trials_keep_positive_windows_and_exclude_high_scores(self):
        baseline = (nn.Module(), nn.Identity(), torch.eye(2), torch.tensor([0, 1]))
        truth = dict(source="test", events=[dict(id=1, start=1, end=2)])

        def extract(net, windows, frames):
            self.assertEqual(frames, 48)
            if len(windows) == 1:
                return torch.tensor([[0.0, 99.0]])  # Validation only.
            return torch.tensor([[float(windows[0][0]), 0.0], [0.0, 10.0]])

        with (
            patch.object(train_even, "_fit_uniform", return_value=baseline),
            patch.object(
                train_even,
                "mining_windows",
                side_effect=lambda g: [(g, 0, 4, None), (g, 4, 8, None)],
            ),
            patch.object(
                train_even,
                "validation_windows",
                return_value=([(1, 0, 4, None)], truth),
            ),
            patch.object(
                train_even, "uniform_features", side_effect=extract
            ) as encoder,
            patch.object(train_even.vt, "probe") as fit,
            patch("torch.save", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            train_even.compare_ratios(Path("kinetics.pth"))
        self.assertEqual(encoder.call_count, 10)
        self.assertEqual(fit.call_count, 9)
        for i, call in enumerate(fit.call_args_list):
            _, x, y = call.args
            extra = (1, 2, 4)[i % 3]
            self.assertEqual(y.tolist(), [0, 1] + [0] * extra)
            self.assertTrue(torch.equal(x[:2], torch.eye(2)))
            self.assertTrue((x[2:, 1] == 0).all())
            self.assertEqual(len(x[2:, 0].unique()), extra)
            if i % 3:
                previous = fit.call_args_list[i - 1].args[1]
                self.assertTrue(torch.equal(x[: len(previous)], previous))

    def test_withdrawn_make_preserves_other_splits_and_never_becomes_negative(self):
        import numpy as np

        source = prepare_even.game_source(1)
        truth = read_json(source.with_name(source.stem + "_made_ranges.json"))
        excluded = truth["excluded_training_ranges"]
        original = sorted(truth["events"] + excluded, key=lambda e: e["id"])
        with TemporaryDirectory() as tmp, patch.object(prepare_even, "ROOT", Path(tmp)):
            fresh = prepare_even._training_splits(1, truth)
            path = prepare_even.split_path(1)
            path.unlink()
            old = prepare_even._training_splits(1, dict(events=original))
            self.assertEqual(prepare_even._training_splits(1, truth), fresh)
            self.assertEqual(len(fresh), len(old))
            for before, after in zip(old, fresh, strict=True):
                kept = [e for e in before["events"] if e["id"] != 17]
                self.assertEqual(dict(before, events=kept), after)
        motion = np.zeros(50000)
        motion[44672] = 3
        doc = dict(train=[], val=[], gate=4)
        spans = [dict(role="train", start=0, end=800, events=[])]
        self.assertEqual(
            prepare_even.extra_negatives(1, doc, spans, motion, excluded=excluded), []
        )

    def test_only_made_shots_search_the_extra_second(self):
        import numpy as np

        from basketball.event_split import MADE_TAIL_SECONDS, train_windows

        event = dict(start=1, end=3)
        raw = np.zeros((330, 128, 128, 3), dtype=np.uint8)
        raw[110:112] = 80
        raw[210:212] = 150
        raw[255:257] = 255  # Beyond the extra second.
        self.assertEqual(train_windows(raw, [event]), [80])
        self.assertEqual(
            train_windows(raw, [event], tail_seconds=MADE_TAIL_SECONDS), [179]
        )
        self.assertEqual(event, dict(start=1, end=3))

    def test_all_splits_use_the_same_root(self):
        with patch.object(prepare_even, "ROOT", Path("samples")):
            for game in range(1, 6):
                self.assertEqual(
                    prepare_even.split_path(game), Path(f"samples/G0{game}_split.json")
                )

    def test_extra_negatives_only_use_nonoverlapping_train_peaks(self):
        import numpy as np

        doc = dict(gate=8, train=[[1, 870, 1], [1, 2000, 0]], val=[[1, 3000, 3030]])
        spans = [
            dict(role="train", start=0, end=45, events=[dict(start=14, end=16)]),
            dict(role="val", start=45, end=55, events=[]),
            dict(role="test", start=55, end=70, events=[]),
        ]
        motion = np.zeros(4200)
        # Boundary, near a make, overlapping a training clip, dev and test.
        motion[[300, 1150, 2031, 2900, 3600]] = 7.9
        motion[1700] = 8  # Already covered by the original gate.
        motion[1500], motion[1400] = 6, 5
        self.assertEqual(
            prepare_even.extra_negatives(1, doc, spans, motion), [[1, 1470, 0]]
        )

    def test_variant_preserves_validation_and_original_training_order(self):
        with TemporaryDirectory() as tmp, patch.object(train_even, "ROOT", Path(tmp)):
            for g in range(1, 6):
                doc = dict(
                    train=[[g, i, 1] for i in range(33 if g in (1, 5) else 34)],
                    made_tail_seconds=1,
                    original_positive_starts=list(range(100, 133 if g == 5 else 134)),
                    val=[[g, 600, 630]],
                    truth=dict(events=[{}] * 7),
                )
                doc["extra_negatives"] = [[g, 300, 0]]
                write_json(Path(tmp) / f"G0{g}.json", doc)
            original, val, truth = train_even.dataset(5)
            train, dev, answers = train_even.dataset(5, extra_negatives=True)
            self.assertEqual((val, truth), (dev, answers))
            self.assertEqual([r for r in train if r[2]], original)
            self.assertEqual(train[33:35], [[1, 300, 0], [2, 0, 1]])
            baseline, dev, answers = train_even.dataset(5, original_windows=True)
            self.assertEqual(baseline[0], [1, 100, 1])
            self.assertEqual((len(original), len(baseline)), (168, 169))
            self.assertEqual((dev, answers), (val, truth))
            for extra in (False, True):
                with self.assertRaisesRegex(ValueError, "five games"):
                    train_even.dataset(4, extra_negatives=extra)
            doc["extra_negatives"] = [[5, 300, 1]]
            write_json(Path(tmp) / "G05.json", doc)
            with self.assertRaises(ValueError):
                train_even.dataset(5, extra_negatives=True)
            del doc["made_tail_seconds"]
            write_json(Path(tmp) / "G05.json", doc)
            with self.assertRaisesRegex(ValueError, "make data"):
                train_even.dataset(5)

    def test_linear_probe_paired_epochs_and_replay(self):
        # Flatten a synthetic clip into the same 512 features as the video backbone.
        def tiny_model(**kwargs):
            model = nn.Sequential(nn.Flatten())
            model.fc = nn.Linear(512, 2)
            return model

        train = [(1, 0, 0), (1, 61, 1)]
        val = [(1, 122, 152)]
        truth = {"G01": dict(source="test.mp4", events=[dict(id=1, start=2, end=3)])}
        clips = (
            torch.tensor([-1.0, 1.0, 1.0]).view(3, 1, 1, 1, 1).expand(3, 1, 16, 4, 8)
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with (
            TemporaryDirectory() as tmp,
            patch.object(train_even, "ROOT", Path(tmp)),
            patch("basketball.config.MODEL_DIR", Path(tmp)),
            patch.dict(
                train_even.CLASSIFIERS,
                {
                    "5": Path(tmp) / "models/original.pt",
                    "5-extra": Path(tmp) / "models/extra.pt",
                    "5-tail": Path(tmp) / "models/tail.pt",
                    "5-extra-tail": Path(tmp) / "models/extra_tail.pt",
                },
            ),
            patch.object(train_even, "dataset", return_value=(train, val, truth)),
            patch.object(train_even.vt, "model_for", return_value=tiny_model()),
            patch.object(train_even.vt, "r2plus1d_18", tiny_model),
            patch.object(train_even.aug, "r2plus1d_18", tiny_model),
            patch.object(train_even.vt, "video_inputs", return_value=clips.__getitem__),
        ):
            train_even.run(5, None, original_windows=True)
            folder = Path(tmp) / "train5"
            self.assertEqual(read_json(folder / "summary.json")["last_epoch"], 4)
            self.assertTrue(train_even.CLASSIFIERS["5"].exists())
            self.assertFalse((folder / "best.pt").exists())
            self.assertEqual(
                read_json(folder / "replay_4.json")["details"],
                read_json(folder / "paired_4.json")["details"],
            )
            original = train_even.CLASSIFIERS["5"].read_bytes()
            train_even.run(5, None, extra_negatives=True, original_windows=True)
            self.assertTrue(train_even.CLASSIFIERS["5-extra"].exists())
            self.assertTrue((Path(tmp) / "train5_extra/summary.json").exists())
            for extra, name, folder in (
                (False, "5-tail", "train5_tail"),
                (True, "5-extra-tail", "train5_extra_tail"),
            ):
                train_even.run(5, None, extra_negatives=extra)
                self.assertTrue(train_even.CLASSIFIERS[name].exists())
                self.assertTrue((Path(tmp) / folder / "summary.json").exists())
            self.assertEqual(train_even.CLASSIFIERS["5"].read_bytes(), original)
            with (
                patch("basketball.config.MODEL_DIR", Path(tmp) / "other"),
                self.assertRaises(FileExistsError),
            ):
                train_even.run(5, None, extra_negatives=True)
