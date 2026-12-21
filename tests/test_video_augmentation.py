import unittest
from importlib.util import find_spec

if find_spec("torchvision") is None:
    raise unittest.SkipTest("requires detection extra")
import torch

from basketball.modeling.train_augmented import augment, focal_loss


class ClipAugmentation(unittest.TestCase):
    def test_focal_loss_uses_true_class_per_clip_including_weight_gradient(self):
        logits = torch.tensor([[2.0, 0.0], [1.0, -1.0]], requires_grad=True)
        labels = torch.tensor([0, 1])
        pt = logits.softmax(1)[torch.arange(2), labels]
        expected = (-(1 - pt).square() * pt.log()).mean()
        actual = focal_loss(logits, labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits)[0],
            torch.autograd.grad(expected, logits)[0],
        )

    def test_focal_loss_keeps_extreme_logits_finite(self):
        logits = torch.tensor([[500.0, -500.0]] * 2, requires_grad=True)
        loss = focal_loss(logits, torch.tensor([0, 1]))
        self.assertEqual(loss.item(), 500.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_temporal_trial_retains_frozen_stats_and_stops_on_flat_f1(self):
        from unittest.mock import patch

        from torch import nn

        from basketball.modeling.train_augmented import fit_temporal, tune_temporal

        net = nn.Module()
        net.layer4 = nn.ModuleList([nn.Identity(), nn.Module()])
        net.layer4[1].conv2 = nn.Sequential(
            nn.Sequential(
                nn.Identity(),
                nn.Identity(),
                nn.Identity(),
                nn.Conv3d(1, 1, 1, bias=False),
            ),
            nn.BatchNorm3d(1),
        ).bfloat16()
        head = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            net.layer4[1].conv2[0][3].weight.fill_(1)
            head.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        snapshots = []

        def batch(ids):
            x = torch.ones(len(ids), 1, 2, 1, 1, dtype=torch.bfloat16)
            return x, x

        def evaluate(tail):
            self.assertFalse(tail.norm.training)
            self.assertFalse(tail.norm.weight.requires_grad)
            self.assertEqual(tail.norm.num_batches_tracked.item(), 0)
            snapshots.append((tail.temporal.weight.item(), tail.fc.weight[0].item()))
            return dict(f1=0.7)

        with patch("torch.save", side_effect=AssertionError), patch("builtins.print"):
            history = tune_temporal(
                net, head, batch, torch.arange(2), torch.tensor([1, 1]), 42, evaluate
            )
            fixed = fit_temporal(
                net, head, batch, torch.arange(2), torch.tensor([1, 1]), 42, epochs=2
            )
            self.assertEqual(
                snapshots[2], (fixed.temporal.weight.item(), fixed.fc.weight[0].item())
            )
            focal = tune_temporal(
                net,
                head,
                batch,
                torch.arange(2),
                torch.tensor([1, 1]),
                42,
                evaluate,
                focal=True,
            )
        self.assertEqual(snapshots[0], snapshots[len(history)])
        self.assertEqual(history[1]["objective"], "cross_entropy")
        self.assertEqual(focal[1]["objective"], "focal_gamma2")
        self.assertLess(focal[1]["loss"], history[1]["loss"])
        self.assertEqual([row["epoch"] for row in history], [0, 1, 2])
        self.assertNotEqual(snapshots[0][0], snapshots[-1][0])
        self.assertNotEqual(snapshots[0][1], snapshots[-1][1])
        self.assertEqual(net.layer4[1].conv2[0][3].weight.item(), 1)
        self.assertEqual(head.weight[0].item(), 1)

    def test_same_transform_for_all_frames(self):
        clip = torch.rand(4, 3, 1, 7, 9).repeat(1, 1, 16, 1, 1)
        a = augment(clip, torch.Generator().manual_seed(43))
        torch.testing.assert_close(a, a[:, :, :1].expand_as(a))
        self.assertFalse(torch.equal(a, clip))
        self.assertTrue(a.is_contiguous(memory_format=torch.channels_last_3d))

    def test_resume_and_motion(self):
        x = torch.arange(16).float().view(1, 1, 16, 1, 1).expand(4, 3, 16, 8, 8)
        gen = torch.Generator().manual_seed(20)
        saved = gen.get_state()
        a = augment(x, gen)
        self.assertTrue((a[:, :, 1:] > a[:, :, :-1]).all())
        torch.testing.assert_close(a, augment(x, gen.set_state(saved)))

    def test_paired_coverage_and_matching_random_stream(self):
        from basketball.modeling.train_augmented import paired_mask

        fixed = torch.Generator().manual_seed(43)
        random = torch.Generator().manual_seed(43)
        for first in (3, 5, 7, 9):
            seen = torch.zeros(317, 2, dtype=torch.int)
            for epoch in (first, first + 1):
                order = torch.randperm(317, generator=fixed)
                self.assertTrue(
                    torch.equal(order, torch.randperm(317, generator=random))
                )
                for ids in order.split(4):
                    mask = paired_mask(ids, epoch)
                    seen[ids, mask.long()] += 1
                    x = (
                        torch.arange(5.0)
                        .view(1, 1, 1, 1, 5)
                        .expand(len(ids), 1, 16, 1, 5)
                    )
                    a = augment(x, fixed, mask)
                    b = augment(x, random)
                    self.assertTrue(
                        torch.equal(a[:, 0, 0, 0, 0] > a[:, 0, 0, 0, -1], mask)
                    )
                    torch.testing.assert_close(a.sort(-1).values, b.sort(-1).values)
            self.assertTrue(torch.all(seen == 1))

    def test_validation_runs_use_separate_output_directories(self):
        import tempfile
        from pathlib import Path

        from basketball.json_io import read_json
        from basketball.modeling import video_tuning as tuning

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("one", "two"):
                out = Path(tmp) / name
                out.mkdir()
                truth = {
                    "G01": dict(source="video", events=[dict(id=1, start=0, end=2)])
                }
                result = tuning.score(
                    "probe", 2, torch.tensor([[0.0, 1.0]]), [(1, 0, 30)], truth, out=out
                )
                self.assertEqual(result["tp"], 1)
                self.assertEqual(read_json(out / "probe_2.json")["summary"], result)

    def test_validation_preserves_offset_and_partial_batch(self):
        from unittest.mock import Mock

        from basketball.modeling.video_tuning import validation_logits

        model = Mock(side_effect=lambda x: x)
        result = validation_logits(model, lambda ids: torch.tensor(list(ids)), 3, 6)
        self.assertEqual(result.tolist(), [3, 4, 5, 6, 7, 8])
        self.assertEqual(model.call_count, 2)
        self.assertTrue(result.is_inference())

    def test_restore_rejects_changed_flip_strategy(self):
        from unittest.mock import patch

        from basketball.modeling.train_augmented import _restore_checkpoint

        with (
            patch("torch.load", return_value={"paired": False}),
            self.assertRaisesRegex(ValueError, "flip strategy"),
        ):
            _restore_checkpoint("mock", None, None, None)
