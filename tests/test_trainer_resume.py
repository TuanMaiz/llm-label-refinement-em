"""Resume support (D29, T4 runs): a run interrupted after any epoch and resumed
must end identical to an uninterrupted run. CPU only, tiny synthetic model."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_scheduler

from experiments.trainer import Trainer

EPOCHS = 4


class TinyMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(50, 8)
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(8, 2)
        self.embedding.weight.requires_grad_(False)   # a frozen part, like LoRA's base

    def forward(self, input_ids, attention_mask, labels):
        hidden = self.dropout(self.embedding(input_ids).mean(dim=1))
        logits = self.head(hidden)
        return SimpleNamespace(loss=nn.functional.cross_entropy(logits, labels), logits=logits)

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / "model.pt")


class NoTokenizer:
    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


def seed_all(seed=7):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def rows(n, offset):
    g = torch.Generator().manual_seed(offset)
    ids = torch.randint(0, 50, (n, 6), generator=g)
    labels = (ids[:, 0] % 2).long()
    return [{"input_ids": ids[i], "attention_mask": torch.ones(6, dtype=torch.long), "labels": labels[i]}
            for i in range(n)]


def collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def build(seed=7):
    """Same order of seeding and construction as experiments.train_student."""
    seed_all(seed)
    model = TinyMatcher()
    train_loader = DataLoader(rows(40, 1), batch_size=4, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(rows(20, 2), batch_size=4, shuffle=False, collate_fn=collate)
    trainer = Trainer(model, NoTokenizer(), device="cpu", learning_rate=0.05, precision="fp32",
                      wandb_project=None, checkpoint_metric="macro_f1", gradient_accumulation_steps=2)
    steps = 5 * EPOCHS
    trainer.scheduler = get_scheduler("linear", optimizer=trainer.optimizer,
                                      num_warmup_steps=2, num_training_steps=steps)
    return model, trainer, train_loader, val_loader


class Crash(RuntimeError):
    pass


class ResumeTest(unittest.TestCase):
    def run_full(self, out, seed=7):
        model, trainer, tl, vl = build(seed)
        history = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out), early_stopping_patience=99)
        return model, trainer, history

    def assert_same(self, a, b):
        for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(pa, pb), na)

    def test_resume_after_each_epoch_matches_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_model, ref_trainer, ref_history = self.run_full(Path(tmp) / "full")
            for crash_epoch in range(2, EPOCHS + 1):
                out = Path(tmp) / f"crash{crash_epoch}"
                model, trainer, tl, vl = build()
                original = trainer.train_epoch
                def failing(loader, epoch, *a, _orig=original, _crash=crash_epoch, **k):
                    if epoch == _crash:
                        raise Crash()
                    return _orig(loader, epoch, *a, **k)
                trainer.train_epoch = failing
                with self.assertRaises(Crash):
                    trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out), early_stopping_patience=99)
                state = json.loads((out / "resume" / "resume_state.json").read_text())
                self.assertEqual(state["last_completed_epoch"], crash_epoch - 1)
                self.assertFalse(state["finished"])
                # "new session": rebuild everything and resume
                model, trainer, tl, vl = build()
                history = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out),
                                        early_stopping_patience=99, resume=True)
                self.assertEqual(history, ref_history)
                self.assert_same(model, ref_model)
                self.assertEqual(trainer.global_step, ref_trainer.global_step)
                self.assertEqual(trainer.best_epoch, ref_trainer.best_epoch)
                self.assertEqual(trainer.resumed_after_epochs, [crash_epoch - 1])
                best = torch.load(out / "best_model" / "model.pt")
                ref_best = torch.load(Path(tmp) / "full" / "best_model" / "model.pt")
                for k in ref_best:
                    self.assertTrue(torch.equal(best[k], ref_best[k]), k)
                self.assertEqual(json.loads((out / "decision_threshold.json").read_text()),
                                 json.loads((Path(tmp) / "full" / "decision_threshold.json").read_text()))
                final = json.loads((out / "resume" / "resume_state.json").read_text())
                self.assertEqual((final["last_completed_epoch"], final["finished"]), (EPOCHS, True))

    def test_crash_while_swapping_best_checkpoint(self):
        """Crash after a new best is saved but before its resume point: the previous
        best comes back and the epoch is rerun, ending like the uninterrupted run."""
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(40):
                ref_model, ref_trainer, ref_history = self.run_full(Path(tmp) / f"full{seed}", seed)
                improved = [e for e in range(2, EPOCHS + 1)
                            if ref_history["val_macro_f1"][e - 1] > max(ref_history["val_macro_f1"][:e - 1])]
                if improved:
                    break
            else:
                self.fail("no seed with a later improving epoch")
            crash_epoch = improved[0]
            out = Path(tmp) / "swap"
            model, trainer, tl, vl = build(seed)
            original = trainer.save_resume_state
            def failing(save_dir, epoch, *a, _orig=original, **k):
                if epoch == crash_epoch:
                    raise Crash()
                return _orig(save_dir, epoch, *a, **k)
            trainer.save_resume_state = failing
            with self.assertRaises(Crash):
                trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out), early_stopping_patience=99)
            self.assertTrue((out / "best_model.prev").exists())
            model, trainer, tl, vl = build(seed)
            history = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out),
                                    early_stopping_patience=99, resume=True)
            self.assertEqual(history, ref_history)
            self.assert_same(model, ref_model)
            self.assertFalse((out / "best_model.prev").exists())
            best = torch.load(out / "best_model" / "model.pt")
            ref_best = torch.load(Path(tmp) / f"full{seed}" / "best_model" / "model.pt")
            for k in ref_best:
                self.assertTrue(torch.equal(best[k], ref_best[k]), k)

    def test_crash_during_first_epoch_save(self):
        """Crash after epoch 1's best is saved but before any resume point: the
        run starts over and ends like the uninterrupted run."""
        with tempfile.TemporaryDirectory() as tmp:
            ref_model, _, ref_history = self.run_full(Path(tmp) / "full")
            out = Path(tmp) / "first"
            model, trainer, tl, vl = build()
            original = trainer.save_resume_state
            def failing(save_dir, epoch, *a, _orig=original, **k):
                if epoch == 1:
                    raise Crash()
                return _orig(save_dir, epoch, *a, **k)
            trainer.save_resume_state = failing
            with self.assertRaises(Crash):
                trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out), early_stopping_patience=99)
            self.assertTrue((out / "best_model").exists())
            self.assertFalse((out / "resume" / "state.pt").exists())
            model, trainer, tl, vl = build()
            history = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out),
                                    early_stopping_patience=99, resume=True)
            self.assertEqual(history, ref_history)
            self.assert_same(model, ref_model)

    def test_finished_run_does_not_train_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            ref_model, _, ref_history = self.run_full(out)
            model, trainer, tl, vl = build()
            history = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out),
                                    early_stopping_patience=99, resume=True)
            self.assertEqual(history, ref_history)
            self.assertEqual(trainer.resumed_after_epochs, [])

    def test_fresh_start_refuses_existing_resume_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            self.run_full(out)
            model, trainer, tl, vl = build()
            with self.assertRaises(FileExistsError):
                trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out), early_stopping_patience=99)

    def test_early_stop_is_remembered(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            model, trainer, tl, vl = build()
            history = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out), early_stopping_patience=1)
            state = json.loads((out / "resume" / "resume_state.json").read_text())
            self.assertTrue(state["finished"])
            model, trainer, tl, vl = build()
            again = trainer.train(tl, vl, num_epochs=EPOCHS, save_dir=str(out),
                                  early_stopping_patience=1, resume=True)
            self.assertEqual(again, history)


if __name__ == "__main__":
    unittest.main()
