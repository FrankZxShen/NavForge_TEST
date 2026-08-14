"""Verify the assembled verl overlay (run by setup_overlay.sh)."""
import verl, verl.models, verl.trainer.main  # noqa: F401
from dataclasses import fields
from verl.trainer.config import TrainerConfig, DataConfig

have = {f.name for f in fields(TrainerConfig)}
assert "save_step_freq" in have and "disable_save_limit" in have, \
    "TrainerConfig missing patched fields"
have_d = {f.name for f in fields(DataConfig)}
assert {"val_ratio", "usage_ratio", "rollout_ratio", "use_three_images"} <= have_d, \
    "DataConfig missing NavDataset fields"
print("overlay OK: %s" % verl.__file__)
