import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from event_llm.cli import _build_parser


@pytest.mark.parametrize("failure", [None, "stage1", "missing_checkpoint", "existing_stage2"])
def test_two_stage_script_runs_in_order_and_stops_safely(tmp_path, failure):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts" / "train_two_stage.sh"
    script = scripts / source.name
    shutil.copyfile(source, script)
    torchrun = root / ".venv" / "bin" / "torchrun"
    torchrun.parent.mkdir(parents=True)
    torchrun.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$TEST_LOG\"\n"
        "if [[ \"$*\" == *semantic-adapt* ]]; then\n"
        "  if [[ \"${TEST_FAILURE:-}\" == stage1 ]]; then exit 7; fi\n"
        "  mkdir -p runs/f3_semantic_stage1\n"
        "  touch runs/f3_semantic_stage1/config.json runs/f3_semantic_stage1/adapter.pt\n"
        "  if [[ \"${TEST_FAILURE:-}\" != missing_checkpoint ]]; then "
        "touch runs/f3_semantic_stage1/f3.pt; fi\n"
        "fi\n"
    )
    torchrun.chmod(0o755)
    if failure == "existing_stage2":
        (root / "runs" / "f3_instruction_stage2").mkdir(parents=True)
    log = tmp_path / "commands"
    env = {**os.environ, "TEST_LOG": str(log), "TEST_FAILURE": failure or ""}
    result = subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True)
    lines = log.read_text().splitlines() if log.exists() else []
    if failure:
        assert result.returncode != 0
        assert len(lines) == (0 if failure == "existing_stage2" else 1)
        if failure == "missing_checkpoint":
            assert "missing f3.pt" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    parser = _build_parser()
    stage1, stage2 = [parser.parse_args(shlex.split(line)[4:]) for line in lines]
    assert (stage1.command, stage2.command) == ("semantic-adapt", "train")
    assert stage1.output_dir == stage2.init_checkpoint
    assert stage1.epochs == stage2.epochs == 15
    assert stage1.save_every_epoch and stage2.save_every_epoch
    assert stage1.visualize_every_epoch and stage2.visualize_every_epoch


@pytest.mark.parametrize("existing", [False, True])
def test_f3_clip_script_runs_one_stage_and_refuses_existing_output(tmp_path, existing):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts" / "train_f3_clip.sh"
    script = scripts / source.name
    shutil.copyfile(source, script)
    torchrun = root / ".venv" / "bin" / "torchrun"
    torchrun.parent.mkdir(parents=True)
    torchrun.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$TEST_LOG\"\n")
    torchrun.chmod(0o755)
    if existing:
        (root / "runs" / "f3_clip_instruction_cls03_cosine").mkdir(parents=True)
    log = tmp_path / "commands"
    result = subprocess.run(
        ["bash", str(script)], cwd=tmp_path, env={**os.environ, "TEST_LOG": str(log)},
        capture_output=True, text=True,
    )
    if existing:
        assert result.returncode != 0 and not log.exists()
        return
    assert result.returncode == 0, result.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 1
    args = _build_parser().parse_args(shlex.split(lines[0])[4:])
    assert args.command == "train" and args.backend == "f3-clip"
    assert not args.finetune_f3 and not args.init_checkpoint
    assert args.event_class_loss_weight == 0.3 and args.resampler_cls_token
    assert args.grounding_loss_weight == 0
    assert args.lr_schedule == "cosine"
    assert args.warmup_ratio == 0.05 and args.min_lr_ratio == 0.1
