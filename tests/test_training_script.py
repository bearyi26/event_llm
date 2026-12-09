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
@pytest.mark.parametrize(
    ("script_name", "backend", "output"),
    [
        ("train_f3_clip.sh", "f3-clip", "runs/f3_clip_instruction_cls03_cosine"),
        ("train_f3_clip_diffusion.sh", "f3-clip", "runs/f3_clip_instruction_diffusion_block32_global"),
        ("train_f3_clip_joint.sh", "f3-clip", "runs/f3_clip_instruction_joint_block32_global"),
        ("train_event_clip.sh", "event-clip", "runs/event_clip_t20_instruction_cls03_cosine"),
        ("train_f3.sh", "f3", "runs/f3_instruction_cls03_cosine"),
    ],
)
def test_fusion_scripts_run_one_stage_and_refuse_existing_output(
    tmp_path, existing, script_name, backend, output,
):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts" / script_name
    script = scripts / source.name
    shutil.copyfile(source, script)
    torchrun = root / ".venv" / "bin" / "torchrun"
    torchrun.parent.mkdir(parents=True)
    torchrun.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$TEST_LOG\"\n")
    torchrun.chmod(0o755)
    if existing:
        (root / output).mkdir(parents=True)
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
    assert args.command == "train" and args.backend == backend
    if script_name == "train_f3_clip_diffusion.sh":
        assert args.mode == "diffusion" and args.diffusion_training_block_size == 32
        assert args.diffusion_loss_normalization == "global_answer_tokens"
    elif script_name == "train_f3_clip_joint.sh":
        assert args.mode == "joint" and args.diffusion_training_block_size == 32
        assert args.diffusion_loss_normalization == "global_answer_tokens"
        assert args.joint_diffusion_weight == 0.3 and args.joint_ar_warmup_epochs == 1
    else:
        assert args.mode == "autoregressive" and args.diffusion_training_block_size is None
    assert not args.finetune_f3 and not args.init_checkpoint
    assert args.event_class_loss_weight == 0.3 and args.resampler_cls_token
    assert args.grounding_loss_weight == 0 and args.distributed
    assert args.precompute_clip_cache == (backend != "f3")
    assert (args.train_limit, args.validation_limit, args.epochs) == (84652, 1000, 20)
    assert (args.micro_batch_size, args.gradient_accumulation_steps) == (
        1 if script_name == "train_f3_clip_joint.sh" else 4, 32
    )
    assert args.lr_schedule == "cosine"
    assert args.warmup_ratio == 0.05 and args.min_lr_ratio == 0.1
    assert args.output_dir == output
    assert args.event_time_bins == 20


@pytest.mark.parametrize("existing", [False, True])
def test_clip_baseline_script_runs_one_stage_and_refuses_existing_output(tmp_path, existing):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts" / "train_clip.sh"
    script = scripts / source.name
    shutil.copyfile(source, script)
    torchrun = root / ".venv" / "bin" / "torchrun"
    torchrun.parent.mkdir(parents=True)
    torchrun.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$TEST_LOG\"\n")
    torchrun.chmod(0o755)
    if existing:
        (root / "runs" / "clip_instruction_cls03_cosine").mkdir(parents=True)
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
    assert args.command == "train" and args.backend == "clip" and args.distributed
    assert not args.finetune_f3 and not args.init_checkpoint
    assert args.event_class_loss_weight == 0.3 and args.grounding_loss_weight == 0
    assert args.resampler_cls_token and not args.resampler_cls_to_lm and not args.precompute_clip_cache
    assert (args.train_limit, args.validation_limit, args.epochs) == (84652, 1000, 20)
    assert (args.micro_batch_size, args.gradient_accumulation_steps) == (4, 32)
    assert (args.lr_schedule, args.warmup_ratio, args.min_lr_ratio) == ("cosine", 0.05, 0.1)
    assert args.output_dir == "runs/clip_instruction_cls03_cosine"


WAITERS = [
    ("wait_train_clip.sh", [], "train_clip.sh"),
    ("wait_gpu_train.sh", ["event_clip"], "train_event_clip.sh"),
    ("wait_gpu_train.sh", ["f3_clip"], "train_f3_clip.sh"),
    ("wait_gpu_train.sh", ["f3"], "train_f3.sh"),
]


@pytest.mark.parametrize("waiter, args, launcher", WAITERS)
@pytest.mark.parametrize("busy", [False, True])
def test_clip_waiter_starts_only_after_both_gpus_are_available(tmp_path, busy, waiter, args, launcher):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts" / waiter
    shutil.copyfile(source, scripts / source.name)
    (scripts / launcher).write_text(
        'printf "%s %s\\n" "$CUDA_VISIBLE_DEVICES" "$CUDA_DEVICE_ORDER" > "$TEST_STARTED"\n'
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "$1" == "--id=1" && "$TEST_BUSY" == 1 && ! -e "$TEST_WAITED" ]]; then\n'
        '  echo 513\n'
        'else\n'
        '  echo 512\n'
        'fi\n'
    )
    smi.chmod(0o755)
    sleep = bin_dir / "sleep"
    sleep.write_text('#!/usr/bin/env bash\nprintf "%s" "$1" > "$TEST_WAITED"\n')
    sleep.chmod(0o755)
    started, waited = tmp_path / "started", tmp_path / "waited"
    env = {
        **os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TEST_BUSY": str(int(busy)), "TEST_STARTED": str(started), "TEST_WAITED": str(waited),
    }
    env.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run(
        ["bash", str(scripts / source.name), *args], env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert started.read_text().strip() == "0,1 PCI_BUS_ID"
    assert waited.exists() is busy
    if busy:
        assert waited.read_text() == "60"


@pytest.mark.parametrize("waiter, args, launcher", WAITERS[:2])
@pytest.mark.parametrize("failure", ["query", "invalid", "visibility"])
def test_clip_waiter_fails_safely(tmp_path, failure, waiter, args, launcher):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts" / waiter
    shutil.copyfile(source, scripts / source.name)
    (scripts / launcher).write_text('touch "$TEST_STARTED"\n')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/usr/bin/env bash\n" + ("exit 1\n" if failure == "query" else "echo N/A\n"))
    smi.chmod(0o755)
    started = tmp_path / "started"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "TEST_STARTED": str(started)}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if failure == "visibility":
        env["CUDA_VISIBLE_DEVICES"] = "1"
    result = subprocess.run(
        ["bash", str(scripts / source.name), *args], env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0 and not started.exists()
    assert {"query": "Failed to query", "invalid": "Invalid GPU", "visibility": "CUDA_VISIBLE_DEVICES"}[
        failure
    ] in result.stderr


def test_gpu_waiter_rejects_unknown_launcher():
    script = Path(__file__).resolve().parents[1] / "scripts" / "wait_gpu_train.sh"
    result = subprocess.run(["bash", str(script), "two_stage"], capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and "Usage" in result.stderr
