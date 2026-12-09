import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("failure", [None, "query", "invalid", "evaluation", "no_matches"])
def test_diffusion_waiter_selects_tests_and_scores(tmp_path, failure):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts/wait_test_diffusion.sh"
    shutil.copyfile(source, scripts / source.name)
    run = root / "runs/diffusion"
    for epoch, loss, mode in [(1, 1.26, "diffusion"), (2, 1.25, "diffusion"),
                              (3, 1.20, "diffusion"), (4, 1.10, "autoregressive")]:
        checkpoint = run / f"checkpoints/epoch_{epoch:03d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter.pt").touch()
        (checkpoint / "config.json").write_text(json.dumps({
            "mode": mode, "validation_loss": 2.0 if failure == "no_matches" else loss,
        }))
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if '-m' not in sys.argv:\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
        "args = sys.argv[sys.argv.index('-m'):]\n"
        "with open(os.environ['TEST_LOG'], 'a') as f:\n"
        "    f.write(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'], args]) + '\\n')\n"
        "if os.environ['TEST_FAILURE'] == 'evaluation':\n"
        "    sys.exit(7)\n"
        "output = Path(args[args.index('--output-dir') + 1])\n"
        "output.mkdir(parents=True)\n"
        "if args[1] == 'event_llm.cli':\n"
        "    (output / 'predictions.jsonl').write_text('{}\\n' * 100)\n"
    )
    python.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ $TEST_FAILURE == query ]]; then exit 1; fi\n'
        'if [[ $TEST_FAILURE == invalid ]]; then echo N/A; exit; fi\n'
        'if [[ -f $TEST_WAITED ]]; then echo 512; else echo 513; fi\n'
    )
    smi.chmod(0o755)
    sleep = bin_dir / "sleep"
    sleep.write_text('#!/usr/bin/env bash\necho "$1" > "$TEST_WAITED"\n')
    sleep.chmod(0o755)
    log, waited = tmp_path / "commands", tmp_path / "waited"
    env = {
        **os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GOOGLE_API_KEY": "test-not-a-real-key", "GPU_ID": "1",
        "GPU_FREE_THRESHOLD_MIB": "512", "GPU_POLL_SECONDS": "60",
        "TEST_LOG": str(log), "TEST_WAITED": str(waited), "TEST_FAILURE": failure or "",
    }
    env.pop("CUDA_VISIBLE_DEVICES", None)
    command = ["bash", str(scripts / source.name), "runs/diffusion", "results"]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    if failure:
        assert result.returncode != 0
        assert len(calls) == (1 if failure == "evaluation" else 0)
        return
    assert result.returncode == 0, result.stderr
    assert waited.read_text().strip() == "60"
    assert len(calls) == 4
    for index, epoch in enumerate([2, 3]):
        visibility, args = calls[index * 2]
        assert visibility == "1"
        assert args[args.index("--checkpoint") + 1].endswith(f"epoch_{epoch:03d}")
        assert args[args.index("--test-count") + 1] == "100"
        assert args[args.index("--device") + 1] == "cuda:0"
        assert args[args.index("--diffusion-steps") + 1] == "32"
        _, score_args = calls[index * 2 + 1]
        assert score_args[1] == "event_llm.score_predictions"
        assert score_args[score_args.index("--model") + 1] == "gemini-4-hydrogen"
    again = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
    assert again.returncode != 0 and "NEW output directory" in again.stderr
