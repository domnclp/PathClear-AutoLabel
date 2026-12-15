"""Run: .venv\\Scripts\\python test_ui.py"""
from ui import PORT, allowed, build_command

label, argv, _ = build_command({"action": "autolabel", "per_task": "300", "job_size": "", "fp16": True})
assert argv[-5:] == ["--per-task", "300", "--job-size", "100", "--fp16"], argv  # blank field -> default
assert "--fp16" not in build_command({"action": "autolabel"})[1]
assert "--no-straighten" not in build_command({"action": "autolabel", "straighten": True})[1]
assert build_command({"action": "autolabel", "straighten": False})[1][-1] == "--no-straighten"
assert build_command({"action": "select", "n": "150"})[1][-2:] == ["--n", "150"]
assert build_command({"action": "split", "n": "50", "train": "70", "test": "20", "val": "10"})[1][-6:] == \
    ["--n", "50", "--ratios", "70", "20", "10"]
for bad in ({"action": "rm"}, {"action": "select", "n": "0"}, {"action": "split", "n": "abc"},
            {"action": "split", "train": "60", "test": "30", "val": "20"},     # adds up to 110
            {"action": "split", "train": "110", "test": "-10", "val": "0"}):  # negative
    try:
        build_command(bad)
        raise AssertionError(bad)
    except ValueError:
        pass

assert allowed({"Host": f"127.0.0.1:{PORT}"})
assert not allowed({"Host": f"evil.example:{PORT}"})  # DNS rebinding
assert not allowed({})
print("ok")
