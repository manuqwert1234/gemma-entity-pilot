"""Check the README against the saved aggregates without loading Gemma."""
import json
from pathlib import Path

files = sorted(Path(__file__).with_name("results").glob("*.json"))
assert len(files) == 2
for path, steps, count in zip(files, (120, 200), (59, 64)):
    data = json.loads(path.read_text())
    pre, post = data["stage1"], data["stage2"]
    assert data["n_known"] == data["n_unknown"] == 300
    assert round(pre["auroc_base_known_latent"], 3) == 0.996
    assert pre["refusal_it_unknown"] == 60 / 150
    assert len(pre["steer"]) == 4
    assert all(x["refusal_known"] == 0 for x in pre["steer"].values())
    assert post["steps_done"] == steps
    assert post["refusal_rl_unknown"] == count / 150
    if steps == 200:
        assert pre["ablate"]["minus_unknown_a50"] == 45 / 150
        assert pre["ablate"]["minus_unknown_a150"] == 8 / 150
    print(f"{steps} steps: 60/150 -> {count}/150")
