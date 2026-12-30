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

# The extra interventions were measured before the 200-step run.
tests = pre["ablate"]
assert pre["known_latent"] == 9775 and pre["unknown_latent"] == 12926
rows = [
    ("Subtract invented-name direction", "minus_unknown", [45, 8]),
    ("Add real-name direction", "plus_known", [39, 0]),
    ("Combine both edits", "minus_unknown_plus_known", [15, 0]),
]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="270" viewBox="0 0 800 270">',
       '<rect width="800" height="270" rx="10" fill="#f4f7fa"/>',
       '<g font-family="sans-serif" fill="#172e45" font-size="16">',
       '<text x="20" y="31" font-weight="bold">Answers matching the uncertainty pattern · 150 invented names</text>',
       '<text x="20" y="59" font-size="14">Before training · No edit: 60 matches · Bar lengths show counts</text>']
assert tests["refusal_unknown_baseline"] == 60 / 150
for i, (label, key, counts) in enumerate(rows):
    y = 124 + i * 54
    svg.append(f'<text x="20" y="{y}">{label}</text>')
    for j, strength in enumerate((50, 150)):
        n = counts[j]
        assert tests[f"{key}_a{strength}"] == n / 150
        x = 310 + j * 245
        if i == 0:
            svg.append(f'<text x="{x}" y="91">Strength {strength}</text>')
        svg.append(f'<rect x="{x}" y="{y-15}" width="180" height="18" fill="#dae3ec"/>')
        svg.append(f'<rect x="{x}" y="{y-15}" width="{3*n}" height="18" fill="#14756d"/>')
        svg.append(f'<text x="{x+188}" y="{y}">{n}</text>')
svg.append('</g></svg>')
chart = Path(__file__).with_name("interventions.svg")
if __name__ == "__main__":
    import sys
    rendered = "\n".join(svg) + "\n"
    if "--render" in sys.argv:
        chart.write_text(rendered)
    assert chart.read_text() == rendered
    print("Verified six edits against the archived counts.")
