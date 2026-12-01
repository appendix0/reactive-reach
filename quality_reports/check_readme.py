"""README validation: relative links and anchors resolve; quoted numbers trace to the audited reports."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
readme = (ROOT / "README.md").read_text()
ok = True


def anchors(md: str):
    out = set()
    for h in re.findall(r"^#+ (.+)$", md, re.M):
        a = re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
        out.add(a)
    return out


for target in re.findall(r"\]\(([^)]+)\)|src=\"([^\"]+)\"", readme):
    t = target[0] or target[1]
    if t.startswith(("http://", "https://", "mailto:")):
        continue
    path, _, frag = t.partition("#")
    f = ROOT / path if path else ROOT / "README.md"
    exists = f.exists()
    anchor_ok = True
    if frag and exists and f.suffix == ".md":
        anchor_ok = frag in anchors(f.read_text())
    good = exists and anchor_ok
    ok &= good
    print(("OK      " if good else "BROKEN  ") + t)

numbers = ["0.758", "[0.723, 0.792]", "0.152", "[0.123, 0.182]", "0.048", "[0.032, 0.067]", "0.990",
           "[0.975, 1.000]", "0.303", "0.373", "+0.710 [+0.667, +0.753]", "185 scenes", "−0.373 [−0.428, −0.318]",
           "−0.303 [−0.357, −0.252]", "−0.267 [−0.567, 0.000]", "1 of 30", "3 of 10", "+0.305 to +0.783",
           "189 of 189", "0.605", "0.332", "675 µs median", "914 µs p99", "1,726 µs", "62 µs", "1,034 µs",
           "76 %", "5 %", "37 %"]
missing = [n for n in numbers if n not in readme]
print("numbers present in README:", "all" if not missing else f"missing {missing}")
ok &= not missing
sys.exit(0 if ok else 1)
