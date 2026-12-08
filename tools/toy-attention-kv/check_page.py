"""Checks that toy-attention-kv.html quotes toy_kv.out.txt verbatim: source lines, REPL lines,
harness output, check lines, and the §2 bandwidth / asm numbers.

usage: python3 check_page.py   (exit 1 and list the lines that do not match)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent.parent / "content" / "standalone" / "toy-attention-kv.html"

out_text = (HERE / "toy_kv.out.txt").read_text(encoding="utf-8")
out = set(out_text.splitlines())
src = re.search(r'<script type="text/plain" id="src">\n(.*?)</script>', PAGE.read_text(encoding="utf-8"), re.S)[1]

# one leading tab, then something the script printed (REPL, tensor output, harness output, checks)
quoted = re.compile(r"^\t(>>> |tensor\(|torch\.Size|\(|\[|RuntimeError| {8}\[|pos \d|    (logits|[KV] L|att L)"
                    r"|cache |check: |True$|False$|\d+$|\$ \./harness)")
bad, n_code, n_quoted, in_code = [], 0, 0, False
for line in src.splitlines():
    m = re.match(r"^\t\t(\d+\t.*)$", line)
    if re.match(r"^\t(run\.c|model\.py|export\.py|stride_bench\.c) L\d", line):
        in_code = True  # a "file Lx-y" header; the numbered lines under it are quoted source
    elif m and in_code:
        n_code += 1
        if m[1] not in out:
            bad.append(line)
    else:
        in_code = False
        if quoted.match(line):
            n_quoted += 1
            if line[1:].split("\t//")[0] not in out:
                bad.append(line)

best = {opt: re.findall(r"([\d.]+) GB/s", re.search(rf"^best of 3 {opt}: (.*)$", out_text, re.M)[1])
        for opt in ("-O3", "-Ofast")}
rows = re.findall(r"^\t\t\[(?:out|in), (?:in|out)\] .*?\t([\d.]+) GB/s\t([\d.]+) GB/s$", src, re.M)
if [r[0] for r in rows] != best["-O3"] or [r[1] for r in rows] != best["-Ofast"]:
    bad.append(f"bandwidth table {rows} vs best of 3 {best}")
for opt, a, b in re.findall(r"^\t\t(-O3|-Ofast)\t(vmulps \d+)\t((?:vaddss|vaddps) \d+)", src, re.M):
    asm = re.search(rf"^asm dot_rows {opt}: (.*)$", out_text, re.M)[1]
    if a not in asm or b not in asm:
        bad.append(f"asm {opt} {a} {b}")

print(f"code lines {n_code}, quoted output lines {n_quoted}, bandwidth rows {len(rows)}, mismatches {len(bad)}")
for line in bad:
    print("  " + line)
sys.exit(1 if bad else 0)
