"""Prints every number shown in toy-attention-kv.html, from the real llama2.c code on one toy config.

Sections 0-5: torch REPL transcripts (layout, heads, GQA, KV cache) next to the quoted source lines.
Section 2: stride_bench.c at -O3 and -Ofast.
Sections 6-7: export a toy model.py model with export.py, run run.c's forward() token by token
(harness.c), and check it against model.py's batched forward with the causal mask.

usage: python toy_kv.py > toy_kv.out.txt   (needs torch and gcc; LLAMA2C defaults to /home/dli/llama2.c)
"""
import code
import contextlib
import io
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

LLAMA2C = Path(os.environ.get("LLAMA2C", "/home/dli/llama2.c"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(LLAMA2C))
from export import legacy_export  # noqa: E402
from model import ModelArgs, Transformer, apply_rotary_emb, repeat_kv  # noqa: E402

N_HEADS, N_KV_HEADS, HEAD_SIZE, N_LAYERS, SEQ_LEN = 4, 2, 2, 2, 4
PROMPT = [1, 3, 5]  # BOS + two arbitrary ids; the toy model is untrained
SEED = 0


class Repl(code.InteractiveConsole):
    def showtraceback(self):
        e = sys.exc_info()[1]
        print(f"{type(e).__name__}: {str(e).splitlines()[0]}")


def repl(ns, *lines):
    console = Repl(ns)
    for line in lines:
        print(">>> " + line)
        console.push(line)


def source(path, first, last):
    lines = Path(path).read_text().splitlines()
    print(f"{Path(path).name} L{first}-{last}")
    for n in range(first, last + 1):
        print(f"{n}\t{lines[n - 1]}")


def section(title):
    print(f"\n## {title}")


def check(label, diff, tol=1e-5):
    assert diff < tol, (label, diff)
    print(f"check: {label}: max |diff| = {diff:.1e}")


def build_toy():
    torch.manual_seed(SEED)
    args = ModelArgs(dim=N_HEADS * HEAD_SIZE, n_layers=N_LAYERS, n_heads=N_HEADS, n_kv_heads=N_KV_HEADS,
                     vocab_size=8, hidden_dim=16, max_seq_len=SEQ_LEN, dropout=0.0)
    model = Transformer(args)
    for p in model.parameters():
        if p.dim() == 2:
            p.normal_(0.0, 0.5)  # the default std 0.02 makes every attention row nearly uniform
    return model.eval()


def capture_projections(model):
    caps = {}
    for l, layer in enumerate(model.layers):
        for name in ("wq", "wk", "wv"):
            getattr(layer.attention, name).register_forward_hook(
                lambda m, i, o, key=f"{name}{l}": caps.__setitem__(key, o[0]))
    return caps


def rotated_qk(model, caps, l, n):
    xq = caps[f"wq{l}"].view(1, n, N_HEADS, HEAD_SIZE)
    xk = caps[f"wk{l}"].view(1, n, N_KV_HEADS, HEAD_SIZE)
    q, k = apply_rotary_emb(xq, xk, model.freqs_cos[:n], model.freqs_sin[:n])
    return q[0], k[0]


def parse(out):
    steps, dumps, cur, kind = [], [], None, None
    for line in out.splitlines():
        m = re.match(r"pos (\d+)\s+token (\d+)\s+next (\d+)", line)
        if m:
            cur, kind = {"next": int(m[3]), "att": {}}, "step"
            steps.append(cur)
        elif line.startswith("cache"):
            cur, kind = {}, "cache"
            dumps.append(cur)
        elif line.startswith("    "):
            tag, values = line.strip().split(":")
            v = torch.tensor([float(s) for s in values.split()])
            if kind == "cache":
                cur[tag] = v
            elif tag == "logits":
                cur["logits"] = v
            else:
                cur["att"][int(tag.rsplit("h", 1)[1])] = v
    return steps, dumps


def main(tmp):
    torch.set_printoptions(precision=4, sci_mode=False)
    torch.set_grad_enabled(False)
    ns = {"torch": torch, "math": math, "repeat_kv": repeat_kv}

    section("0 toy config")
    source(LLAMA2C / "run.c", 239, 242)
    repl(ns,
         "n_heads, n_kv_heads, head_size = 4, 2, 2",
         "dim = n_heads * head_size",
         "kv_dim = (dim * n_kv_heads) // n_heads",
         "kv_mul = n_heads // n_kv_heads",
         "dim, kv_dim, kv_mul")

    section("1 layout: W is stored [out, in]")
    source(LLAMA2C / "run.c", 217, 229)
    source(LLAMA2C / "model.py", 105, 105)
    source(LLAMA2C / "export.py", 34, 38)
    source(LLAMA2C / "export.py", 100, 101)
    repl(ns,
         "Wk = torch.arange(32.).view(kv_dim, dim)    # 值 = 内存偏移",
         "Wk",
         "Wk.stride(), Wk.is_contiguous()",
         "x = torch.arange(8.)",
         "Wk @ x",
         "i, j = 2, 5",
         "Wk.view(-1)[i * dim + j], Wk[i, j]          # run.c 的 w[i * n + j]，n = dim",
         "WkT = Wk.T",
         "WkT.shape, WkT.stride(), WkT.is_contiguous(), WkT.data_ptr() == Wk.data_ptr()",
         "x @ WkT",
         "WkT.flatten()[:8]                           # 逻辑顺序",
         "WkT.as_strided((8,), (1,))                  # 内存里真正的前 8 个",
         "WkT.view(-1)",
         "WkT.contiguous().stride()",
         "WkT.contiguous().as_strided((8,), (1,))     # 拷贝成 [in, out] 存法后的内存")

    section("2 why layout matters: the innermost loop must walk contiguous memory")
    source(HERE / "stride_bench.c", 12, 24)
    for opt in ("-O3", "-Ofast"):
        exe = tmp / f"stride_bench{opt}"
        subprocess.run(["gcc", opt, "-march=native", str(HERE / "stride_bench.c"), "-lm", "-o", str(exe)], check=True)
        print(f"$ gcc {opt} -march=native stride_bench.c && for i in 1 2 3; do ./stride_bench; done")
        best = {}
        for _ in range(3):  # interference only slows a run down, so report the best of three
            out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
            print(out, end="")
            for m in re.finditer(r"^(.{31}) +[\d.]+ ms/matmul +([\d.]+) GB/s", out, re.M):
                best[m[1].strip()] = max(best.get(m[1].strip(), 0.0), float(m[2]))
        print(f"best of 3 {opt}: " + ", ".join(f"{name} {gbs:.1f} GB/s" for name, gbs in best.items()))
        asm = subprocess.run(["gcc", opt, "-march=native", "-S", "-o", "-", str(HERE / "stride_bench.c")],
                             check=True, capture_output=True, text=True).stdout
        for func in ("dot_rows", "axpy"):
            body = re.search(rf"^{func}:(.*?)\.cfi_endproc", asm, re.S | re.M)[1]
            print(f"asm {func} {opt}: " + ", ".join(f"{ins} {body.count(ins)}" for ins in ("vmulps", "vaddss", "vaddps", "vfmadd")))

    section("3 heads: split along the output dim")
    source(LLAMA2C / "run.c", 286, 286)
    source(LLAMA2C / "model.py", 130, 131)
    repl(ns,
         "Wq = torch.arange(64.).view(dim, dim)",
         "q = Wq @ x",
         "q.view(n_heads, head_size)                  # 第 h 行 = 头 h 的 q",
         "h = 1",
         "q[h * head_size:(h + 1) * head_size]        # run.c: s->q + h * head_size",
         "Wh = Wq[h * head_size:(h + 1) * head_size]  # 头 h 用到的权重行",
         "Wh.storage_offset(), Wh.is_contiguous()",
         "torch.equal(Wh @ x, q[h * head_size:(h + 1) * head_size])")

    section("4 GQA: q heads share kv heads in contiguous groups")
    source(LLAMA2C / "run.c", 292, 292)
    source(LLAMA2C / "model.py", 83, 91)
    repl(ns,
         "[h // kv_mul for h in range(n_heads)]       # run.c: h / kv_mul",
         "[h % n_kv_heads for h in range(n_heads)]    # 错误的分组",
         "xk = (Wk @ x).view(1, 1, n_kv_heads, head_size)   # (bs, seqlen, n_kv_heads, head_dim)",
         "e = xk[:, :, :, None, :].expand(1, 1, n_kv_heads, kv_mul, head_size)   # repeat_kv 第一步",
         "e.stride(), e.data_ptr() == xk.data_ptr()",
         "r = repeat_kv(xk, kv_mul)",
         "r.shape, r.stride(), r.data_ptr() == xk.data_ptr()",
         "r[0, 0]                                     # 第 h 行 = q 头 h 用的 k",
         "[2 * 32 * (n_kv * 128) * 2 // 1024 for n_kv in (32, 8, 1)]   # Llama-3 8B 每 token 的 KV，KiB，fp16")

    section("5 KV cache: one row per position")
    source(LLAMA2C / "run.c", 63, 63)
    source(LLAMA2C / "run.c", 86, 87)
    source(LLAMA2C / "run.c", 254, 262)
    repl(ns,
         "n_layers, seq_len = 2, 4",
         "key_cache = torch.arange(float(n_layers * seq_len * kv_dim))   # 值 = 偏移",
         "kc = key_cache.view(n_layers, seq_len, n_kv_heads, head_size)",
         "kc.stride()",
         "l, t, h = 1, 2, 3",
         "loff = l * seq_len * kv_dim",
         "loff + t * kv_dim + (h // kv_mul) * head_size   # run.c L292 的偏移",
         "kc[l, t, h // kv_mul]",
         "kc[0, :, 1]                                 # 第 0 层 kv 头 1：每行取一段",
         "kc[0, :, 1].stride()",
         "X = torch.arange(24.).view(3, dim)          # 3 个 token 的输入，一行一个",
         "K = X @ Wk.T                                # 批量：第 t 行 = 位置 t 的 k",
         "K",
         "torch.equal(K[1], Wk @ X[1])                # 逐 token：run.c 一次 forward 算一行",
         "torch.equal(K[:, 2:4], X @ Wk[2:4].T)       # kv 头 1 的两列 = Wk 第 2、3 行算出来的")

    section("6 run.c: prefill and decode are the same forward(), one token per call")
    source(LLAMA2C / "run.c", 744, 769)
    model = build_toy()
    caps = capture_projections(model)
    with contextlib.redirect_stdout(io.StringIO()):
        legacy_export(model, str(tmp / "toy.bin"))
    subprocess.run(["gcc", "-O2", f"-I{LLAMA2C}", str(HERE / "harness.c"), "-lm", "-o", str(tmp / "harness")],
                   check=True)
    out = subprocess.run([str(tmp / "harness"), str(tmp / "toy.bin"), *map(str, PROMPT)],
                         check=True, capture_output=True, text=True).stdout
    print(f"$ ./harness toy.bin {' '.join(map(str, PROMPT))}")
    print(out, end="")
    steps, dumps = parse(out)
    assert len(steps) == SEQ_LEN and len(dumps) == 2, "BOS sampled early; pick another SEED"

    n = len(PROMPT)
    ns6 = {"torch": torch, "model": model, "PROMPT": PROMPT}
    repl(ns6,
         "tokens = torch.tensor([PROMPT])",
         "logits = model(tokens, targets=torch.zeros_like(tokens))[0]   # 传 targets 才对每个位置算 logits",
         "logits.shape",
         "logits.argmax(-1)")
    logits = ns6["logits"]
    assert steps[n - 1]["next"] == logits[n - 1].argmax().item()
    check("logits, run.c pos t vs model.py row t (t = 0..2)",
          max((steps[t]["logits"] - logits[t]).abs().max().item() for t in range(n)))
    diff = 0.0
    for l in range(N_LAYERS):
        _, k = rotated_qk(model, caps, l, n)
        K, V = k.reshape(n, -1), caps[f"wv{l}"]
        for t in range(n):
            diff = max(diff, (dumps[0][f"K L{l} t{t}"] - K[t]).abs().max().item(),
                       (dumps[0][f"V L{l} t{t}"] - V[t]).abs().max().item())
    check("cache rows 0..2 after prefill vs model.py batched K (after RoPE) and V, both layers", diff)
    assert all(dumps[0][f"{c} L{l} t{n}"].abs().max() == 0 for c in "KV" for l in range(N_LAYERS))
    print(f"check: row {n} after prefill is still calloc zero in every layer (seq_len {SEQ_LEN} is capacity)")
    source(LLAMA2C / "run.c", 268, 268)
    source(LLAMA2C / "run.c", 271, 273)
    source(LLAMA2C / "model.py", 135, 135)
    # token 3 sits at pos 1 and again at pos 3: layer-0 V depends only on the token, K also on RoPE's angle
    assert steps[n - 1]["next"] == PROMPT[1], "page text assumes the first new token repeats PROMPT[1]"
    assert torch.equal(dumps[1]["V L0 t3"], dumps[1]["V L0 t1"])
    print("check: V L0 t3 == V L0 t1 exactly (same token, layer 0, no RoPE on V)")
    k1, k3 = dumps[1]["K L0 t1"].view(N_KV_HEADS, 2), dumps[1]["K L0 t3"].view(N_KV_HEADS, 2)
    c, s = math.cos(3 - 1), math.sin(3 - 1)  # head_size 2 -> one RoPE pair per head, freq 1.0
    rotated = torch.stack([k1[:, 0] * c - k1[:, 1] * s, k1[:, 0] * s + k1[:, 1] * c], dim=-1)
    check("K L0 t3 vs K L0 t1 rotated by (3 - 1) rad in each kv head", (rotated - k3).abs().max().item())

    section("7 batched prefill: t <= pos becomes a causal mask")
    source(LLAMA2C / "run.c", 290, 290)
    source(LLAMA2C / "run.c", 88, 88)
    source(LLAMA2C / "run.c", 288, 288)
    source(LLAMA2C / "model.py", 116, 117)
    source(LLAMA2C / "model.py", 148, 148)
    source(LLAMA2C / "model.py", 151, 153)
    q, k = rotated_qk(model, caps, N_LAYERS - 1, n)
    ns7 = {"torch": torch, "math": math, "q": q, "k": k, "kv_mul": N_HEADS // N_KV_HEADS, "head_size": HEAD_SIZE}
    repl(ns7,
         "mask = torch.full((1, 1, 3, 3), float(\"-inf\"))   # model.py L116，长度取 prompt 的 3",
         "mask = torch.triu(mask, diagonal=1)",
         "mask[0, 0]",
         "h = 3                                       # 最后一层的头 3，用 kv 头 h // kv_mul = 1",
         "scores = q[:, h] @ k[:, h // kv_mul].T / math.sqrt(head_size) + mask[0, 0]",
         "scores",
         "torch.softmax(scores, dim=-1)")
    diff = 0.0
    for h in range(N_HEADS):
        att = torch.softmax(q[:, h] @ k[:, h // (N_HEADS // N_KV_HEADS)].T / math.sqrt(HEAD_SIZE)
                            + ns7["mask"][0, 0], dim=-1)
        for t in range(n):
            diff = max(diff, (steps[t]["att"][h] - att[t, :t + 1]).abs().max().item())
    check("row t of the masked softmax vs run.c att at pos t, last layer, all 4 heads", diff)

    first_new = steps[n - 1]["next"]
    ns7.update(model=model, PROMPT=PROMPT, first_new=first_new)
    repl(ns7,
         "tokens4 = torch.tensor([PROMPT + [first_new]])   # model.py 没有 KV cache：整段重算",
         "logits4 = model(tokens4, targets=torch.zeros_like(tokens4))[0]",
         "model(tokens4).shape                        # 不传 targets：只算最后一个位置")
    check("decode step: run.c pos 3 (reads cached rows 0..2) vs model.py recompute row 3",
          (steps[n]["logits"] - ns7["logits4"][n]).abs().max().item())
    diff = max((dumps[1][tag] - dumps[0][tag]).abs().max().item()
               for tag in dumps[0] if not tag.endswith(f"t{n}"))
    assert diff == 0
    print("check: rows 0..2 are bit-identical before and after the decode step (append only)")
    repl(ns7, "2 / 4, 2 / 2, 2 * 512 / 2                   # 每字节权重的 FLOP：fp32 单 token / fp16 单 token / fp16 512 token")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
