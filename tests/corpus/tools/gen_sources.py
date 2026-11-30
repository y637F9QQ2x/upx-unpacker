"""Generate C sources with enough code mass to exercise UPX filters (CALL/JMP/Jcc rel32)."""
import random
import sys

def gen(n_funcs: int, seed: int, freestanding: bool, export: bool = False) -> str:
    rng = random.Random(seed)
    out = []
    out.append("typedef unsigned long ulong;")
    out.append("volatile int sink;")
    out.append('static const char *messages[] = {' + ", ".join(f'"message number {i} from the sample"' for i in range(24)) + "};")
    for k in range(n_funcs):
        out.append(f"int f{k}(int x);")
    attr = "__declspec(dllexport) " if export else ""
    for k in range(n_funcs):
        body = []
        body.append(f"{attr if k % 7 == 0 else ''}__attribute__((noinline)) int f{k}(int x) {{")
        body.append("  int acc = x;")
        for blk in range(rng.randint(2, 4)):
            cond = rng.choice(["acc & 1", "acc > 100", "(acc ^ 0x5a) < 77", "(acc & 3) == 1", "acc != 42"])
            body.append(f"  if ({cond}) {{")
            for _ in range(rng.randint(8, 30)):
                op = rng.choice(["acc = acc * 31 + 7;", "acc ^= acc >> 3;", "sink = acc;", "acc += sink;",
                                 "acc -= 0x1234;", "acc = (acc << 2) | (acc >> 29);"])
                body.append("    " + op)
            if k > 2:
                target = rng.randrange(0, k)
                body.append(f"    if (acc & 0x40) acc = f{target}(acc - 1);")
            body.append("  } else {")
            body.append(f"    acc += {rng.randint(1, 1000)};")
            body.append("  }")
        body.append("  switch (acc & 7) {")
        for case in range(8):
            body.append(f"  case {case}: acc += {rng.randint(1, 99)}; sink = acc; break;")
        body.append("  }")
        body.append("  return acc;")
        body.append("}")
        out.extend(body)
    out.append("int (*table[])(int) = {" + ", ".join(f"f{k}" for k in range(n_funcs)) + "};")
    out.append("int run_all(int seed) { int acc = seed; for (int i = 0; i < (int)(sizeof(table)/sizeof(table[0])); i++) acc ^= table[i](acc + i); return acc + (int)(ulong)messages[acc & 15][0]; }")
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]); free = sys.argv[3] == "1"; export = len(sys.argv) > 4 and sys.argv[4] == "1"
    sys.stdout.write(gen(n, seed, free, export))
