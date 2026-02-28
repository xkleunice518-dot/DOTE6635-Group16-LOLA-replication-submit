from pathlib import Path
import re, datetime, py_compile

path = Path("src/lola/finetune_ctr.py")
txt = path.read_text(encoding="utf-8")

bak = Path(str(path) + ".bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
bak.write_text(txt, encoding="utf-8")
print("[backup]", bak)

def repl(m):
    indent, expr = m.group(1), m.group(2)
    lines = [
        f"{indent}preds_std = _as_numpy({expr})",
        f"{indent}# allow preds_std shape (N,) or (N,1)",
        f"{indent}if getattr(preds_std, 'ndim', 0) > 1:",
        f"{indent}    if preds_std.shape[-1] == 1:",
        f"{indent}        preds_std = preds_std.squeeze(-1)",
        f"{indent}    else:",
        f"{indent}        raise ValueError('Unexpected preds_std shape %s; expected (N,) or (N,1)' % (preds_std.shape,))",
        f"{indent}else:",
        f"{indent}    preds_std = preds_std.reshape(-1)",
    ]
    return "\n".join(lines)

pat = r"^(\s*)preds_std\s*=\s*_as_numpy\(([^)]+)\)\.squeeze\(-1\)\s*$"
txt2, n = re.subn(pat, repl, txt, flags=re.M)

print("[patched] preds_std lines:", n)
path.write_text(txt2, encoding="utf-8")
py_compile.compile(str(path), doraise=True)
print("[py_compile] OK:", path)
