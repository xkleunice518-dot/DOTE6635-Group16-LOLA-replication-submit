from pathlib import Path
import re, datetime, py_compile

path = Path("src/lola/finetune_ctr.py")
txt = path.read_text(encoding="utf-8")

bak = Path(str(path) + ".bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
bak.write_text(txt, encoding="utf-8")
print("[backup]", bak)

def repl_labels(m):
    indent = m.group(1)
    lines = [
        indent + "labels = _as_numpy(labels)",
        indent + "# allow labels shape (N,) or (N,1)",
        indent + "if getattr(labels, 'ndim', 0) > 1:",
        indent + "    if labels.shape[-1] == 1:",
        indent + "        labels = labels.squeeze(-1)",
        indent + "    else:",
        indent + '        raise ValueError(f"Unexpected labels shape {labels.shape}; expected (N,) or (N,1)")',
        indent + "else:",
        indent + "    labels = labels.reshape(-1)",
    ]
    return "\n".join(lines)

def repl_preds(m):
    indent = m.group(1)
    lines = [
        indent + "preds = _as_numpy(preds)",
        indent + "# allow preds shape (N,) or (N,1)",
        indent + "if getattr(preds, 'ndim', 0) > 1:",
        indent + "    if preds.shape[-1] == 1:",
        indent + "        preds = preds.squeeze(-1)",
        indent + "    else:",
        indent + '        raise ValueError(f"Unexpected preds shape {preds.shape}; expected (N,) or (N,1) for regression")',
        indent + "else:",
        indent + "    preds = preds.reshape(-1)",
    ]
    return "\n".join(lines)

# Patch the squeeze(-1) lines (works for your current error line)
pat_labels = r"^(\s*)labels\s*=\s*_as_numpy\(labels\)\.squeeze\(-1\)\s*$"
pat_preds  = r"^(\s*)preds\s*=\s*_as_numpy\(preds\)\.squeeze\(-1\)\s*$"

txt2, n1 = re.subn(pat_labels, repl_labels, txt, flags=re.M)
txt2, n2 = re.subn(pat_preds,  repl_preds,  txt2, flags=re.M)

print("[patched] labels lines:", n1, "preds lines:", n2)
if n1 == 0:
    raise SystemExit("Patch did not find the labels squeeze line. Run: grep -n \"labels = _as_numpy(labels).*squeeze\" src/lola/finetune_ctr.py")

path.write_text(txt2, encoding="utf-8")
py_compile.compile(str(path), doraise=True)
print("[py_compile] OK:", path)
