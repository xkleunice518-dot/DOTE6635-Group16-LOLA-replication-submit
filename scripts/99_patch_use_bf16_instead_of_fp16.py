from pathlib import Path
import re, datetime, py_compile

path = Path("src/lola/finetune_ctr.py")
txt = path.read_text(encoding="utf-8")

bak = Path(str(path) + ".bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
bak.write_text(txt, encoding="utf-8")
print("[backup]", bak)

# 1) Insert use_bf16/use_fp16 right after set_global_seed(seed)
if "use_bf16" not in txt:
    pat = r"(set_global_seed\(seed\)\n)"
    ins = (
        r"\1"
        r"    # Mixed precision: prefer BF16 on Ampere+ (A100) to avoid FP16 GradScaler/unscale issues\n"
        r"    use_bf16 = fp16 and torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)\n"
        r"    use_fp16 = fp16 and (not use_bf16)\n"
    )
    txt, n = re.subn(pat, ins, txt, count=1)
    if n != 1:
        raise SystemExit("Failed to insert use_bf16 block (could not find set_global_seed(seed)).")
    print("[patch] inserted use_bf16/use_fp16 block")
else:
    print("[patch] use_bf16 already present, skip insert")

# 2) If BitsAndBytesConfig exists, make compute dtype follow bf16
txt = re.sub(
    r"bnb_4bit_compute_dtype\s*=\s*torch\.float16",
    "bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16",
    txt,
)

# 3) Make model torch_dtype follow bf16/fp16 selection
# Replace: torch_dtype=torch.float16 if fp16 else None
txt, n_td = re.subn(
    r"torch_dtype\s*=\s*torch\.float16\s*if\s*fp16\s*else\s*None",
    "torch_dtype=(torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None))",
    txt,
    count=1,
)
print("[patch] torch_dtype replace:", n_td)

# 4) TrainingArguments: replace fp16=fp16 with fp16=use_fp16 + bf16=use_bf16
if "TrainingArguments(" not in txt:
    raise SystemExit("Cannot find TrainingArguments( in file.")

# Replace the first occurrence of fp16=fp16 inside TrainingArguments call
txt, n_fp = re.subn(
    r"(\n\s*)fp16\s*=\s*fp16\s*,",
    r"\1fp16=use_fp16,\1bf16=use_bf16,",
    txt,
    count=1,
)
print("[patch] training_args fp16 replace:", n_fp)
if n_fp != 1:
    # If pattern didn't match, at least ensure bf16 isn't missing in args.
    print("[warn] did not find 'fp16=fp16,' to replace. Please manually check training_args block.")

path.write_text(txt, encoding="utf-8")
py_compile.compile(str(path), doraise=True)
print("[py_compile] OK:", path)
