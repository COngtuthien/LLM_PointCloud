"""CSV + Markdown + LaTeX writers and number formats (every reported number passes through here unmodified)."""
from __future__ import annotations

import csv
import math

from src.stage12.common import RES

TAB = RES / "tables"


def fmt(v, d=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "N/A"
    if isinstance(v, float) and abs(v) >= 1000:  # point and voxel counts
        return str(int(v)) if v == int(v) else f"{v:.1f}"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def tex(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$"),
                 ("Δ", r"$\Delta$"), ("→", r"$\to$"), ("<", "$<$"), (">", "$>$"), ("−", "-")):
        s = s.replace(a, b)
    return s


def md_table(rows, maxrows=500):
    if not rows:
        return "_no data_"
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(fmt(r.get(c, ""))).replace("|", "\\|") for c in cols) + " |" for r in rows[:maxrows]]
    return "\n".join(out)


def tex_table(rows, caption, label):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    L = [r"\begin{table}[t]", r"\centering", rf"\caption{{{tex(caption)}}}", rf"\label{{tab:{label}}}",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\toprule",
         " & ".join(tex(c) for c in cols) + r" \\", r"\midrule"]
    L += [" & ".join(tex(fmt(r.get(c, ""))) for c in cols) + r" \\" for r in rows]
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]) + "\n"


def write(name, rows, title=None, top=False, latex=True):
    """tables/<name>.{csv,md,tex}; top=True also writes the mandatory results/stage12/<name>.csv (raw precision)."""
    TAB.mkdir(parents=True, exist_ok=True)
    orig, rows = rows, rows or [{"note": "no data"}]
    cols = list(dict.fromkeys(k for r in rows for k in r))
    for p in [TAB / f"{name}.csv"] + ([RES / f"{name}.csv"] if top else []):
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: "N/A" if r.get(k, "") is None else r.get(k, "") for k in cols})
    (TAB / f"{name}.md").write_text(f"**{title or name}**\n\n" + md_table(rows, 5000) + "\n", encoding="utf-8")
    if latex and len(rows) <= 120:
        (TAB / f"{name}.tex").write_text(tex_table(rows, title or name, name.lower()), encoding="utf-8")
    return orig
