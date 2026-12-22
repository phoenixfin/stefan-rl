"""Structural lint for paper/main.tex (a stand-in for a TeX compile where none is available).

Checks: brace balance, \\begin/\\end matching, labels vs \\ref/\\eqref, citation keys vs \\bibitem,
\\N{...} number keys vs numbers.tex, \\input / \\includegraphics targets.   Exit code 1 if any error.

    python experiments/lint_paper.py [paper/main.tex]
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in s.splitlines())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "paper", "main.tex")
    base = os.path.dirname(os.path.abspath(path))
    raw = open(path, encoding="utf-8").read()
    tex = strip_comments(raw)
    errors, warns = [], []

    # braces (ignore escaped \{ \})
    depth, line_no = 0, 1
    for i, ch in enumerate(tex):
        if ch == "\n":
            line_no += 1
        prev = tex[i - 1] if i else ""
        if ch == "{" and prev != "\\":
            depth += 1
        elif ch == "}" and prev != "\\":
            depth -= 1
            if depth < 0:
                errors.append(f"unmatched }} at line {line_no}"); depth = 0
    if depth:
        errors.append(f"{depth} unclosed {{ at end of file")

    # environments
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, name = m.groups()
        ln = tex.count("\n", 0, m.start()) + 1
        if kind == "begin":
            stack.append((name, ln))
        else:
            if not stack or stack[-1][0] != name:
                errors.append(f"\\end{{{name}}} at line {ln} does not match {stack[-1] if stack else 'nothing'}")
            else:
                stack.pop()
    for name, ln in stack:
        errors.append(f"\\begin{{{name}}} at line {ln} never closed")

    # labels / refs
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    dup = {l for l in labels if labels.count(l) > 1}
    errors += [f"duplicate label {l}" for l in sorted(dup)]
    for m in re.finditer(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex):
        if m.group(1) not in labels:
            errors.append(f"undefined reference {m.group(1)}")
    for l in labels:
        if not re.search(r"\\(?:ref|eqref)\{" + re.escape(l) + r"\}", tex):
            warns.append(f"label never referenced: {l}")

    # citations
    bib = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    for m in re.finditer(r"\\bibliography\{([^}]+)\}", tex):          # BibTeX database(s)
        for name in m.group(1).split(","):
            bp = os.path.join(base, name.strip() + ".bib")
            if not os.path.exists(bp):
                errors.append(f"bib file missing: {bp}")
                continue
            btxt = open(bp, encoding="utf-8").read()
            keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", btxt)
            dupk = {k for k in keys if keys.count(k) > 1}
            errors += [f"duplicate bib key {k}" for k in sorted(dupk)]
            bib |= set(keys)
            d = 0                                                      # brace balance of the .bib file
            for ch in re.sub(r"\\[{}]", "", btxt):
                d += (ch == "{") - (ch == "}")
                if d < 0:
                    errors.append(f"unbalanced }} in {name}.bib"); d = 0
            if d:
                errors.append(f"{d} unclosed {{ in {name}.bib")
    cited = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cited.add(k.strip())
    errors += [f"citation without bibitem: {k}" for k in sorted(cited - bib)]
    warns += [f"bibitem never cited: {k}" for k in sorted(bib - cited)]

    # number macros
    nums_path = os.path.join(base, "numbers.tex")
    defined = set(re.findall(r"\\csname num@(.*?)\\endcsname", open(nums_path).read())) if os.path.exists(nums_path) else set()
    used = [m.group(1) for m in re.finditer(r"\\N\{([^}]+)\}", tex)]
    missing = sorted({u for u in used if u not in defined})
    errors += [f"\\N{{{u}}} is not defined in numbers.tex" for u in missing]
    print(f"{len(used)} \\N uses, {len(set(used))} distinct keys, {len(defined)} keys defined")

    # files
    for m in re.finditer(r"\\input\{([^}]+)\}", tex):
        f = m.group(1)
        if not any(os.path.exists(os.path.join(base, f + ext)) for ext in ("", ".tex")):
            errors.append(f"\\input file missing: {f}")
    gpaths = re.findall(r"\{\s*\./?([^}]*?)/?\s*\}", (re.search(r"\\graphicspath\{(.*)\}", tex) or [None, ""])[1]) or [""]
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if not any(os.path.exists(os.path.join(base, g, m.group(1))) for g in gpaths + [""]):
            errors.append(f"figure missing: {m.group(1)}")

    for w in warns:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    print(f"{len(errors)} error(s), {len(warns)} warning(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
