"""One-off migration: merge the numbered scripts in code/ into the pipeline/ package.

Kept for the record of how pipeline/ was made from code/ (first-iteration review, 28 Nov 2026). Each script
becomes one function named after what it does (see STAGES in run.py). Scripts that other scripts imported keep
their functions at module level ("lib"); the rest are wrapped whole into their function ("wrap"), so their
names cannot clash. The importlib file loaders become normal package imports.

code/ was removed once pipeline/ had rerun cleanly. To run this again, restore it first:
    git checkout a79cd5f -- first_iteration/code
(that is the commit before the review; the review's edits to steps 07, 23 and 25 were made in code/ before the
merge, so they would have to be reapplied)."""
import ast, io, pathlib, re, sys, tokenize

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "code", ROOT / "pipeline"

MODULES = {
    "pull_ted": ("Pull TED notices: the CPV 33 history, the medtech buyer history and institution notices.", [
        ("01_pull_ted_history.py", "wrap", "pull_ted_history"),
        ("06_pull_ted_buyer_history.py", "wrap", "pull_ted_buyers"),
        ("10_pull_ted_institution_activity.py", "wrap", "pull_ted_institutions")]),
    "pull_sources": ("Pull and parse the non-TED sources: Eurostat, cohesion and World Bank (B data), OpenTender, "
                     "EUDAMED actors, RRF projects, COCIR equipment age.", [
        ("eurostat.py", "lib", None),
        ("02_pull_B_sources.py", "wrap", "pull_b_sources"),
        ("16_pull_opentender.py", "wrap", "pull_opentender"),
        ("17_pull_eudamed_actors.py", "wrap", "pull_eudamed"),
        ("18_pull_rrf_projects.py", "wrap", "pull_rrf"),
        ("19_extract_cocir_age_profile.py", "wrap", "extract_cocir")]),
    "region": ("Iteration 1, region x year: panel, B-feature relevance, challenge check and 2027 outlook.", [
        ("03_build_panel.py", "wrap", "build_region_panel"),
        ("04_feature_relevance.py", "wrap", "region_relevance"),
        ("05_challenge_check_and_2027_outlook.py", "wrap", "region_outlook")]),
    "call_model": ("The call model (buyer x CPV group x quarter): evaluation, quiet-pair profile, signal tests.", [
        ("11_quiet_pairs_profile.py", "lib", "profile_quiet_pairs"),
        ("08_buyer_model.py", "wrap", "evaluate_call_model"),
        ("13_test_institution_signals.py", "wrap", "test_institution_signals"),
        ("22_test_new_signals.py", "wrap", "test_new_signals")]),
    "panel": ("Build the buyer panel and its feature families: TED notices (A, Bd, Br), institution notices (I), "
              "national-only tenders, national history, COCIR and RRF (N, C, R).", [
        ("07_build_buyer_panel.py", "lib", "build_panel"),
        ("12_institution_features.py", "lib", "build_institution_features"),
        ("20_build_national_tenders.py", "wrap", "build_national_tenders"),
        ("21_new_signal_features.py", "lib", "build_new_signal_features")]),
    "feed": ("Incumbent model (TED only), challenge check and the 2027 call feed.", [
        ("09_incumbents_and_feed.py", "lib", "build_feed")]),
    "incumbents": ("Whiteboard step 3: filters, buyer-supplier link model, incumbent and newcomer models, stages.", [
        ("23_filter_match_incumbents.py", "lib", "build_step3")]),
    "deals": ("The three deal types: open renewals, new category at a known buyer, new buyers.", [
        ("25_new_groups_and_new_buyers.py", "lib", "build_deals")]),
    "pages": ("Self-contained HTML pages: the 2027 feed, the quiet pairs and whiteboard step 3.", [
        ("14_build_feed_page.py", "wrap", "feed_page"),
        ("15_build_quiet_pairs_page.py", "wrap", "quiet_pairs_page"),
        ("24_build_step3_page.py", "wrap", "step3_page")]),
}
PKG_IMPORTS = {"panel": ["call_model"], "incumbents": ["feed", "panel"], "deals": ["feed", "panel", "incumbents"]}
# text edits per script before merging: (regex, replacement)
EDITS = {
    "12_institution_features.py": [(r'^s7 = load\("s7", "07_build_buyer_panel.py"\)\n', ""),
                                   (r'^s11 = load\("s11", "11_quiet_pairs_profile.py"\)\n', ""),
                                   (r"\bs7\.", ""), (r"\bs11\.", "call_model.")],
    "20_build_national_tenders.py": [(r'^_s = importlib.*\n^panel = importlib.*\n^_s\.loader.*\n^norm_name, cpv_groups = .*\n', "")],
    "23_filter_match_incumbents.py": [(r'^s9 = load\("s9", .*\)\n', ""), (r'^s21 = load\("s21", .*\)\n', ""),
                                      (r"\bs9\.", "feed."), (r"\bs21\.", "panel.")],
    "25_new_groups_and_new_buyers.py": [(r'^s(9|12|21|23) = load\(.*\)\n', ""), (r"\bs9\.", "feed."), (r"\bs12\.", "panel."),
                                        (r"\bs21\.", "panel."), (r"\bs23\.", "incumbents.")],
    "02_pull_B_sources.py": [(r"\bes\.get\(", "eurostat_get(")],
    "eurostat.py": [(r"^def get\(", "def eurostat_get(")],
}
DROP_DEFS = {"12_institution_features.py": {"load", "first"}, "21_new_signal_features.py": {"load"},
             "23_filter_match_incumbents.py": {"load"}, "25_new_groups_and_new_buyers.py": {"load"}}
DROP_IMPORTS = {"import eurostat as es"}


def string_lines(src):
    """Line numbers (1-based) that continue a multi-line string: never re-indent them."""
    out = set()
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type in (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1), getattr(tokenize, "FSTRING_END", -1)) and t.end[0] > t.start[0]:
            out.update(range(t.start[0] + 1, t.end[0] + 1))
    return out


def is_guard(n):
    return isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)


def convert(fname, mode, func):
    src = (SRC / fname).read_text()
    for pat, rep in EDITS.get(fname, []):
        src = re.sub(pat, rep, src, flags=re.M)
    tree = ast.parse(src)
    lines = src.splitlines()
    strl = string_lines(src)
    body = list(tree.body)
    doc = None
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        doc = body[0].value.value
        body = body[1:]
    imports, rest = [], []
    for n in body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            imports.append(ast.unparse(n))
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in DROP_DEFS.get(fname, set()):
            continue
        else:
            rest.append(n)
    # each kept node spans from its first line to the line before the next kept node (comments travel along)
    starts = [min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) for n in rest]
    spans = []
    for i, n in enumerate(rest):
        end = starts[i + 1] - 1 if i + 1 < len(rest) else len(lines)
        # stop before any dropped node in between
        nxt = [m.lineno for m in body if m not in rest and m.lineno > n.end_lineno and m.lineno <= end]
        if nxt:
            end = min(nxt) - 1
        spans.append((n, starts[i], end))

    def text(a, b, shift):
        out = []
        for ln in range(a, b + 1):
            s = lines[ln - 1]
            if ln in strl or not s.strip():
                out.append(s)
            elif shift > 0:
                out.append(" " * shift + s)
            else:
                out.append(s[-shift:] if s.startswith(" " * -shift) else s.lstrip())
        return out

    docline = (doc or "").strip().replace('"""', "'''")
    head = f"Former code/{fname}."
    fdoc = [f'    """{docline}\n\n    {head}"""'] if doc else [f'    """{head}"""']
    out = []
    if mode == "lib":
        for n, a, b in spans:
            if is_guard(n):
                out += [f"def {func}():"] + fdoc
                out += text(n.body[0].lineno, b, 0)
            else:
                out += text(a, b, 0)
        if func is None and doc:
            out = [f"# {l}" if l else "#" for l in docline.splitlines()] + [""] + out
    else:
        out += [f"def {func}():"] + fdoc
        for n, a, b in spans:
            if is_guard(n):
                out += text(n.body[0].lineno, b, 0)   # already indented once: the function's level
            else:
                out += text(a, b, 4)
    return imports, out


def tidy_imports(imps):
    """One plain `import` line (sorted) and one `from` line per module; importlib is no longer needed."""
    plain, froms = set(), {}
    for x in imps:
        n = ast.parse(x).body[0]
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("importlib"):
                    continue
                plain.add(a.name + (f" as {a.asname}" if a.asname else ""))
        else:
            froms.setdefault(n.module, set()).update(a.name + (f" as {a.asname}" if a.asname else "") for a in n.names)
    simple = sorted(x for x in plain if " as " not in x and "." not in x)
    out = [f"import {', '.join(simple)}"] if simple else []
    out += [f"import {x}" for x in sorted(plain) if x not in simple]
    out += [f"from {m} import {', '.join(sorted(v))}" for m, v in sorted(froms.items())]
    return out


def build():
    DST.mkdir(exist_ok=True)
    (DST / "__init__.py").write_text('"""Medtech tender foresight pipeline (first iteration). Run it with run.py."""\n')
    for mod, (title, parts) in MODULES.items():
        imps, chunks = [], []
        for fname, mode, func in parts:
            i, c = convert(fname, mode, func)
            imps += [x for x in i if x not in DROP_IMPORTS]
            bar = "# " + "-" * 100
            chunks += ["", "", bar, f"# {func or fname}  (was code/{fname})", bar] + c
        imports = tidy_imports(imps) + [f"from . import {m}" for m in PKG_IMPORTS.get(mod, [])]
        funcs = [f for _, _, f in parts if f]
        head = [f'"""{title}\n\nStages (run with `python run.py <stage>`): {", ".join(funcs)}.\n"""']
        (DST / f"{mod}.py").write_text("\n".join(head + imports + chunks) + "\n")
        print("wrote", mod)


if __name__ == "__main__":
    build()
