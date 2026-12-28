# -*- coding: utf-8 -*-
"""Edit Python source at given positions instead of printing the tree with ast.unparse.

ast.unparse of Python 3.12+ writes f-strings that Python 3.7, the environment of the study, cannot read
(f'{x['a']}'), and it drops the comments. Editing the text changes only what the rule changes."""
import ast, io, tokenize


def _offsets(raw):
    o = [0]
    for line in raw.splitlines(keepends=True):
        o.append(o[-1] + len(line))
    return o


def add_seed(code, calls, value=42):
    """Insert random_state=value as last keyword of each call node (positions of ast.parse(code))."""
    raw = code.encode("utf-8")
    off = _offsets(raw)
    for n in sorted(calls, key=lambda n: (n.end_lineno, n.end_col_offset), reverse=True):
        a, b = off[n.func.end_lineno - 1] + n.func.end_col_offset, off[n.end_lineno - 1] + n.end_col_offset
        toks = [t.string for t in tokenize.generate_tokens(io.StringIO(raw[a:b].decode("utf-8")).readline)
                if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)]
        # toks[-1] is the closing bracket of the call, toks[-2] tells whether a trailing comma is already there
        sep = "" if not (n.args or n.keywords) else " " if toks[-2] == "," else ", "
        raw = raw[:b - 1] + f"{sep}random_state={value}".encode() + raw[b - 1:]
    return raw.decode("utf-8")
