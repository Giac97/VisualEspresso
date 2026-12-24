# SPDX-License-Identifier: GPL-3.0-or-later
"""Parser for Quantum ESPRESSO helpdoc input definitions (``INPUT_*.def``).

The ``.def`` files are Tcl scripts evaluated by QE's helpdoc tool. We do not run Tcl. We implement
the small subset of Tcl list syntax they use:

* commands are words separated by whitespace and terminated by newline or ``;``;
* ``{...}`` groups a word verbatim (balanced braces, no substitution);
* ``"..."`` groups a word with backslash escapes;
* ``\\<whitespace>`` joins a word (``nspin\\ or\\ npol``), ``\\<newline>`` continues a command;
* ``#`` at the start of a command is a comment;
* ``set name {value}`` defines a variable that ``$name`` words expand to.

Text bodies (``info``, ``default``, ``opt``, ...) are never tokenized: their raw text is normalized
for display. Structural bodies (``namelist``, ``var``, ``card``, ``choose``, ...) are parsed
recursively. Unknown commands produce a :class:`ParseWarning`; the test suite requires zero
warnings for every vendored QE version, so new helpdoc constructs are noticed instead of being
silently dropped.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field, replace
from pathlib import Path

from pwgui.core.qe.schema.model import (
    Card,
    Flag,
    Namelist,
    Option,
    ParseWarning,
    ProgramSchema,
    Variable,
    VariableKind,
    parse_default,
)
from pwgui.errors import SchemaError

# ====================================================================== tokenizer


@dataclass(frozen=True)
class Word:
    """One word of a ``.def`` command, as tokenized."""

    text: str
    braced: bool  # {...}: verbatim; else bare or quoted (substitution applied)
    line: int  # 1-based line in the file


@dataclass(frozen=True)
class Command:
    """A ``.def`` command: its name and arguments (words)."""

    words: tuple[Word, ...]

    @property
    def name(self) -> str:
        return self.words[0].text

    @property
    def line(self) -> int:
        return self.words[0].line


def tokenize(text: str, first_line: int = 1) -> list[Command]:
    """Split a Tcl script body into commands; ``$name`` is substituted later (``_Builder.text``)."""
    commands: list[Command] = []
    words: list[Word] = []
    i, n, line = 0, len(text), first_line

    def end_command() -> None:
        nonlocal words
        if words:
            commands.append(Command(tuple(words)))
            words = []

    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            end_command()
        elif c == ";":
            i += 1
            end_command()
        elif c in " \t\r\f\v":
            i += 1
        elif c == "\\" and i + 1 < n and text[i + 1] == "\n":  # line continuation
            line += 1
            i += 2
        elif c == "#" and not words:  # comment to end of line
            while i < n and text[i] != "\n":
                i += 1
        elif c == "{":
            start_line, depth, j = line, 1, i + 1
            while j < n and depth:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    if text[j + 1] == "\n":
                        line += 1
                    j += 2
                    continue
                if ch == "\n":
                    line += 1
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                j += 1
            if depth:
                raise SchemaError(f"line {start_line}: unbalanced '{{'")
            words.append(Word(text[i + 1 : j - 1], True, start_line))
            i = j
        elif c == '"':
            start_line, j, buf = line, i + 1, []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                    continue
                if text[j] == "\n":
                    line += 1
                buf.append(text[j])
                j += 1
            if j >= n:
                raise SchemaError(f"line {start_line}: unterminated '\"'")
            words.append(Word("".join(buf), False, start_line))
            i = j + 1
        else:
            j, buf = i, []
            while j < n and text[j] not in " \t\r\n;":
                if text[j] == "\\" and j + 1 < n and text[j + 1] != "\n":
                    buf.append(text[j + 1])  # escaped char (e.g. space) is part of the word
                    j += 2
                    continue
                buf.append(text[j])
                j += 1
            words.append(Word("".join(buf), False, line))
            i = j
    end_command()
    return commands


# ====================================================================== text helpers

_REF = re.compile(r"@ref\s+([A-Za-z_][\w]*(?:\([^)\s]*\))?)")
_MARKUP_BRACED = re.compile(r"@(?:b|i|tt)\s*\{([^{}]*)\}")
_MARKUP_WORD = re.compile(r"@(?:b|i|tt)\s+")


def clean_text(raw: str) -> str:
    """Normalize a helpdoc text body for display: dedent, drop markup, keep paragraph breaks."""
    text = raw.expandtabs(8)
    text = _REF.sub(lambda m: m.group(1), text)
    text = _MARKUP_BRACED.sub(lambda m: m.group(1), text)
    text = _MARKUP_WORD.sub("", text)
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    first_indent = len(lines[0]) - len(lines[0].lstrip())
    rest = textwrap.dedent("\n".join(lines[1:])) if len(lines) > 1 else ""
    head = lines[0][first_indent:]
    return (head + ("\n" + rest if rest else "")).strip("\n")


def refs_in(raw: str) -> tuple[str, ...]:
    """Variable names referenced as ``@ref name`` in a help text, in order, without duplicates."""
    seen: dict[str, None] = {}
    for m in _REF.finditer(raw):
        seen[m.group(1).split("(", 1)[0]] = None
    return tuple(seen)


def option_values(raw: str) -> tuple[str, ...]:
    """``'a', 'b'`` / ``a`` / ``"x"`` → ('a', 'b') ... (quotes stripped, aliases kept in order)."""
    parts = [p.strip() for p in raw.split(",")]
    return tuple(p.strip("'\"").strip() for p in parts if p.strip("'\" "))


def enum_values(raw: str) -> tuple[str, ...]:
    """The alternatives of an ``a | b | c`` option list."""
    return tuple(v.strip() for v in raw.split("|") if v.strip())


def _csv(raw: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in raw.split(",") if p.strip())


# ====================================================================== interpreter

TEXT_COMMANDS = frozenset(
    {"info", "default", "status", "see", "label", "message", "intro", "toc", "text"}
)
STRUCTURAL_TRANSPARENT = frozenset(
    {"group", "if", "conditional", "optional", "section", "subsection"}
)
CARD_LAYOUT = frozenset({"syntax", "table", "rows", "cols", "line"})
#: Misspellings found in upstream files, mapped to the intended command.
#: INPUT_PW.def 7.5 line ~2820 has "defauls" for tgdiis_step.
COMMAND_TYPOS = {"defauls": "default"}
#: Placeholder words used as content (HUBBARD card: ``line { etc }`` prints ". . .").
PLACEHOLDERS = frozenset({"etc"})
VARIABLE_TYPES = frozenset({"CHARACTER", "INTEGER", "REAL", "LOGICAL", "COMPLEX"})

#: group commands whose documentation applies to every member: (members allowed)
GROUPS = {
    "vargroup": ("var", "dimension", "keyword"),
    "dimensiongroup": ("dimension",),
    "colgroup": ("col", "keyword"),
    "rowgroup": ("row",),
}


@dataclass
class _Context:
    namelist: str | None = None
    card: str | None = None
    condition: str | None = None
    group: str | None = None


@dataclass
class _Builder:
    """Mutable state while interpreting one file."""

    variables: dict[str, str] = field(default_factory=dict)  # Tcl `set` variables
    warnings: list[ParseWarning] = field(default_factory=list)
    namelists: list[tuple[str, list[Variable]]] = field(default_factory=list)
    cards: list[Card] = field(default_factory=list)
    card_items: list[Variable] | None = None  # items of the card being walked
    intro: str = ""
    program: str = ""
    package: str = ""

    def warn(self, message: str, line: int) -> None:
        self.warnings.append(ParseWarning(message, line))

    def text(self, word: Word) -> str:
        """Word text with ``$name`` substitution (bare and quoted words only, as in Tcl)."""
        if not word.braced and word.text.startswith("$"):
            name = word.text[1:]
            if name in self.variables:
                return self.variables[name]
            self.warn(f"undefined variable '${name}'", word.line)
        return word.text


def _options(cmd: Command, b: _Builder) -> tuple[dict[str, str], list[Word]]:
    """Split the words after the command name into ``-option value`` pairs and positionals."""
    opts: dict[str, str] = {}
    positional: list[Word] = []
    words = list(cmd.words[1:])
    k = 0
    while k < len(words):
        w = words[k]
        if not w.braced and w.text.startswith("-") and len(w.text) > 1 and k + 1 < len(words):
            value = words[k + 1]
            opts[w.text[1:]] = b.text(value)
            k += 2
        else:
            positional.append(w)
            k += 1
    return opts, positional


def _body(cmd: Command, b: _Builder, required: bool = True) -> Word | None:
    _, positional = _options(cmd, b)
    if positional and positional[-1].braced:
        return positional[-1]
    if required:
        b.warn(f"'{cmd.name}' without a {{body}}", cmd.line)
    return None


def _children(word: Word, b: _Builder) -> list[Command]:
    return tokenize(word.text, word.line)


def parse_def(text: str, qe_version: str, source_name: str = "", sha256: str = "") -> ProgramSchema:
    """Parse the text of an ``INPUT_*.def`` file into a :class:`ProgramSchema`."""
    b = _Builder()
    top = tokenize(text, 1)
    # INPUT_PW.def (7.5) spells it "&input_description"; helpdoc accepts both.
    roots = [c for c in top if c.name.lstrip("&") == "input_description"]
    if len(roots) != 1:
        raise SchemaError(f"{source_name}: expected exactly one 'input_description' block")
    root = roots[0]
    opts, _ = _options(root, b)
    b.program = opts.get("program", "")
    b.package = opts.get("package", "")
    body = _body(root, b)
    if body is not None:
        _walk(_children(body, b), b, _Context())
    return ProgramSchema(
        program=b.program,
        package=b.package,
        qe_version=qe_version,
        namelists=tuple(Namelist(name, tuple(vs)) for name, vs in b.namelists),
        cards=tuple(b.cards),
        intro=b.intro,
        source={"file": source_name, "sha256": sha256} if source_name else {},
        warnings=tuple(b.warnings),
    )


def parse_def_file(path: Path, qe_version: str) -> ProgramSchema:
    """Parse one vendored ``.def`` file into a :class:`ProgramSchema` (records its sha256)."""
    import hashlib

    data = path.read_bytes()
    return parse_def(
        data.decode("utf-8", errors="replace"),
        qe_version,
        source_name=path.name,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _walk(commands: list[Command], b: _Builder, ctx: _Context) -> None:
    for cmd in commands:
        name = cmd.name
        if name == "set":
            _, pos = _options(cmd, b)
            if len(pos) >= 2:
                b.variables[pos[0].text] = pos[1].text
            else:
                b.warn("malformed 'set'", cmd.line)
        elif name == "intro":
            body = _body(cmd, b)
            if body is not None and ctx.namelist is None and ctx.card is None:
                b.intro = clean_text(body.text)
        elif name in TEXT_COMMANDS:
            continue  # descriptive text outside a variable: not needed in the schema
        elif name == "supercard":  # INPUT_NEB.def: a pair of tags around namelists and cards
            body = _body(cmd, b)
            if body is not None:
                # "eval $card_X" repeats a pw.x card in each image: not a card of this program
                _walk([c for c in _children(body, b) if c.name != "eval"], b, ctx)
        elif name == "namelist":
            _namelist(cmd, b, ctx)
        elif name in ("var", "dimension", "multidimension"):
            _variable(cmd, b, ctx, cmd.words[1].text if len(cmd.words) > 1 else "")
        elif name in GROUPS:
            _vargroup(cmd, b, ctx)
        elif name in STRUCTURAL_TRANSPARENT:
            body = _body(cmd, b)
            if body is not None:
                children = _children(body, b)
                label = next((c for c in children if c.name == "label"), None)
                group = ctx.group
                if name == "group" and label is not None and len(label.words) > 1:
                    group = clean_text(label.words[-1].text)
                _walk(children, b, replace(ctx, group=group))
        elif name == "choose":
            _choose(cmd, b, ctx)
        elif name in ("card", "linecard"):
            _card(cmd, b, ctx)
        elif ctx.card is not None and name in CARD_LAYOUT:
            body = _body(cmd, b)
            if body is not None:
                _walk(_children(body, b), b, ctx)
        elif ctx.card is not None and name in ("col", "row", "keyword", "list"):
            _card_item(cmd, b, ctx)
        elif ctx.card is not None and name == "flag":
            pass  # handled by _card
        elif ctx.card is not None and name in PLACEHOLDERS and len(cmd.words) == 1:
            pass
        else:
            b.warn(f"unknown command '{name}'", cmd.line)


def _namelist(cmd: Command, b: _Builder, ctx: _Context) -> None:
    if len(cmd.words) < 2:
        b.warn("namelist without a name", cmd.line)
        return
    name = cmd.words[1].text.upper().lstrip("&")
    body = _body(cmd, b)
    if body is None:
        return
    b.namelists.append((name, []))
    _walk(_children(body, b), b, _Context(namelist=name))


def _choose(cmd: Command, b: _Builder, ctx: _Context) -> None:
    body = _body(cmd, b)
    if body is None:
        return
    for branch in _children(body, b):
        if branch.name not in ("when", "elsewhen", "otherwise"):
            b.warn(f"unexpected '{branch.name}' inside choose", branch.line)
            continue
        opts, _ = _options(branch, b)
        condition = opts.get("test", "otherwise" if branch.name == "otherwise" else None)
        branch_body = _body(branch, b)
        if branch_body is not None:
            _walk(_children(branch_body, b), b, replace(ctx, condition=condition))


@dataclass
class _VarDoc:
    """Documentation collected from a variable (or vargroup) body."""

    default_text: str | None = None
    literal_default: bool = True  # not "computed", a formula or a choice of cases
    units: str | None = None
    status: str | None = None
    info: list[str] = field(default_factory=list)
    raw_info: list[str] = field(default_factory=list)
    see: tuple[str, ...] = ()
    options: list[Option] = field(default_factory=list)
    options_info: list[str] = field(default_factory=list)
    members: list[tuple[str, str, int]] = field(default_factory=list)  # (command, name, line)
    nested: list[Command] = field(default_factory=list)  # variables misplaced inside this body


_SINGLE_ARG = frozenset({"info", "label", "message", "status", "see", "format"})
#: since QE 7.6: ``default -kind KIND {...}`` and ``units -kind conditional {...}``
_VALUE_KINDS = frozenset({"conditional", "computed", "expr", "ref"})


def _value(cmd: Command, b: _Builder) -> tuple[str, bool]:
    """The text of a ``default`` or ``units`` command, and whether it is a plain value."""
    opts, positional = _options(cmd, b)
    kind = opts.pop("kind", None)
    if len(positional) != 1 or opts or (kind is not None and kind not in _VALUE_KINDS):
        b.warn(f"'{cmd.name}' expects one argument, got {len(cmd.words) - 1}", cmd.line)
        return "", False
    body = positional[0]
    if kind is None:
        return clean_text(body.text), True
    if kind == "computed":
        text = clean_text(body.text)
        return ("computed by the program" if text == "internal" else text), False
    if kind != "conditional":
        return clean_text(body.text), False
    parts: list[str] = []
    for case in _children(body, b):
        case_opts, value = _options(case, b)
        if case.name != "case" or len(value) != 1:
            b.warn(f"unexpected '{case.name}' in {cmd.name}", case.line)
            continue
        text = " ".join(clean_text(value[0].text).split())
        test = " ".join(clean_text(case_opts.get("test", "")).split())
        parts.append(f"{text} if {test}" if test else f"otherwise {text}" if parts else text)
    return "; ".join(parts), False


def _collect_doc(body: Word, b: _Builder, members: tuple[str, ...] = ()) -> _VarDoc:
    doc = _VarDoc()
    _collect_into(doc, _children(body, b), b, members)
    return doc


def _collect_into(
    doc: _VarDoc, commands: list[Command], b: _Builder, members: tuple[str, ...]
) -> None:
    for c in commands:
        text_word = c.words[-1] if len(c.words) > 1 else None
        name = COMMAND_TYPOS.get(c.name, c.name)
        if name in _SINGLE_ARG and len(c.words) != 2:
            b.warn(f"'{c.name}' expects one argument, got {len(c.words) - 1}", c.line)
            continue
        if name in ("info", "label", "message") and text_word is not None:
            doc.info.append(clean_text(text_word.text))
            doc.raw_info.append(text_word.text)
        elif name == "default" and text_word is not None:
            doc.default_text, doc.literal_default = _value(c, b)
        elif name == "units" and text_word is not None:
            doc.units = _value(c, b)[0]
        elif name == "dimensionality":
            continue  # "energy", "length": the units say it, and more
        elif name == "status" and text_word is not None:
            doc.status = clean_text(text_word.text)
        elif name == "see" and text_word is not None:
            doc.see = _csv(clean_text(text_word.text).replace("\n", ","))
        elif name == "format" and text_word is not None:
            doc.info.append("Format: " + " ".join(clean_text(text_word.text).split()))
        elif name == "options":
            _collect_options(c, b, doc)
        elif name in members:
            if len(c.words) > 1:
                doc.members.append((name, c.words[1].text, c.line))
        elif name == "conditional" and members and text_word is not None and text_word.braced:
            # optional trailing members of a group (CONSTRAINTS: constr(3), constr(4))
            _collect_into(doc, _children(text_word, b), b, members)
        elif name in ("var", "dimension", "multidimension") and not members:
            # Upstream defect (e.g. INPUT_PW.def 7.5: bfgs_ndim lacks its closing brace, so
            # tgdiis_step is nested inside it). Recover it as a sibling and record a warning.
            b.warn(f"'{name}' nested inside another variable's body; treated as a sibling", c.line)
            doc.nested.append(c)
        else:
            b.warn(f"unexpected '{c.name}' in variable documentation", c.line)


def _collect_options(cmd: Command, b: _Builder, doc: _VarDoc) -> None:
    body = _body(cmd, b)
    if body is None:
        return
    for c in _children(body, b):
        if c.name == "info" and len(c.words) > 1:
            doc.options_info.append(clean_text(c.words[-1].text))
            doc.raw_info.append(c.words[-1].text)
        elif c.name == "opt":
            opts, pos = _options(c, b)
            values = option_values(opts.get("val", ""))
            values += tuple(v for v in option_values(opts.get("alias", "")) if v not in values)
            for unknown in sorted(set(opts) - {"val", "alias"}):
                b.warn(f"unexpected '-{unknown}' of 'opt'", c.line)
            text = pos[-1].text if pos and pos[-1].braced else ""
            doc.raw_info.append(text)
            if values:
                doc.options.append(Option(values, clean_text(text)))
            else:
                b.warn("'opt' without -val", c.line)
        else:
            b.warn(f"unexpected '{c.name}' in options", c.line)


def _make_variable(
    name: str,
    type_: str,
    kind: VariableKind,
    doc: _VarDoc,
    ctx: _Context,
    opts: dict[str, str],
) -> Variable:
    default_text = doc.default_text
    return Variable(
        name=name,
        type=type_.upper() if type_ else "",
        kind=kind,
        namelist=ctx.namelist,
        card=ctx.card,
        default=(
            parse_default(default_text, type_) if default_text and doc.literal_default else None
        ),
        default_text=default_text,
        units=doc.units,
        status=doc.status,
        info="\n\n".join(t for t in doc.info if t),
        options=tuple(doc.options),
        options_info="\n\n".join(t for t in doc.options_info if t),
        see=doc.see,
        refs=tuple(
            dict.fromkeys(
                r for raw in doc.raw_info for r in refs_in(raw) if r.lower() != name.lower()
            )
        ),
        start=_csv(opts.get("start", "")),
        end=_csv(opts.get("end", "")),
        indexes=_csv(opts.get("indexes", "")),
        condition=ctx.condition,
        group=ctx.group,
    )


def _store(var: Variable, b: _Builder, ctx: _Context, line: int) -> None:
    if ctx.namelist is not None:
        _, variables = b.namelists[-1]
        if any(v.name.lower() == var.name.lower() for v in variables):
            # Documented twice (e.g. in two choose branches): keep the first.
            return
        variables.append(var)
    elif ctx.card is not None and b.card_items is not None:
        if not any(v.name == var.name for v in b.card_items):  # same field in several branches
            b.card_items.append(var)
    else:
        b.warn(f"variable '{var.name}' outside a namelist or card", line)


_KINDS: dict[str, VariableKind] = {
    "var": "scalar",
    "dimension": "array",
    "multidimension": "multiarray",
}


def _variable(cmd: Command, b: _Builder, ctx: _Context, name: str) -> None:
    if not name:
        b.warn(f"'{cmd.name}' without a name", cmd.line)
        return
    opts, positional = _options(cmd, b)
    kind = _KINDS[cmd.name]
    if ctx.card is not None and kind == "scalar":
        kind = "card-item"
    type_ = opts.get("type", "")
    if not type_:  # tolerate "var name LOGICAL {...}" (missing -type, INPUT_PW.def 7.5)
        type_ = next((w.text for w in positional[1:] if w.text.upper() in VARIABLE_TYPES), "")
    body = _body(cmd, b, required=False)
    doc = _collect_doc(body, b) if body is not None else _VarDoc()
    var = _make_variable(name, type_, kind, doc, ctx, opts)
    _store(var, b, ctx, cmd.line)
    if doc.nested:
        _walk(doc.nested, b, ctx)


def _vargroup(cmd: Command, b: _Builder, ctx: _Context) -> None:
    opts, _ = _options(cmd, b)
    body = _body(cmd, b)
    if body is None:
        return
    doc = _collect_doc(body, b, GROUPS[cmd.name])
    if not doc.members:
        b.warn(f"'{cmd.name}' without members", cmd.line)
    for member_cmd, member, line in doc.members:
        kind: VariableKind = "array" if member_cmd == "dimension" else "scalar"
        if ctx.card is not None:
            kind = "card-item"
        _store(_make_variable(member, opts.get("type", ""), kind, doc, ctx, opts), b, ctx, line)


def _card_item(cmd: Command, b: _Builder, ctx: _Context) -> None:
    if len(cmd.words) < 2:
        b.warn(f"'{cmd.name}' without a name", cmd.line)
        return
    opts, _ = _options(cmd, b)
    body = _body(cmd, b, required=False)
    doc = _collect_doc(body, b) if body is not None else _VarDoc()
    type_ = opts.get("type", "KEYWORD" if cmd.name == "keyword" else "")
    var = _make_variable(cmd.words[1].text, type_, "card-item", doc, ctx, opts)
    _store(var, b, ctx, cmd.line)


def _card(cmd: Command, b: _Builder, ctx: _Context) -> None:
    opts, positional = _options(cmd, b)
    if cmd.name == "linecard":
        name, nameless = "", True
    else:
        named = [w for w in positional if not w.braced]
        name = named[0].text if named else ""
        nameless = opts.get("nameless", "0") not in ("0", "") or not name
    body = _body(cmd, b)
    if body is None:
        return
    card_ctx = _Context(card=name or "<line>", condition=ctx.condition)
    flags: list[Flag] = []
    info: list[str] = []
    rest: list[Command] = []
    for c in _children(body, b):
        if c.name == "set":
            _walk([c], b, card_ctx)
        elif c.name == "flag":
            flags.append(_flag(c, b))
        elif c.name in ("info", "label", "message") and len(c.words) > 1:
            info.append(clean_text(c.words[-1].text))
        else:
            rest.append(c)
    outer, b.card_items = b.card_items, []
    _walk(rest, b, card_ctx)
    items, b.card_items = tuple(b.card_items), outer
    b.cards.append(Card(name, nameless, tuple(flags), "\n\n".join(info), items))


def _flag(cmd: Command, b: _Builder) -> Flag:
    opts, positional = _options(cmd, b)
    name = next((w.text for w in positional if not w.braced), "")
    body = _body(cmd, b)
    values: tuple[str, ...] = ()
    default_text = None
    doc = _VarDoc()
    if body is not None:
        for c in _children(body, b):
            if c.name == "enum" and len(c.words) > 1:
                values = enum_values(b.text(c.words[-1]))
            elif c.name == "default" and len(c.words) > 1:
                default_text = clean_text(c.words[-1].text)
            elif c.name == "options":
                _collect_options(c, b, doc)
            elif c.name in ("info", "label"):
                continue
            else:
                b.warn(f"unexpected '{c.name}' in flag", c.line)
    return Flag(name, opts.get("use"), values, default_text, tuple(doc.options))
