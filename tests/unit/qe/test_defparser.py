# SPDX-License-Identifier: GPL-3.0-or-later
"""Parser for QE helpdoc .def files: tokenizer, constructs, and the vendored QE 7.5 files."""

from pathlib import Path

import pytest

from pwgui.core.qe.schema.defparser import clean_text, parse_def, parse_def_file, tokenize
from pwgui.errors import SchemaError

DEFS = Path(__file__).parents[3] / "src" / "pwgui" / "core" / "qe" / "schema" / "defs"


def wrap(body: str) -> str:
    return (
        "input_description -distribution {Quantum ESPRESSO} -package PWscf -program pw.x {\n"
        + body
        + "\n}\n"
    )


# ------------------------------------------------------------------ tokenizer
def test_tokenize_words_braces_quotes_lines() -> None:
    cmds = tokenize(
        '# comment\nvar a -type REAL {\n  info { x {nested} }\n}\nsee "q\\"x"; toc {}\n'
    )
    assert [c.name for c in cmds] == ["var", "see", "toc"]
    var = cmds[0]
    assert [w.text for w in var.words[:4]] == ["var", "a", "-type", "REAL"]
    assert var.words[-1].braced
    assert "{nested}" in var.words[-1].text
    assert cmds[1].words[1].text == 'q"x'
    assert cmds[1].line == 5
    assert cmds[2].line == 5


def test_tokenize_escaped_space_joins_word() -> None:
    (cmd,) = tokenize("dimension x -end 2*lmax+1,nspin\\ or\\ npol,ntyp {}")
    assert cmd.words[3].text == "2*lmax+1,nspin or npol,ntyp"


def test_tokenize_line_continuation() -> None:
    (cmd,) = tokenize("var a \\\n  -type INTEGER")
    assert [w.text for w in cmd.words] == ["var", "a", "-type", "INTEGER"]


def test_tokenize_unbalanced_brace() -> None:
    with pytest.raises(SchemaError, match="line 2"):
        tokenize("toc {}\nvar a {\n")


def test_clean_text_markup() -> None:
    assert clean_text("\n   See @ref ecutwfc and @b {bold} @i word\n     indented\n") == (
        "See ecutwfc and bold word\nindented"
    )


# ------------------------------------------------------------------ constructs
def test_parse_variables_arrays_groups() -> None:
    schema = parse_def(
        wrap("""
        namelist &SYSTEM {
            var ecutwfc -type REAL { status { REQUIRED }; info { Cutoff, see @ref ecutrho } }
            var ecutrho -type REAL { default { 4 * @ref ecutwfc } }
            var nosym -type LOGICAL { default { .false. } }
            var smearing -type CHARACTER {
                default { 'gaussian' }
                options {
                    info { Available: }
                    opt -val {'gaussian', 'gauss'} { plain }
                    opt -val {'marzari-vanderbilt', 'cold', 'm-v', 'mv'} { cold smearing }
                }
            }
            dimension starting_magnetization -start 1 -end ntyp -type REAL { default { 0 } }
            multidimension starting_ns -start 1,1,1 -end 2*lmax+1,nspin\\ or\\ npol,ntyp \\
                -indexes i,ispin,ityp -type REAL { }
            vargroup -type INTEGER { var nr1; var nr2; var nr3; info { FFT grid } }
            group { label { Optional: }; var conv_thr -type REAL { default { 1.D-6 } } }
            choose { when -test "calculation == 'md'" { var dt -type REAL { default { 20.D0 } } } }
        }
        """),
        "7.5",
    )
    assert schema.warnings == ()
    assert schema.program == "pw.x"
    assert schema.package == "PWscf"
    (system,) = schema.namelists
    assert system.name == "SYSTEM"
    ecut = schema.find("ECUTWFC")
    assert ecut is not None
    assert ecut.status == "REQUIRED"
    assert ecut.refs == ("ecutrho",)
    rho = schema.find("ecutrho")
    assert rho is not None
    assert rho.default is None
    assert rho.default_text == "4 * ecutwfc"
    assert schema.find("nosym").default is False  # type: ignore[union-attr]
    smearing = schema.find("smearing")
    assert smearing is not None
    assert smearing.default == "gaussian"
    assert smearing.options[1].values == ("marzari-vanderbilt", "cold", "m-v", "mv")
    assert smearing.options_info == "Available:"
    assert smearing.canonical("COLD") == "marzari-vanderbilt"
    mag = schema.find("starting_magnetization(2)")
    assert mag is not None
    assert mag.kind == "array"
    assert mag.end == ("ntyp",)
    assert mag.default == 0.0
    ns = schema.find("starting_ns")
    assert ns is not None
    assert ns.kind == "multiarray"
    assert ns.end == ("2*lmax+1", "nspin or npol", "ntyp")
    assert ns.indexes == ("i", "ispin", "ityp")
    assert [schema.find(n).info for n in ("nr1", "nr3")] == ["FFT grid"] * 2  # type: ignore[union-attr]
    conv = schema.find("conv_thr")
    assert conv is not None
    assert conv.default == 1e-6
    assert conv.group == "Optional:"
    dt = schema.find("dt")
    assert dt is not None
    assert dt.condition == "calculation == 'md'"
    assert dt.default == 20.0


def test_parse_card_flags_items_and_set_variables() -> None:
    schema = parse_def(
        wrap("""
        card HUBBARD {
            set Hflags { atomic | ortho-atomic }
            flag hubbard_type -use optional {
                enum $Hflags
                default { atomic }
                options { opt -val atomic { plain }; opt -val ortho-atomic { Lowdin } }
            }
            choose {
                when -test "DFT+U" {
                    syntax -flag $Hflags {
                        line { keyword U; var label -type CHARACTER { info { kind-manifold } } }
                        line { etc }
                        table t {
                            rows -start 1 -end n {
                                colgroup -type REAL { info { x }; col a; conditional { col b } }
                            }
                        }
                    }
                }
            }
        }
        linecard { list xq -type REAL { format { xq(1) xq(2) xq(3) } } }
        """),
        "7.5",
    )
    assert schema.warnings == ()
    hub = schema.card("hubbard")
    assert hub is not None
    (flag,) = hub.flags
    assert flag.values == ("atomic", "ortho-atomic")
    assert flag.use == "optional"
    assert [o.values[0] for o in flag.options] == ["atomic", "ortho-atomic"]
    assert [i.name for i in hub.items] == ["U", "label", "a", "b"]
    assert {i.kind for i in hub.items} == {"card-item"}
    assert hub.items[2].type == "REAL"
    assert hub.items[3].info == "x"
    line = schema.cards[1]
    assert line.nameless
    assert line.items[0].info == "Format: xq(1) xq(2) xq(3)"


def test_unknown_command_is_a_warning() -> None:
    schema = parse_def(
        wrap(
            "namelist &X {\n frobnicate { }; var a -type REAL { wat { } }; var b { info {x} {y} } }"
        ),
        "7.5",
    )
    assert [w.message for w in schema.warnings] == [
        "unknown command 'frobnicate'",
        "unexpected 'wat' in variable documentation",
        "'info' expects one argument, got 2",
    ]
    assert schema.warnings[0].line == 3


def test_requires_one_input_description() -> None:
    with pytest.raises(SchemaError, match="input_description"):
        parse_def("namelist &X {}", "7.5")


# ------------------------------------------------------------------ vendored QE 7.5
#: Defects in upstream files that the parser recovers from. Pinned so new ones are noticed.
KNOWN_UPSTREAM_WARNINGS = {
    ("7.5", "INPUT_PW.def"): [
        "line 2819: 'var' nested inside another variable's body; treated as a sibling"
    ],
}


@pytest.mark.parametrize(
    "def_path", sorted(DEFS.glob("qe-*/INPUT_*.def")), ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_vendored_defs_parse_without_new_warnings(def_path: Path) -> None:
    version = def_path.parent.name.removeprefix("qe-")
    schema = parse_def_file(def_path, version)
    assert [str(w) for w in schema.warnings] == KNOWN_UPSTREAM_WARNINGS.get(
        (version, def_path.name), []
    )
    assert schema.source["sha256"]
    assert len(schema.source["sha256"]) == 64


# ------------------------------------------------------------------ constructs new in QE 7.6
NEW = """
input_description -program pw.x {
  namelist CONTROL {
    var nstep -type INTEGER {
      default -kind conditional {
        case -test {@ref calculation=='scf'} { 1 }
        case { 50 }
      }
    }
    var ecutrho -type REAL {
      dimensionality { energy }
      units { Ry }
      default -kind expr { 4 * @ref ecutwfc }
    }
    var amass -type REAL { default -kind computed { internal } }
    var tau -type REAL {
      units -kind conditional {
        case -test {unit=='bohr'} { bohr }
        case { alat }
      }
      default { 0.5 }
    }
    var smearing -type CHARACTER {
      options { opt -val 'fermi-dirac' -alias {'f-d', 'fd'} { Fermi } }
    }
    %s
  }
}
"""


def test_defaults_units_and_aliases_of_qe_7_6() -> None:
    schema = parse_def(NEW % "", "7.6")
    assert schema.warnings == ()
    found = {v.name: v for v in schema.namelist("CONTROL").variables}
    assert found["nstep"].default is None  # no single value
    assert found["nstep"].default_text == "1 if calculation=='scf'; otherwise 50"
    assert (found["ecutrho"].default, found["ecutrho"].units) == (None, "Ry")
    assert found["ecutrho"].default_text == "4 * ecutwfc"
    assert found["amass"].default_text == "computed by the program"
    assert (found["tau"].default, found["tau"].units) == (
        0.5,
        "bohr if unit=='bohr'; otherwise alat",
    )
    assert found["smearing"].allowed_values == ("fermi-dirac", "f-d", "fd")
    assert found["smearing"].canonical("FD") == "fermi-dirac"
    assert type(schema).from_json(schema.to_json()) == schema


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ("default -kind magic { 1 }", "'default' expects one argument"),
        ("default -kind conditional { when { 1 } }", "unexpected 'when' in default"),
        ("options { opt -val 1 -since 7.6 { x } }", "unexpected '-since' of 'opt'"),
    ],
)
def test_unknown_forms_of_them_are_noticed(body, text) -> None:
    schema = parse_def(NEW % f"var x -type INTEGER {{ {body} }}", "7.6")
    assert [text in str(w) for w in schema.warnings] == [True]
