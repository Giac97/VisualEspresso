# SPDX-License-Identifier: GPL-3.0-or-later
"""Band structures, gaps, planar averages and the work function (M2 WP5), pinned against the
real QE 7.5 outputs in ``tests/data/qe/post/`` (``tools/make_post_fixtures.py``)."""

import json
from dataclasses import replace

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.electronic import (
    AnalysisError,
    BandStructure,
    Drop,
    band_edges,
    layer_heights,
    layer_period,
    macroscopic_average,
    planar_average,
    read_bands,
    vacuum_axis,
    work_function,
)
from pwgui.core.qe.kpath import KPath, kpath
from pwgui.core.qe.post_out import VolumeData, read_cube
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import read_drop, read_fermi

XML = "out/pwgui.save/data-file-schema.xml"


def bands_of(steps) -> BandStructure:
    path = KPath.from_dict(json.loads((steps / "bands" / "kpath.json").read_text()))
    return read_bands(steps / "bands" / XML, path)


# ------------------------------------------------------------------------------------ bands
def test_silicon_bands_on_the_path(post_run) -> None:
    bands = bands_of(post_run("si"))
    assert (bands.nspin, bands.nk, bands.nbands) == (1, 67, 12)
    assert bands.nelec == 8
    assert bands.fermi_ev == pytest.approx(6.22796, abs=1e-4)  # the highest occupied level
    assert [label for _, label in bands.ticks][:4] == ["Γ", "X", "W", "K"]
    assert bands.distances[0] == 0
    assert np.all(np.diff(bands.distances) >= 0)
    assert bands.label_at(0) == "Γ"
    assert bands.label_at(1) is None
    # Γ is at the origin; X = (0.5, 0, 0.5) in crystal coordinates is 2π/a·(0, 0, 1)·… away
    assert np.linalg.norm(bands.kpoints[0]) == pytest.approx(0)
    assert np.linalg.norm(bands.kpoints[10]) == pytest.approx(2 * np.pi / 5.431, abs=1e-4)


def test_silicon_has_an_indirect_gap(post_run) -> None:
    bands = bands_of(post_run("si"))
    edges = band_edges(bands)
    assert not edges.metal
    assert not edges.direct
    assert edges.gap_ev == pytest.approx(0.5743, abs=1e-4)  # PBE, about 0.6 eV
    assert edges.vbm_ev == pytest.approx(6.2291, abs=1e-4)
    assert bands.label_at(edges.vbm_k) == "Γ"
    # the conduction band minimum lies on Γ–X, about 85 % of the way to X (8 of 10 points)
    x = next(d for d, label in bands.ticks if label == "X")
    assert bands.distances[edges.cbm_k] / x == pytest.approx(0.8)
    assert edges.direct_gap_ev == pytest.approx(2.5526, abs=1e-4)


def test_iron_bands_are_metallic_in_both_spins(post_run) -> None:
    bands = bands_of(post_run("fe"))
    assert (bands.nspin, bands.nk, bands.nbands) == (2, 67, 16)
    assert bands.fermi_ev == pytest.approx(18.8221, abs=1e-4)  # pw.out: 18.8221 ev
    edges = band_edges(bands)
    assert edges.metal
    assert edges.gap_ev == 0
    assert edges.vbm_ev is None


def test_bands_must_match_their_path(post_run) -> None:
    steps = post_run("si")
    other = kpath(Structure.from_ase(bulk("Si", "diamond", a=5.431)), density=4.0)
    with pytest.raises(AnalysisError, match=r"not the .* points of the band path"):
        read_bands(steps / "bands" / XML, other)
    plain = read_bands(steps / "bands" / XML)  # without a path: distances from the k-points
    assert plain.ticks == ()
    along = bands_of(steps).distances
    np.testing.assert_allclose(plain.distances[:62], along[:62], atol=1e-4)
    assert plain.distances[62] - along[62] > 0.5  # but they jump across the K|U break


def test_bands_need_a_finished_run(tmp_path) -> None:
    (tmp_path / "x.xml").write_text("<qes:espresso xmlns:qes='x'><output/></qes:espresso>")
    with pytest.raises(AnalysisError, match="no <band_structure>"):
        read_bands(tmp_path / "x.xml")
    with pytest.raises(AnalysisError, match="cannot read"):
        read_bands(tmp_path / "missing.xml")


def synthetic(energies, nelec=4.0, fermi=None, noncollinear=False) -> BandStructure:
    e = np.asarray(energies, float)
    nk = e.shape[1]
    return BandStructure(
        energies_ev=e,
        kpoints=np.zeros((nk, 3)),
        distances=np.arange(nk, dtype=float),
        ticks=(),
        fermi_ev=fermi,
        nelec=nelec,
        noncollinear=noncollinear,
    )


def test_direct_gap_by_electron_count() -> None:
    # 4 electrons fill 2 bands; both edges at k = 1
    edges = band_edges(synthetic([[[-3, 0, 2], [-3, 1, 1.5], [-3, 0.5, 3]]]))
    assert not edges.metal
    assert edges.direct
    assert (edges.vbm_k, edges.cbm_k) == (1, 1)
    assert edges.gap_ev == pytest.approx(0.5)
    assert edges.direct_gap_ev == pytest.approx(0.5)


def test_metal_by_electron_count() -> None:
    assert band_edges(synthetic([[[-3, 0, 2]]], nelec=3)).metal  # a half-filled band
    assert band_edges(synthetic([[[-3, 1, 2], [-3, 0, 0.5]]])).metal  # overlapping bands
    assert band_edges(synthetic([[[-3, 0]]], nelec=4)).metal  # no empty band computed
    # with spin-orbit coupling each band holds one electron: 3 electrons fill 3 bands
    assert not band_edges(synthetic([[[-3, -2, 0, 2]]], nelec=3, noncollinear=True)).metal


def test_spin_polarized_gap_between_channels() -> None:
    up = [[-2, 0.0, 3.0], [-2, -0.2, 2.5]]
    down = [[-1, 0.3, 1.0], [-1, 0.2, 1.2]]
    edges = band_edges(synthetic([up, down], fermi=0.5))
    assert not edges.metal
    assert (edges.vbm_spin, edges.vbm_k, edges.vbm_ev) == (1, 0, 0.3)
    assert (edges.cbm_spin, edges.cbm_k, edges.cbm_ev) == (1, 0, 1.0)
    assert edges.direct
    assert edges.gap_ev == pytest.approx(0.7)
    # a band crossing the Fermi energy in one channel makes a (half-)metal
    assert band_edges(synthetic([up, down], fermi=1.1)).metal
    with pytest.raises(AnalysisError, match="Fermi energy"):
        band_edges(synthetic([up, down]))


# ------------------------------------------------------------------------- work function
def slab_potential(post_run) -> tuple[VolumeData, float]:
    steps = post_run("si-slab")
    fermi = read_fermi(steps / "scf" / XML)
    assert fermi is not None
    return read_cube(steps / "potential" / "pwgui.plot11.cube", "potential"), fermi


def test_work_function_of_a_silicon_111_slab(post_run) -> None:
    potential, fermi = slab_potential(post_run)
    assert fermi == pytest.approx(-1.5275, abs=1e-4)  # pw.out: the Fermi energy is -1.5275 ev
    wf = work_function(potential, fermi)
    assert wf.axis == 2
    assert wf.work_function_ev == pytest.approx(5.2829, abs=1e-3)
    assert wf.vacuum_level_ev == pytest.approx(3.7554, abs=1e-3)
    assert wf.spread_ev < 0.01  # a flat plateau: enough vacuum
    assert wf.period_ang == pytest.approx(5.431 / np.sqrt(3), abs=1e-3)  # Si(111) bilayers
    assert wf.z.shape == wf.planar.shape == (96,)
    lo, hi = wf.vacuum_region
    # the middle half of the 14 Å vacuum (7 Å on each side), across the cell's top
    assert lo == pytest.approx(19.4873 - 3.5, abs=1e-3)
    assert hi - lo == pytest.approx(0.5 * 14.0, abs=1e-3)
    # the macroscopic average smooths the bulk-like oscillations of the planar one
    assert wf.macroscopic is not None
    inside = (wf.z > 8.5) & (wf.z < 11.0)
    assert np.ptp(wf.macroscopic[inside]) < np.ptp(wf.planar[inside]) / 3
    # an explicit axis gives the same answer; the in-plane axes have no vacuum
    assert work_function(potential, fermi, axis=2).work_function_ev == wf.work_function_ev
    assert vacuum_axis(potential) == 2


def test_two_sided_work_function_of_pt_111_with_oxygen(post_run) -> None:
    """Pt(111), 3 layers, O in the fcc hollow on top, with pw.x's dipole correction (M3 WP5)."""
    steps = post_run("pt-o-slab")
    xml = steps / "scf" / XML
    fermi = read_fermi(xml)
    assert fermi == pytest.approx(3.4107, abs=1e-4)  # pw.out: the Fermi energy is 3.4107 ev
    drop = read_drop(xml)
    assert drop == Drop(axis=2, start=0.9824, width=0.1)  # pw.in: edir 3, emaxpos, eopreg
    potential = read_cube(steps / "potential" / "pwgui.plot11.cube", "potential")
    wf = work_function(potential, fermi, drop=drop)
    top, bottom = wf.sides
    assert (top.name, bottom.name) == ("top", "bottom")
    # O raises the work function of its side (the §0 run at 322 Ry: 6.087 and 5.790 eV)
    assert top.work_function_ev == pytest.approx(6.0734, abs=1e-3)
    assert bottom.work_function_ev == pytest.approx(5.7692, abs=1e-3)
    assert top.spread_ev < 0.01
    assert bottom.spread_ev < 0.05
    assert wf.work_function_ev == top.work_function_ev
    assert wf.vacuum_region == top.region
    length = 18.5841611374
    lo, hi = wf.drop_region
    assert lo == pytest.approx(0.9824 * length, abs=1e-3)
    assert hi - lo == pytest.approx(0.1 * length, abs=1e-3)
    # each side's window lies in its own vacuum, between the surface and the drop
    o_height, bottom_pt = 0.6882101097 * length, 0.3766648356 * length
    assert o_height < top.region[0] < top.region[1] < lo
    assert hi - length < bottom.region[0] % length < bottom.region[1] % length < bottom_pt
    # without the split, one value right for neither side
    plain = work_function(potential, fermi)
    assert bottom.work_function_ev + 0.1 < plain.work_function_ev < top.work_function_ev - 0.1
    assert plain.sides == ()


def test_the_drop_must_be_in_the_vacuum(post_run) -> None:
    steps = post_run("pt-o-slab")
    fermi = read_fermi(steps / "scf" / XML)
    potential = read_cube(steps / "potential" / "pwgui.plot11.cube", "potential")
    with pytest.raises(AnalysisError, match="does not fall in the vacuum"):
        work_function(potential, fermi, drop=Drop(2, 0.45, 0.1))  # in the slab
    with pytest.raises(AnalysisError, match="along cell vector 1"):
        work_function(potential, fermi, axis=2, drop=Drop(0, 0.5, 0.1))


def test_no_drop_without_a_dipole_correction(post_run) -> None:
    assert read_drop(post_run("si-slab") / "scf" / XML) is None


def test_work_function_needs_the_potential(post_run) -> None:
    potential, fermi = slab_potential(post_run)
    with pytest.raises(AnalysisError, match="plot_num = 11"):
        work_function(replace(potential, quantity="density"), fermi)


def test_work_function_needs_sampled_vacuum(post_run) -> None:
    potential, fermi = slab_potential(post_run)
    coarse = replace(potential, values=potential.values[:, :, ::24])  # 4 planes along z
    with pytest.raises(AnalysisError, match="narrower than the grid"):
        work_function(coarse, fermi)


def test_layers_and_their_period() -> None:
    heights = np.array([1.0, 1.1, 2.0, 4.0, 4.1, 5.0])  # two bilayers, period 3
    vol = VolumeData(
        values=np.zeros((1, 1, 10)),
        cell=np.diag([3.0, 3.0, 20.0]),
        origin=np.zeros(3),
        numbers=np.ones(6, dtype=np.int64),
        positions=np.column_stack([np.zeros(6), np.zeros(6), heights]),
    )
    layers = layer_heights(vol, 2)
    np.testing.assert_allclose(layers, [1.05, 2.0, 4.05, 5.0])
    assert layer_period(layers, (5.0, 21.05), 20.0) == pytest.approx(3.0)
    assert layer_period(np.array([4.0]), (4.0, 24.0), 20.0) is None
    # a layer split by the cell boundary is one layer
    wrapped = replace(vol, positions=np.array([[0, 0, 0.05], [0, 0, 19.95], [0, 0, 10.0]]))
    np.testing.assert_allclose(sorted(layer_heights(wrapped, 2)), [0.0, 10.0], atol=1e-9)


def test_planar_and_macroscopic_averages() -> None:
    z = np.arange(40) * 0.25
    profile = np.sin(2 * np.pi * z / 2.5) + 1.0  # period 2.5 Å
    values = np.broadcast_to(profile, (2, 3, 40)).copy()
    vol = VolumeData(
        values=values,
        cell=np.diag([1.0, 1.0, 10.0]),
        origin=np.zeros(3),
        numbers=np.zeros(0, dtype=np.int64),
        positions=np.zeros((0, 3)),
    )
    heights, planar = planar_average(vol, 2)
    np.testing.assert_allclose(heights, z)
    np.testing.assert_allclose(planar, profile)
    np.testing.assert_allclose(macroscopic_average(planar, 0.25, 2.5), 1.0, atol=1e-12)
    with pytest.raises(AnalysisError, match="Axis 3"):
        planar_average(vol, 3)
    with pytest.raises(AnalysisError, match="no atoms"):
        layer_heights(vol, 2)
