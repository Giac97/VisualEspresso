# Installation

Installers for Linux and macOS are in preparation. They will contain PWGui and the programs it runs.
Until then you install PWGui from its source code. This needs a terminal; if you have never used one,
ask a colleague for help with this page. Everything after it works with the mouse.

## From source

You need the PWGui source code and *conda* (or *mamba*), a program that installs scientific software.
In a terminal, in the directory with the source code:

```bash
conda env create -f environment.yml
conda activate pwgui
pip install -e ".[gui,builders]"
pwgui-gui
```

The last line starts PWGui. Next time, only `conda activate pwgui` and `pwgui-gui` are needed.

## Quantum ESPRESSO

PWGui does not contain Quantum ESPRESSO yet, so install it separately. On most computers this works:

```bash
conda create -n qe -c conda-forge qe
```

Then tell PWGui where it is: [Codes and settings](codes-and-settings.md).

You can use PWGui without Quantum ESPRESSO to build structures and to write input files for another
computer.

## Limits

- Linux is tested. macOS is not tested yet, and Windows is not supported.
- The 3D view needs a graphics driver with OpenGL. Without it, everything else still works.
