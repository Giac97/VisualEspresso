# Installation

## Linux

The installer is one file. It contains PWGui, Quantum ESPRESSO, EPW, Wannier90, Yambo, Bader, BoltzTraP2 and
Environ. You need no administrator rights and no internet connection to install it, and about 5 GB of
free disk space.

1. Download `PWGui-…-Linux-x86_64.sh`.
2. Open a terminal in the folder with the file, and type (with the name of your file):

   ```bash
   bash PWGui-0.1.0-Linux-x86_64.sh
   ```

3. Answer the questions. The suggested folder is good for most people.

PWGui is now in your applications menu. It finds the programs that came with it by itself. Start with
the tutorial: [Silicon band structure](silicon-band-structure.md).

To use your own Quantum ESPRESSO instead, set its directory: [Codes and settings](codes-and-settings.md).

### Remove PWGui

Run `uninstall.sh` in the folder where you installed PWGui. Your projects and settings stay.

## From source

This is for developers, and for computers without an installer. You need the PWGui source code and *conda*
(or *mamba*), a program that installs scientific software. In a terminal, in the directory with the source
code:

```bash
conda env create -f environment.yml
conda activate pwgui
pip install -e ".[gui,builders,phonons]"
pwgui-gui
```

The last line starts PWGui. Next time, only `conda activate pwgui` and `pwgui-gui` are needed.

This does not install Quantum ESPRESSO. On most computers this works:

```bash
conda create -n qe -c conda-forge qe
```

Then tell PWGui where it is: [Codes and settings](codes-and-settings.md). Without Quantum ESPRESSO you can
still build structures and write input files for another computer.

## Limits

- The installer is for Linux on Intel and AMD processors. There is none for macOS yet, and Windows is not
  supported.
- The 3D view needs a graphics driver with OpenGL. Without it, everything else still works.
