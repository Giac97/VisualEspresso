# Codes and settings

PWGui is the window; other programs do the calculations. This page says how PWGui finds them. All settings
are in **Edit → Preferences…**.

## Quantum ESPRESSO

Go to **Quantum ESPRESSO**.
- **Executables directory**: the directory that contains `pw.x`. If you installed Quantum ESPRESSO with
  conda, it is `envs/qe/bin` in the directory of conda. Leave it empty if the terminal finds `pw.x`.
- **MPI launcher (mpirun)**: the program that starts a run on several cores. Use the `mpirun` that belongs to
  the same installation: it is usually in the same directory as `pw.x`. If you leave it empty, every run
  uses one core.
- **Default MPI processes**: how many cores a run uses. Do not use more than your computer has.
- **Parallel jobs**: how many runs work at the same time.

Press **Check**. It must show the version of `pw.x`.

## Pseudopotentials

Every element needs a pseudopotential file. The easy way is **Tools → Pseudopotential Library…**, tab
**Families**: select a family, press **Download Files…**, and PWGui adds it to its library.

| Family | Use it for |
|---|---|
| **SSSP Efficiency 1.3.0 (PBE)** | most calculations |
| **SSSP Precision 1.3.0 (PBE)** | higher accuracy, slower |
| **PseudoDojo NC SR 0.4 standard (PBE)** | properties that need norm-conserving files |

If you have files already, add their directory in **Edit → Preferences…**, **Pseudopotentials**. PWGui reads
files in the UPF format.

Please cite the family that you use. The library shows the reference.

## Other programs

**Codes** lists every program that PWGui can use: Wannier90, Yambo, Bader, BoltzTraP2 and Environ. Select one to
see its web page and how to install it. If PWGui does not find it, enter its directory. **Check Versions**
starts each program once and reads its version.

You need these programs only for the [properties](properties.md) that use them.

## Appearance

**Appearance** has a light and a dark theme, and **Reopen the last project at start**.
**View → Reset Layout** brings back panels that you closed.

## Limits

- PWGui finds programs; it does not install them.
- PWGui knows the inputs of Quantum ESPRESSO 7.5 and 7.6. Other versions from 7.1 on may work, but are not
  tested.
