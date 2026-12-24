# Projects, runs and results

## Projects

**File → New Project…** creates a project: a directory ending in ".pwgui" that keeps your structures, runs
and results. Structures that are open join it. **File → Open Project…** and **File → Open Recent** open one
again, and PWGui opens the last one when it starts.

Without a project you can still run calculations, but PWGui does not list them after you close it.
Create a project first.

The **Project** panel shows each structure with its calculations. A relaxed structure appears under its
calculation. Double-click an item to open it. Right-click it for more:
- **New Calculation…** for a structure, **Clone Settings…** for a calculation;
- **Rename…** and **Delete…**. PWGui shows what will be deleted and asks first;
- **Open Work Directory** shows the files of the run.

## Runs

The **Jobs** panel lists the runs of this session.
- **Monitor** opens plots and tables that follow the run. For a run with several steps it shows a list of
  them; click a step to see its output, and double-click a finished one for its result.
- **Stop** ends the run.
- **Resume** continues a workflow that stopped, without repeating finished steps.
- **Retry with Changes…** does the same with other settings.

Runs do not depend on the window. When you quit, PWGui asks whether to leave them running. Open the
project again to see them. A computer that is switched off or asleep does not calculate.

By default one run starts after the other. Change this with **Parallel jobs** in **Preferences**,
**Quantum ESPRESSO**.

## Results

Double-click a finished calculation, or press **Results** in its monitor.
- **Summary**: energy, forces, pressure, magnetization.
- **Geometry Change** and **Trajectory**, for relaxations. The slider under the 3D view moves through the
  steps.
- **Open Final** opens the relaxed structure. **New Calculation…** starts from it. **Continue** goes on with a
  relaxation that ran out of steps.

Results of properties are in the menu **Analysis**. Select the workflow in the **Project** panel first, or
bring its monitor to the front. If nothing opens, read the message at the bottom of the window.

## Limits

- Only one project is open at a time.
- PWGui never deletes the large files of finished runs by itself. A project can grow to many gigabytes.
