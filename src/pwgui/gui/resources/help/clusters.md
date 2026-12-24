# Run on a cluster

PWGui can send a calculation to a cluster that uses the queueing system Slurm, and bring the results back.
You need an account that you reach with `ssh`.

This part is new. It is tested against a simulated cluster, but not yet on a real one. Please try it with a
small run first.

## Add the cluster

1. Open **Edit → Preferences…**, **Clusters**, and press **Add**.
2. **Name** is your choice. **Host** is the address that you use with `ssh`, for example
   "user@login.example.org".
3. **Setup lines** are the commands that load Quantum ESPRESSO there, for example `module load qe`. The
   documentation of the cluster has them.
4. Fill in **Partition**, **Account** and **Time limit** as your cluster needs.
5. Press **Test**. PWGui asks for your password or code, and reads the versions of Python and `pw.x`.
6. Press **Install PWGui**. This puts a small helper into your account. It starts the steps of a run.
7. Press **OK** to keep the settings.

**Survey** prints what the cluster offers. This helps when you ask its administrators for advice.

## Run

In the setup window, open **Resources** and set **Run on** to the cluster. Check **Time limit** and **Nodes**,
then press **Run**. The tab "job.sh" shows the script for Slurm.

The run appears in the **Jobs** panel like a local one, with the same plots. You may close PWGui; the job goes
on, and PWGui finds it again.
- **Connect** logs in again after the connection was lost. PWGui never asks for a password by itself.
- **Fetch** copies the files of the job to this computer, without the large wavefunctions.
- **Delete Remote Files** removes them from the cluster. PWGui never does this by itself.

## Without a connection from PWGui

**Export Deck…** in the setup window writes a directory with everything a run needs, and a template for
Slurm. Copy it to any cluster. In `job.slurm`, change the lines marked EDIT.

## Limits

- Slurm only; PBS and other systems are not supported.
- The cluster needs Python 3.11 or newer.
- The programs must be installed on the cluster. PWGui does not install them.
