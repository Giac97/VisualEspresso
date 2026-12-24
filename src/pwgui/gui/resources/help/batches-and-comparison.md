# Batches and comparison

## Run one setup for many structures

1. Open a project and choose **Calculation → Run for Several Structures…**.
2. Tick the structures. **Add Files…** adds more from disk.
3. Press **Set Up Calculation…**. The setup window opens for the first ticked structure. Choose the settings
   and press **Use These Settings**.
4. The table shows the cutoffs, the k-points and the state of each structure. One with an error is left out;
   select it to read why.
5. Press the button that queues the runs.

All runs use the same pseudopotentials, and the cutoffs that the most demanding element needs. So you can
compare their energies. The k-points follow the size of each cell.

Get the pseudopotentials for all elements before you start, in **Tools → Pseudopotential Library…**.

## Compare runs

**Analysis → Compare Calculations** puts the runs of the project in one table: energies, gaps, volumes,
magnetization and more.
- **Columns** chooses what to show. Click a column title to sort.
- **ΔE relative to** chooses the reference run.
- The plot under the table shows one column against another.
- **Export CSV…** saves the table for a spreadsheet.

PWGui gives an energy difference only between runs with the same method, and a formation energy only if
the project has a run of each pure element. Otherwise the cell is empty, and a note says why.

## Limits

- A batch runs on one computer or cluster, not on several at the same time.
- The comparison covers one project.
