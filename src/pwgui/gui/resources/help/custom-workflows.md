# Custom workflows

A custom workflow is a chain of calculations that you draw once and use for any structure. Each
calculation starts from the final structure of the one before. An example: relax quickly, relax again with
high precision, then compute the bands.

## Try an example

Choose **Calculation → Custom Workflows** and take one of the examples, such as `relax-twice`. A tab opens
with the steps as boxes.

## Draw your own

1. Choose **Calculation → Custom Workflows → New Workflow**.
2. **Add Calculation** adds a calculation, **Add Property** a property of the selected one.
3. Select a box. On the right, give it a **Name** and choose the step it **Starts after**.
4. The table under it holds the settings. An empty value means the default. **Only changed** hides the rest.
5. Problems are listed under the drawing. Click one to go to its step.
6. **Save** keeps the workflow in the menu.

**Export File…** writes the workflow to a file for a colleague, who opens it with
**Calculation → Custom Workflows → Open File…**.

## Run it

Press **Run…** and tick the structures. The rest is as for [a batch](batches-and-comparison.md).

## Limits

- A workflow has no conditions and no loops: every step runs, in order.
- A custom workflow that stopped can be resumed, but not retried with other settings.
- Studies (convergence, elastic constants, …) cannot be steps of a custom workflow.
