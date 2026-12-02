Read and follow the workspace rules in `../../AGENTS.md`.

Use the isolated environment: `source ../../scripts/official_env.sh`, then
`uv run --frozen ...`. Keep upstream's two-space Python style. The sibling
`../mjlab_research` is a separately versioned dependency. Store datasets and run
outputs under the workspace's `storage/` data disk, not in this checkout.
