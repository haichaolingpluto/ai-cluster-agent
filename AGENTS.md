# Project instructions

## Read first

Read `docs/START_HERE.md`, then `docs/STATUS.md` before implementation.
They define the current task and verified boundaries. Read other documents only
when the task needs them; do not scan all historical steps or restore old plans.
The current candidate algorithm is specified in chapter 9 of
`docs/项目完整说明书.md`; it is not implemented or proven novel.

Preserve upstream user changes. Never derive modeled GPU completion time from
simulator wall time. Do not call scaffold flags proof of implemented functionality.
Keep future task results out of online observations. Validate causal event order
before enabling co-simulation. No simulator upgrade or bulk trace copy is needed.

## Development step documentation

For every development step, create/update Markdown under `docs/步骤说明文档/`.
Document the problem, design/protocol, actual execution, failures and fixes,
results with evidence paths, exact reproduction commands, and limits/next steps.
Keep historical results separate from fresh verification. Maintain `00_索引.md`.
Update `docs/STATUS.md` and the next task in `docs/START_HERE.md` on completion.
Do not call an unverified experiment successful. Keep current guidance in one
place; do not create duplicate plans/reports. Historical snapshots under baselines/
and raw data/results under data/ and runs/ are evidence, not active instructions.
