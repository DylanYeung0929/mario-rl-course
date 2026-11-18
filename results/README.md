# results/

Only lightweight, tracked records live here:

- `index.jsonl` / `index.json`: one record per formal run (status, counters,
  wall time, final eval summary, config hash, code commit, checkpoint hash).
- `<run_id>/`: copied `run_summary.json`, `final_eval.json`, `config.yaml`,
  `run_identity.json`, `git_identity.json`.
- `progress.json`: latest heartbeat for the active run.
- `push_log.jsonl`: result of each automatic commit/push.
- `formal_total.json`: aggregate after all six runs.

Full episode/update/resource logs, videos and weights stay in `runs/<run_id>/`
on the X: drive and are intentionally excluded from Git. Their paths, sizes and
SHA256 values are listed in the experiment index and final delivery manifest.
