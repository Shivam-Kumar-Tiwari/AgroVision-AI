# Trained artifacts

Import only an evaluated ZIP from your trusted notebook using `scripts/import_artifacts.ps1`. The import checks hashes, class order, preprocessing metadata, model shapes, and a real CPU prediction before publishing the active bundle. Use a new terminal if the running app cached an older direct-layout model.

Each snapshot contains a manifest, dataset assets and one folder per evaluated architecture. The release catalog in `experiments.json` registers the frozen QUICK and FULL snapshots. The active pointer sets the startup default, and a browser selection applies only to that session. Both snapshots’ current CPU measurements use `benchmarks/release-v1`. Earlier QUICK benchmarks remain available as historical records.

Use `python -m backend.app.import_bundle --select quick-57dd22e00b33561e` from the project virtual environment to roll the default back to QUICK. Select `full-63a0a0dd0ce760a2` to switch back after verification.
