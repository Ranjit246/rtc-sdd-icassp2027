The official RTC-SDD baseline is **not included** in this repository.

- Source: https://github.com/JunXue-tech/RTC-SDD
- Commit: bb68fcb57672439180b791c43f4496e924efc3c1

Upstream publishes no LICENSE file, so it is not redistributed here. `src/model.py` and
`src/data.py` import the AASIST backend and RawBoost from `baseline/xlsr_aasist/` at runtime,
so fetch it first:

    bash scripts/fetch_baseline.sh

That clones upstream at the pinned commit into `baseline/`. The experiments here used that
revision unmodified; docs/BASELINE_AUDIT.md audits exactly that revision.
