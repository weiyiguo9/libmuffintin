# mt-bdmk G-BDMK-1v2: aborted start (evt-0108)

Copied from `/tmp/nmto-lead/D1b/` (not durable). Not a gate run and no
verdict: the lead stopped the run during the direct-reference stage,
before any leaf was sampled or any quantity scored (last line of
`gate-p5.log`), because the regenerated state failed a sanity check
(`tests-p5.log`: N_occ 32, regional N_rep 17.07). `surfaces-p5.md` and
`surfaces-p5.log` are the pre-run surface observation on that same
regenerated state, with the `surfaces.py` of
`../2026-12-20-mt-bdmk-g-bdmk-1/` (byte-identical); the `surfaces.py` and
`surfaces.log` links in `surfaces-p5.md` resolve there.
