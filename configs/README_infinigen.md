# Infinigen scene generation (input to this pipeline)

The two demo scenes are **Infinigen indoor** scenes exported to USD:
- `M1`    — a single-room / small house (`my_export`, one bedroom used for the demo)
- `Multi` — a multi-room apartment (`6b746232_usd`; living room + bedroom + dining + kitchen)

They were produced with Infinigen's indoor generator + USD export. On a fresh machine:

```bash
# in the Infinigen repo (https://github.com/princeton-vl/infinigen), infinigen conda env
python -m infinigen_examples.generate_indoors --seed 0 --task coarse fine_terrain \
    --output_folder outputs/indoors/coarse -g fast_solve.gin singleroom.gin -p compose_indoors.terrain_enabled=False
# then export the .blend to USD (see infinigen/tools/export.py); point --usd at the resulting export_scene.usdc
```

Relevant gin configs live in `infinigen/infinigen_examples/configs_indoor/`
(`base_indoors.gin`, `singleroom.gin`, `multistory.gin`, `fast_solve.gin`, `export_upload.gin`).
Exact seeds are not required to reproduce the *pipeline*; any indoor USD export works — just pass its
`export_scene.usdc` path and a matching top-down camera center (CX,CY) / floor-Z / ortho half-width (HALT)
to `run_scene.sh` (see the M1/Multi values in `code/orchestrators/run_all.sh`).

## Coordinate frame (important)
Infinigen/USD is metersPerUnit=1, upAxis=Z. UE import applies a handedness Y-flip and x100 scale:
`UE_X = USD_X*100`, `UE_Y = -USD_Y*100`, `UE_Z = USD_Z*100`. All `extract_*` scripts emit UE-cm and
apply this Y-flip; keep it in mind when comparing geom CSVs to nav points.
