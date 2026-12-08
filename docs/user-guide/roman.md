# Roman WFI Feature Generation

The pipeline reads Roman Wide Field Instrument light curves from a local parquet
export, for example one built from the per-visit L3 skycell catalogs of the
Roman commissioning data. The backend is `scope.surveys.roman.RomanLocalClient`,
selected with `--release roman`.

## Export layout

The export uses the [Rubin DP2](rubin-dp2.md) layout and is read by the same
code: one row per `(diaObjectId, visit)` with

| Column | Content |
| --- | --- |
| `diaObjectId` | Object id |
| `visit` | Visit id; each visit is one filter |
| `detector` | Detector id (0 for skycell coadds) |
| `band` | Lowercase WFI filter name, e.g. `f146` |
| `expMidptMJD` | Mid-exposure time (MJD) |
| `psfFlux`, `psfFluxErr` | Flux and error in nJy |
| `psfFlux_flag`, `pixelFlags_{bad,cr,edge,saturated,suspect}`, `invalidPsfFlag` | Flags; any true flag sets `catflags` |
| `ra`, `dec` | Position (deg) |

Extra columns are ignored. The WFI filters map to filter IDs 20 to 27:

| Band | `f062` | `f087` | `f106` | `f129` | `f146` | `f158` | `f184` | `f213` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Filter ID | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 |

## Running

Set `roman.data_path` in `config.yaml`, or `ROMAN_DATA_PATH`:

```bash
ROMAN_DATA_PATH=roman_m_082m68x59y34_f146.parquet \
generate-features-rubin --release roman --all-objects --doCPU
```

Each WFI band present gets its own per-band columns (`n_f146`, `wstd_f146`, and
the PDRS and DRW columns when those are on), next to the Rubin `u` to `y`
columns, which every run carries so the schema matches Rubin runs. The `survey`
column reads `roman`.

As with DP2, points closer than `min_cadence_minutes` are kept by default, since
Roman visits can be 2 minutes apart. Period searches use `fmin = 2 / baseline`,
so an export spanning a day searches periods up to half a day; the commissioning
dataset M export spans 13 days.
