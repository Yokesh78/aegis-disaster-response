# Android GNSS Logger Spec (`tools/android_gnss_logger/`)

Use this format when exporting ground-truth landmark fixes from an Android device (e.g. Google GnssLogger / `LocationManager`) to serve as an **independent landmark set** for georeferencing evaluation.

## Expected File Path
Place the exported CSV at:
`data/chennai/android_gnss_landmarks.csv`

## Required CSV Columns
| Column | Type | Description |
| --- | --- | --- |
| `timestamp_utc` | ISO 8601 UTC | Fix timestamp |
| `landmark_id` | string | Unique ID (e.g. `AND_LM01`) |
| `name` | string | Landmark description (e.g. `Velachery Flyover Pier`) |
| `frame` | int | Matching UAV video frame index |
| `u_px`, `v_px` | float | Pixel coordinates in the UAV frame |
| `lat`, `lon` | float | WGS84 latitude/longitude from Android GNSS |
| `alt_m` | float | Ellipsoidal/orthometric altitude in meters |
| `hdop` | float | Horizontal Dilution of Precision |
| `fix_accuracy_m` | float | Reported horizontal accuracy (1-sigma, meters) |
| `constellation` | string | e.g. `GPS`, `GPS+GLONASS`, `NavIC+GPS` (only labeled `NavIC` if `IRNSS`/`NavIC` appears in raw GnssStatus) |
| `source` | string | `android_gnss_log` |
