# Real Sentinel-1 / Sen1Floods11 Data Slot (`data/real/`)

Place a real Sentinel-1 SAR flood tile here to run real-data flood IoU evaluation alongside the synthetic scenario.

## Expected Files
1. `s1_pre.npy` (or `s1_pre.png`) — Pre-flood Sentinel-1 backscatter (float32 dB or 8-bit grayscale)
2. `s1_post.npy` (or `s1_post.png`) — Post-flood Sentinel-1 backscatter (same shape as `s1_pre`)
3. `flood_label.npy` (or `flood_label.png`) — Ground-truth binary flood mask (`1` / `>0` = flood, `0` = non-flood)
4. `bounds.json` — WGS84 bounding box of the tile:
   ```json
   {
     "min_lat": 12.6800,
     "max_lat": 12.7000,
     "min_lon": 79.9650,
     "max_lon": 79.9850
   }
   ```

When these files are present, `make eval` automatically computes `real_sar_eval.real_flood_iou` separately from `synthetic_flood_sar_iou` in `outputs/results.json`.
