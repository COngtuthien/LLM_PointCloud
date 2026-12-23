# Stage 10 predictions (server-only)

Per-voxel predictions of every evaluated PTv3 / LitePT checkpoint (validation: top-3 labels; held-out: fp16 logits + top-3)
are kept on the server under `outputs/stage10/<dataset>/predictions/` (see PREDICTIONS_MANIFEST.csv for sizes and SHA-256).
They are derived from licensed point clouds (Toronto-3D CC BY-NC 4.0; Paris-Lille-3D) and are large, so they are not
synced to Windows or published. Metrics and confusion matrices derived from them are in results/stage10/.
