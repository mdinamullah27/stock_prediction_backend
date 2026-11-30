Stroke CT / MRI weights (research prototype, not a medical device)
- <arch>_CT.h5 and <arch>_MRI.h5: PyTorch weights in HDF5 (one group per seed). Predictions = mean of the seeds, positive if P(stroke) >= threshold (stored in the file).
- Load them with stroke_inference.py (notebook 2) or h5py.
- deploy_config.json: thresholds and test metrics.
