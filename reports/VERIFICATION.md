# Verification before laptop execution

The starter was checked on a CPU-only Linux host using Python 3.12 and PyTorch 2.7.1. The source bundle contains no model weights, dataset files, example images, or experiment outputs.

| Check | Observed |
|---|---|
| Python tests | 12 passed. Cases cover tile geometry, cross-tile merging, padding, BDD/Bosch parsing, one-to-one matching, ties in threshold choice, reference AP50, and the CLI through the combined report with synthetic input. |
| Actual checkpoint | The official YOLOv10-S release artifact downloaded successfully and its SHA-256 is pinned in the code. |
| Real model exports and outputs | 640, 960 and 1280 TorchScript exports all passed the one-to-one branch inspection and CPU comparison with the checkpoint. The comparison used two Bosch images, one from the maintainers' example and one from the RGB train archive. At a 0.05 comparison floor, there were 34, 44 and 46 matched predictions respectively across the two images, within the 1 input pixel / 0.005 score tolerance. The five settings also ran with their expected number of passes on a real 1280 × 720 frame. These are checks of code correctness. |
| Bosch data availability | Both Zenodo RGB links responded and their archive directories contained 5,093 train and 8,334 test PNGs. The pinned YAMLs parsed to matching split counts. |
| BDD100K fallback | Downloaded and parsed all 70,000 train and 10,000 val labels from the Berkeley per-image archive. Those IDs match all train/val entries in the Berkeley 100K image archive directory. The official ETH catalog and label URL returned an error during testing. |
| Required laptop checks | Run GPU kernel preflight, all three GPU exports, real-image output validation, dataset pilots, the ten held-out evaluations, and full timing repeats in Ubuntu 24.04 on the Legion. Actual accuracy and latency emerge from those runs. |

Raw archive directory checks use range reads and do not confirm every image decodes. The laptop download and extraction checks archive integrity, and the inference pass checks every evaluated image.
