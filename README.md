# ROB 535 traffic light detection experiment

**Ubuntu 24.04 · Frozen YOLOv10-S · BDD100K and Bosch Small Traffic Lights**

This repository implements our proposal as a reproducible inference study. It answers this question: **Which input configuration detects the most small traffic lights at a measured 95th-percentile latency of 50 ms or less, while retaining at least 90% precision?**

The model outputs traffic-light bounding boxes in dashboard-camera images. If the box is missing, a later state classifier has no crop to inspect. A small box in the image is a proxy for a visually difficult light. Range in meters, light state, lane relevance and vehicle behavior are outside the experiment's measurements.

The code and Ubuntu instructions are ready to run. The real checkpoint was exported and checked on CPU. Your Legion is needed for the CUDA validation, full runs, and poster measurements.

## 1. Understand the five settings

Every setting uses the exact same COCO-pretrained YOLOv10-S weights, the exported one-to-one detection head, PyTorch CUDA with frozen TorchScript exports, FP32 with TF32 disabled, and batch size one. The training partitions supply development images for choosing confidence thresholds. The checkpoint stays frozen.

| Name | Input to the detector | Calls per 1280 × 720 original image |
|---|---|---:|
| `F640` | Whole image with long side resized to 640 and centered padding | 1 |
| `F960` | Whole image with long side resized to 960 and centered padding | 1 |
| `F1280` | Whole image with long side resized to 1280 and centered padding | 1 |
| `T0` | Native-pixel 640 × 640 tiles, 640-pixel stride | 4 |
| `T20` | Native-pixel 640 × 640 tiles, 512-pixel stride with 128-pixel overlap | 6 |

An 8 × 16 pixel traffic light in an original 1280 × 720 frame becomes about 4 × 8 pixels in F640, 6 × 12 in F960 and 8 × 16 in F1280. It remains 8 × 16 inside a native-pixel tile if the tile contains the full box. F1280 and tiling can therefore preserve the same object pixels while changing scene context and the number and shape of inputs. T20 tests whether overlap protects lights at tile boundaries.

The tile grids start at the image origin and stop when the image is covered. Edge crops are padded on their right and bottom. Tile coordinates are offset into the original image. The cross-tile merge keeps the higher-score box when predictions from different tiles overlap above IoU 0.50. YOLOv10's full-image graph does not use NMS. There is no additional whole-image inference pass in either tiling condition.

## 2. Boot into Ubuntu and check the NVIDIA driver

1. Select the **Ubuntu 24.04** boot option and log into Ubuntu.
2. Plug in the laptop, keep the lid open, and connect to a network suitable for large downloads. The two Bosch RGB downloads alone total about 18.3 GB. Aim for **70 GiB or more free on the Ubuntu partition** for archives, extraction, packages and experiment outputs.
3. Open Terminal with **Ctrl+Alt+T**. Run the checks below.

```bash
cat /etc/os-release
python3 --version
df -h "$HOME"
lspci | grep -Ei 'vga|3d|nvidia'
nvidia-smi
```

Ubuntu should show version 24.04 and Python 3.12. Record the GPU name, VRAM and driver from `nvidia-smi`. Use the reported GPU name on the poster. The command's displayed CUDA version describes driver capability. The software installation below supplies the CUDA 12.8 runtime used by PyTorch. The project has no separate CUDA Toolkit install step.

Install project tools and system libraries.

```bash
sudo apt update
sudo apt install -y git gh curl unzip python3-venv python3-pip libgl1 libglib2.0-0t64 ubuntu-drivers-common tmux
```

If `nvidia-smi` already reports a working NVIDIA GPU, continue to step 3. If it is missing or cannot communicate with the driver, use Ubuntu's recommended driver.

```bash
ubuntu-drivers devices
sudo ubuntu-drivers install
sudo reboot
```

If Ubuntu asks you to set a Secure Boot enrollment password during installation, keep it for the next reboot. Follow the **Enroll MOK** prompt at boot, confirm enrollment, enter that password, and reboot back into Ubuntu. Then run `nvidia-smi` again. If it still fails, collect output from `ubuntu-drivers devices`, `lspci`, and `nvidia-smi` before changing driver branches. [Ubuntu's NVIDIA driver instructions](https://documentation.ubuntu.com/server/how-to/graphics/install-nvidia-drivers/)

Before benchmarking, open **Settings → Power**, choose **Performance** if available, and disable automatic suspend while plugged in. Keep the same setting from validation through timing. If Performance is unavailable, record the profile you used. You can run `powerprofilesctl get` to see the profile on systems with that tool.

## 3. Download and open the project code

1. In this chat, click **ROB535_Ubuntu_Project.zip** and save it to **Downloads**.
2. In Terminal, extract it onto your Ubuntu filesystem. Start with a fresh project directory if you already extracted an earlier starter kit.

```bash
mkdir -p "$HOME/rob535"
unzip -n "$HOME/Downloads/ROB535_Ubuntu_Project.zip" -d "$HOME/rob535"
cd "$HOME/rob535/rob535-yolov10"
pwd
ls -a
```

You should see `README.md`, `configs/`, `pyproject.toml`, `requirements.txt`, `scripts/`, `src/`, `tests/`, `poster/` and `.gitignore`. If your browser saved a numbered filename, run `ls "$HOME/Downloads"` and use that exact filename. Keep every command that starts with `rob535` at this project root.

| Path | What lives there |
|---|---|
| `configs/study.json` | The five settings, small-box definition, precision and latency targets, seed, warmup and repeat counts |
| `configs/calibration_bdd.json`, `configs/calibration_bosch.json` | Frozen confidence thresholds generated from development runs |
| `src/rob535/downloads.py`, `data.py` | Download, extract and validate data, and convert labels into manifests |
| `src/rob535/geometry.py`, `model.py` | Letterbox, native tiling, TorchScript export and GPU inference, box coordinate recovery and duplicate merging |
| `src/rob535/metrics.py`, `experiment.py` | Matching, AP50, thresholds, benchmark and plotting |
| `data/archives/`, `data/raw/`, `data/manifests/` | Dataset ZIPs, extracted files and lists of evaluation images and boxes |
| `models/` | Checked checkpoint, exported TorchScript models and GPU validation record |
| `results/` | Per-image predictions and timings, logs, diagnostics, local example images |
| `reports/` | Small CSV and JSON results, source hashes, environment details and charts |
| `poster/POSTER_DRAFT.md` | Layout, copy and required evidence for the poster |

## 4. Install the Python environment and check CUDA

From the project root run these lines in order.

```bash
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
rob535 doctor
python -m pytest -q
```

The script creates `.venv`, installs PyTorch 2.7.1 and torchvision 0.22.1 using the CUDA 12.8 wheel index, then installs the pinned inference and evaluation packages. Ubuntu's system Python stays untouched. PyTorch 2.7 added Blackwell support in its CUDA 12.8 wheels. The detector uses this same runtime for all five settings. [PyTorch installation versions](https://pytorch.org/get-started/previous-versions/) · [PyTorch 2.7 release](https://pytorch.org/blog/pytorch-2-7/)

A successful doctor run prints **CUDA smoke test passed** and writes `reports/environment.json`. This includes a real CUDA convolution, installed package versions and the GPU identity. `rob535 validate` later checks whether the exported detector executes on the GPU and agrees with the reference checkpoint.

In each new terminal, reactivate the environment.

```bash
cd "$HOME/rob535/rob535-yolov10"
source .venv/bin/activate
```

## 5. Download the two datasets

Use one download method per dataset. Automatic commands also extract the archives. With a browser download, run the matching `extract` command after moving the files. Use the dataset's terms for course use and keep the raw data outside Git.

### 5A. Bosch Small Traffic Lights

The train RGB archive supplies 1,000 development images and the test RGB archive supplies all **8,334** held-out images. The download code checks both RGB ZIPs against Bosch's published MD5 hashes and fetches the train/test annotation YAMLs from a pinned commit in the maintainers' repository.

Terminal method:

```bash
rob535 download bosch
```

Browser method:

1. Open the [Bosch Zenodo record](https://zenodo.org/records/12706046) in Firefox on Ubuntu.
2. Scroll to **Files**. Select **Download** on the row for **dataset_train_rgb.zip** and again for **dataset_test_rgb.zip**. Start with the individual file links. The Test RGB archive is about 12.2 GB and Train RGB about 6.2 GB.
3. Open Firefox Downloads with **Ctrl+J**. Wait for both files to finish. In Ubuntu Files, open **Downloads**. Verify that the two filenames exactly match the ones above.
4. Create the destination, then move the two completed archives into it. These commands assume Firefox saved them in Downloads.

```bash
mkdir -p data/archives/bosch
mv -n "$HOME/Downloads/dataset_train_rgb.zip" data/archives/bosch/
mv -n "$HOME/Downloads/dataset_test_rgb.zip" data/archives/bosch/
ls -lh data/archives/bosch
rob535 extract bosch
```

Use the RGB files with the project YAMLs. The separate raw camera archives and their coordinate conventions are unnecessary for the project. The extracted images retain their original dimensions. [Bosch annotations and dataset instructions](https://github.com/bosch-ros-pkg/bstld)

### 5B. BDD100K with Detection 2020 labels

The proposed BDD run uses the 100K detection images, 1,000 images from official train for development, and all **10,000** official validation images for final evaluation. Start with the Detection 2020 annotation package.

Terminal method:

```bash
rob535 download bdd
```

Browser method:

1. Open the maintainers' [BDD100K download documentation](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst). Follow the data catalog link and read the dataset terms.
2. In the [ETH download catalog](https://dl.cv.ethz.ch/bdd100k/data/), select **100K Images**. If train and val are separate downloads, select those two archives. The catalog has used `100k_images_train.zip` and `100k_images_val.zip`. A combined 100K image archive also works.
3. Select **Detection 2020 Labels** for train and validation. The archive is typically `bdd100k_det_20_labels_trainval.zip` and contains `det_train.json` and `det_val.json`. Use the 100K still-image detection release.
4. In Firefox, press **Ctrl+J** and wait for all downloads to finish. In Terminal, create and open the destination. Use Ubuntu Files to move just the completed detection ZIPs from Downloads into it.

```bash
mkdir -p data/archives/bdd
xdg-open data/archives/bdd
```

Then run:

```bash
ls -lh data/archives/bdd
rob535 extract bdd
find data/raw/bdd -type f -name 'det_*.json'
```

You should see the two split-level JSONs. Leave the original archive folder hierarchy intact. If the catalog displays an error or the labels cannot be downloaded, use the following Berkeley option. The ETH host returned errors during preparation of this repository.

### 5C. BDD100K when the ETH label server is unavailable

Use the **Berkeley-hosted original per-image annotations** with the same BDD100K image collection and official splits. The complete Berkeley image and label archives contain matching IDs for 70,000 train and 10,000 validation records. The label release differs from Detection 2020. Record it in the poster and report as **BDD100K Berkeley original per-image annotations**. Pick the release before calibration and use it for every BDD setting. The submitted proposal specifies the dataset and official splits and leaves the annotation release open.

Terminal method:

```bash
rob535 download bdd --bdd-release berkeley
```

Browser method:

1. Open the [Berkeley archive index](http://128.32.162.150/bdd100k/). This public file server uses HTTP. It requires no account. Read the license linked from its index.
2. Download **bdd100k_images_100k.zip** and **bdd100k_labels.zip**. Use those two exact filenames. Berkeley's similarly named `bdd100k_det_20_labels.zip` points at a different package with test JPEGs.
3. Wait for both downloads to finish in Firefox. Move them to the fallback folder and extract.

```bash
mkdir -p data/archives/bdd_berkeley
mv -n "$HOME/Downloads/bdd100k_images_100k.zip" data/archives/bdd_berkeley/
mv -n "$HOME/Downloads/bdd100k_labels.zip" data/archives/bdd_berkeley/
rob535 extract bdd --bdd-release berkeley
```

If Firefox blocks the HTTP archive download, use the terminal method above. The fallback labels are checked against the SHA-256 of the inspected original archive. The image archive entries are checked during extraction and against the required split paths during preparation.

For interrupted automatic downloads, rerun the same command. The downloader resumes when the server supports byte ranges. Complete files and their hashes are recorded under `data/archives/`. Avoid launching two downloads into the same archive folder. If you already have the exact ZIPs from your teammates, put them in the appropriate directory and use `extract`.

## 6. Build the split manifests and inspect labels

Run the Bosch command and **one** BDD command.

```bash
rob535 prepare bosch
```

For Detection 2020 labels:

```bash
rob535 prepare bdd
```

For the Berkeley per-image labels:

```bash
rob535 prepare bdd --bdd-release berkeley
```

The preparation code selects development images deterministically via seed 535 and the source image identifiers. It verifies that selected image paths exist in the correct partition. Bosch state labels such as RedLeft, Green, Yellow and off collapse into the traffic-light class. Each manifest line is one original image with its dimensions, boxes in `[x1,y1,x2,y2]`, and annotation attributes. Images with zero lights stay in the manifest to count false positives fairly. Coordinate repairs and removed degenerate boxes are counted.

```bash
wc -l data/manifests/*.jsonl
rob535 audit bosch --count 20
rob535 audit bdd --count 20
xdg-open results/audit
```

Expected counts after both datasets are ready:

| Manifest | Images |
|---|---:|
| `bdd_dev.jsonl` | 1,000 |
| `bdd_final.jsonl` | 10,000 |
| `bosch_dev.jsonl` | 1,000 |
| `bosch_final.jsonl` | 8,334 |

In the audit folders open a few samples at 100% zoom. Yellow boxes indicate lights below 1,024 original-image pixels squared and green boxes indicate other lights. Check that boxes sit on signal heads, especially near image edges and on small lights. Review `reports/bdd_data_audit.json` and `reports/bosch_data_audit.json` for counts and label hashes.

## 7. Export YOLOv10-S, validate the GPU and run a pilot

You can start the export while datasets download.

```bash
rob535 export
```

This downloads the official-release YOLOv10-S checkpoint to `models/`, checks its hash and exports static FP32 TorchScript graphs at 640, 960 and 1280 pixels directly on the CUDA device. PyTorch's Blackwell support is the reason this project uses TorchScript on your laptop. `models/exports.json` records graph and checkpoint hashes. The export verifies that the deployment graph excludes the one-to-many branch and NMS operator.

After preparing Bosch, validate with a few real development images. If BDD becomes ready first, use `--dataset bdd` on this command.

```bash
rob535 validate --dataset bosch --count 5
```

This checks raw exported outputs against the reference PyTorch checkpoint at all three input sizes. It verifies CUDA output tensors and completed GPU work through CUDA events, then creates `models/validation_gpu.json`. The benchmark commands require that check. The stored device, package versions, and power mode should match the run environment.

Run a pilot for both datasets. If only Bosch is ready, use `--dataset bosch` and repeat with `--dataset bdd` later.

```bash
rob535 infer --dataset all --split dev --limit 100
```

This runs all five settings on up to 100 development images per dataset. Check the terminal for errors and inspect one prediction file. The pilot files stay in `results/pilot/`.

```bash
head -n 1 results/pilot/dev/bosch/F640/predictions.jsonl
head -n 1 results/pilot/dev/bosch/T20/predictions.jsonl
```

Each prediction has five values, the box corners in original-image coordinates followed by confidence. Empty prediction lists are valid. A 1280 × 720 frame has one pass for each whole-image setting, four for T0 and six for T20.

## 8. Run the actual study

Start a `tmux` session if you want the command to survive closing a Terminal window. Ubuntu must stay awake throughout the run.

```bash
tmux new -s rob535
cd "$HOME/rob535/rob535-yolov10"
source .venv/bin/activate
```

Inside tmux, press **Ctrl+B**, release both keys, then press **D** to detach. Reopen Terminal and use `tmux attach -t rob535` to return. Another terminal can display GPU activity with `watch -n 2 nvidia-smi`. Press Ctrl+C there to exit the monitor. Close the monitor before the timed measurements if possible.

### 8A. Freeze the confidence thresholds using only development data

```bash
rob535 infer --dataset all --split dev
rob535 calibrate --dataset all
```

For each dataset and setting, the code matches predicted boxes to unused labeled boxes at IoU ≥ 0.50, in descending confidence order. It selects the threshold with highest small-light recall among development thresholds reaching 90% overall precision. Ties favor higher precision and then higher confidence. If all thresholds miss the target, the code stores a best-F1 fallback and flags that configuration as development-infeasible. Keep that flag visible when reporting results. A split with zero detections has undefined precision.

The frozen thresholds appear in `configs/calibration_bdd.json` and `configs/calibration_bosch.json`. Keep these files unchanged after looking at held-out results. The manifest, code, export and runtime hashes protect the selected protocol.

### 8B. Compute held-out accuracy

```bash
rob535 infer --dataset all --split final
rob535 evaluate --dataset all
```

The five configurations each see the same 10,000 BDD validation images and 8,334 Bosch test images. Accuracy inference saves scores down to 0.001, allowing an AP50 calculation over the retained confidence range. Precision, recall and false positives per image use the frozen operating threshold. The one-to-one head has a per-pass top-300 output. The merged image prediction list also has a 300-detection cap. The CSV records cap hits so you can inspect whether truncation matters.

The study's **small-light recall** is matched small GT boxes divided by the total number of small GT boxes. Ground-truth box area is calculated in original coordinates as `(x2-x1)*(y2-y1)`. The strict cutoff is below 1,024 px². Overall **precision** is true positives divided by all retained detections, matching against small and large traffic lights. One box can receive credit for each label. **AP50** is single-class 101-point interpolated average precision at IoU 0.50 using all valid traffic-light sizes. **FP per image** includes empty frames.

### 8C. Measure total pipeline time on the laptop

The timer covers resizing or tiling, tensor conversion, host/GPU transfers, all model passes, coordinate recovery, score filtering and merging. It starts with a decoded image in CPU memory and stops when final detections are in CPU memory. Disk read, image decode, logging, warm-up and process/model startup are outside that measurement. Every setting uses one original image at a time and each crop is processed sequentially. Timing uses the frozen operating threshold. The code rotates setting order across repeats, with 50 warm-up images before each measured dataset/setting/repeat.

Keep the laptop plugged in and allow any dataset downloads or extraction to finish before timing. Run a short timing pilot to estimate the cost, then start the complete pass.

```bash
time rob535 benchmark --dataset all --limit 100
time rob535 benchmark --dataset all
```

The full command times every held-out image three times per setting. That is 275,010 timed original-image calls for both datasets combined, with four or six model passes per tiled image at 1280 × 720. Expect a multi-hour run if typical per-image times are tens of milliseconds. Use your measured pilot CSVs in `results/timing_pilot/` to estimate actual runtime. A quick estimate from a setting's pilot is `images × 3 × mean_pipeline_ms / 3,600,000` hours, plus decoding and I/O. Sum over settings and datasets.

```bash
rob535 report --dataset all
```

The report gives median and p95 latency pooled over the three repeats, plus the range of the three individual p95 values. The latency target passes when pooled p95 is at most 50 ms. Lower variability across repeats makes a borderline comparison easier to interpret.

**If only one dataset is ready:** replace every `--dataset all` in steps 7 and 8 with `--dataset bosch` or `--dataset bdd`. You can complete that dataset's study independently, then run the same commands for the other one. A combined report is available when both finish. A single-dataset report's file names end in `_bosch` or `_bdd`.

### 8D. Find the plots, numbers and visual examples

```bash
xdg-open reports
xdg-open reports/figures/recall_latency.pdf
rob535 examples bosch --index 0
rob535 examples bdd --index 0
xdg-open results/examples
```

The example command takes the zero-based image row index from the final JSONL manifest. It generates a six-panel image with ground truth and the five predictions, and records the image ID. Change the index to inspect further images. A curated example illustrates a failure mode. The aggregate split metrics establish how often performance changed.

| Output | Use |
|---|---|
| `reports/accuracy_bdd.csv`, `reports/accuracy_bosch.csv` | AP50, operating precision, small-light recall, FP/image, annotated counts and development feasibility |
| `reports/summary.csv` | The ten accuracy rows with median latency, p95, timing variability and pass flags |
| `reports/run_metadata.json` | Export, dataset, calibration and hardware provenance for the combined result |
| `reports/figures/recall_latency.pdf` and `.png` | Poster main figure with a vertical 50 ms line and precision markers |
| `reports/figures/recall_by_setting.pdf` and `.png` | Optional small-light recall bars with operating precision labels |
| `results/examples/` | Ground-truth and prediction examples with image identifiers |
| `results/timing/` | Raw per-frame timing CSVs and recorded environment per repeat |

For each dataset, filter to `eligible_recommendation=True` and pick the highest `small_recall`. Eligibility requires feasible development calibration, held-out precision ≥90% and p95 ≤50 ms. Compare that row with F640, noting recall gains in **percentage points** and extra latency in **ms**. If several options tie, prefer lower p95. If no row qualifies, report that and explain which constraint each strong setting misses.

## 9. Put your code on GitHub

Create one private repository for your team. You can do this before the long runs. Only one teammate needs to create it. The included `.gitignore` excludes dataset ZIPs and images, the virtual environment, model weights and bulky results. Commit project source, settings, small summary files, your own plots and report/poster sources.

### 9A. Sign in from Ubuntu

1. Open [GitHub](https://github.com/) in Firefox. Click **Sign in** and use your account. If you need an account, click **Sign up** and complete email verification.
2. In Terminal, run the following command.

```bash
gh auth login --hostname github.com --web --git-protocol https
```

3. Copy the one-time code shown in Terminal. Press Enter to open the browser as prompted. If it does not open, visit [GitHub device login](https://github.com/login/device).
4. Paste the one-time code there, continue, check the signed-in account and authorize **GitHub CLI**. Return to Terminal and confirm the sign-in.

```bash
gh auth status
gh auth setup-git
```

[GitHub CLI authentication guide](https://cli.github.com/manual/gh_auth_login)

### 9B. Initialize the local repository

From the project root, initialize Git. Use your name and the email on your GitHub account. To find GitHub's private commit email, open **Profile menu → Settings → Emails**, then copy the noreply address GitHub shows for your account.

```bash
git init -b main
git config user.name "Siddhant Bohra"
git config user.email "REPLACE_WITH_YOUR_GITHUB_EMAIL"
git add .gitignore README.md requirements.txt pyproject.toml configs/study.json scripts src tests poster reports/VERIFICATION.md
git diff --cached --stat
git status --short
git commit -m "Add reproducible ROB 535 YOLOv10-S evaluation"
```

Check the staged file list before committing. It should contain project code and documentation. To verify large directories are ignored:

```bash
git check-ignore -- data/archives/ models/ results/ .venv/
```

### 9C. Create the remote on the website and push

1. Open [GitHub's New repository page](https://github.com/new).
2. In **Owner**, select your GitHub account. In **Repository name**, enter `rob535-yolov10-traffic-lights`.
3. Set **Visibility** to **Private**. Leave **Add a README** off, **Add .gitignore** at None, and **Add license** at None because your local repository already supplies the initial commit.
4. Click **Create repository**. On **Quick setup**, choose **HTTPS** and copy the repository URL ending in `.git`.
5. Back in Terminal, run the following block. When it pauses, paste the copied HTTPS URL and press Enter.

```bash
read -r -p "Paste the GitHub HTTPS repository URL: " ROB535_REMOTE
git remote add origin "$ROB535_REMOTE"
git remote -v
git push -u origin main
```

6. Refresh the repository page. Verify **Private**, branch **main**, your initial commit, and the expected source folders. Open the README tab or scroll to its rendered content. [Official guide to pushing an existing repository](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

As a terminal alternative to creating the remote on the website, run this after the local commit.

```bash
gh repo create rob535-yolov10-traffic-lights --private --source=. --remote=origin --push
```

### 9D. Invite team members and push the results

1. In the repository on GitHub, click **Settings**.
2. In the sidebar under **Access**, click **Collaborators** or **Collaborators and teams**.
3. Click **Add people**. Enter a teammate's exact GitHub username, select the matching account, then confirm **Add … to …**.
4. Each teammate accepts their invitation before cloning. To clone, open the repo, click **Code → HTTPS**, copy the URL and run `git clone COPIED_HTTPS_URL` with the actual URL. [GitHub's collaborator instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

After the full study, add your generated summary and reproducibility metadata.

```bash
git add configs/calibration_bdd.json configs/calibration_bosch.json reports/
git diff --cached --stat
git commit -m "Record held-out traffic light accuracy and latency"
git push
```

If only one dataset is complete, stage its calibration file by name. Teammates can pull the code and summaries with `git pull --ff-only`. They can create a branch with `git switch -c poster-edits`, commit their changes, and push it using `git push -u origin poster-edits`. To propose merging that branch, open the repository in Firefox, select **Compare & pull request**, verify the base is `main`, fill in the title and summary, and click **Create pull request**.

For a new reproduction run, copy any committed calibration JSONs to a record folder before moving them out of `configs/`. New exports and runtime checks generate their own provenance. Generate fresh development thresholds for that run and compare them to the recorded thresholds. Keep the originally submitted results associated with the original machine and Git commit.

## 10. Build the poster and submit

Use [poster/POSTER_DRAFT.md](poster/POSTER_DRAFT.md) for the abstract, hypothesis, background, procedure, results, conclusion and future directions. It contains fill-in text and the data file for each claim.

To assemble it on Ubuntu:

1. If needed, install `sudo apt install libreoffice-impress poppler-utils`.
2. Open **LibreOffice Impress** and make a new presentation with one blank slide.
3. Open **Slide → Properties**, choose a custom paper format and enter the width and height from the course or printing instructions. Choose landscape if the course calls for it.
4. Put the title and authors across the top. Use the left column for context and hypothesis, the center for methods and the main result plot, and the right for failure examples, conclusion and future work. **Insert → Text Box** and **Insert → Image** will place your text, plot PNG and selected example. Keep the vector PDF plot as a separate source for the report.
5. Save the editable file as `poster/ROB535_Poster.odp`. Use **File → Export As → Export as PDF**, then save `poster/ROB535_Poster.pdf`. Confirm its page size with `pdfinfo poster/ROB535_Poster.pdf`. [LibreOffice slide properties](https://help.libreoffice.org/latest/en-US/text/shared/01/05040200.html?DbPAR=IMPRESS)

| Proposal milestone | Work to finish |
|---|---|
| Dec 2–3 | Run the data/GPU checks, freeze thresholds, complete both evaluations and timing, and draft the poster in parallel |
| Dec 4 | Verify the course cutoff time, export PDF and submit |
| Dec 7 | Present the printed poster |
| Dec 8–11 | Finish the IEEE report, LaTeX source and repository documentation |

If a download or hardware check delays one dataset, mark the affected results as pending and clearly state the finished dataset, split size and run type. The deadline is a reason to start downloads and poster layout early. Keep the measured results tied to the completed experiments.

For a Canvas file submission:

1. Visit [U-M Canvas](https://canvas.umich.edu/), sign in with your U-M account and complete Duo if prompted.
2. Open **ROB 535 → Assignments**. Open the final project poster assignment and check its deadline, time zone, team submission rules, accepted file type and poster dimensions. Use the instructor's specified submission location if it differs.
3. Export the poster as a single PDF. Open the exported file. Check names, labels, figure readability and page size. `pdfinfo poster.pdf` can show the page size if you install `poppler-utils`.
4. Click **Start Assignment → File Upload**. Click **Upload File** or **Choose File**, select the exported poster PDF, then click **Submit Assignment**.
5. Reload the assignment, check the submitted filename and timestamp, and download the submitted copy to verify it. Follow any course-specific printing directions before Dec 7. [Canvas file upload guide](https://community.instructure.com/en/kb/articles/661219-how-do-i-upload-a-file-as-an-assignment-submission-in-canvas)

## 11. Recover from common problems

| Symptom | What to check |
|---|---|
| `rob535: command not found` | Enter the project root, activate `.venv`, then run `which rob535`. If it is absent, rerun the setup script. |
| `torch.cuda.is_available()` false | Check `nvidia-smi`, then `python -c 'import torch; print(torch.__version__, torch.version.cuda)'`. The pinned wheel should report CUDA 12.8. Use Ubuntu's driver check and reinstall via the script if you installed a CPU wheel. |
| CUDA works in doctor but model export fails | Check the first error from `rob535 export`, the GPU memory in `nvidia-smi`, and `python -m pip check`. Close applications using the GPU and retry. Keep the full error text if it persists. |
| Export interrupted after one TorchScript file | Move the project `models/` directory aside to a uniquely named backup and rerun `rob535 export`. Keep any completed run and its original artifacts together. |
| BDD catalog errors | Use step 5C if Detection 2020 data are unavailable. Keep the release fixed during the study. |
| Image missing, wrong final count or parse error | Confirm that the selected image and label sets use the intended ZIPs. Verify the image name and split inside the archive and repeat extraction if needed. A correct setup has 10,000 BDD val and 8,334 Bosch test labels. |
| Calibration is stale or an old run belongs to a different protocol | Check the code, manifests, model hashes, GPU validation and settings against the run. To change the study, preserve the existing results and start a fresh run. |
| Interrupted inference or timing | Rerun the exact command. Completed dataset/setting/repeat outputs are reused. The partially written unit is rerun. Run one GPU process at a time. |
| Poster deadline is approaching | Run each dataset independently. Use `rob535 report --dataset bosch` or `--dataset bdd` for a documented completed subset. Keep the chart captions and abstract aligned with what finished. |
| Git `origin` already exists | Check `git remote -v`. If the URL is the intended repository, push to the existing remote. If it is wrong, use `git remote set-url origin CORRECT_HTTPS_URL`. |
| GitHub `Repository not found` on private repo | Verify the URL, `gh auth status`, and collaborator invitation. Run `gh auth setup-git` under the correct account. |

## Verification included in the starter

`python -m pytest -q` checks geometry, tile padding and merging, one-to-one matching, AP50 against pycocotools, annotation parsing and a complete CLI workflow with synthetic predictions. The actual YOLOv10-S checkpoint and all three TorchScript exports were also checked on CPU with two real Bosch images. The Berkeley train/validation annotations and Bosch YAMLs were parsed and checked for split counts. Refer to `reports/VERIFICATION.md` for scope. Laptop CUDA timing and accuracy results are generated only when you run the real study.
