ROB 535 Traffic Light Detection Experiment
Reproduction Guide
Overview

This guide explains how to set up and reproduce the traffic light detection experiment using YOLOv10-S.

The objective is to compare five different input configurations and determine which detects the most small traffic lights while maintaining:

At least 90% precision.
A 95th-percentile inference latency of 50 ms or less.

Follow the steps in order to reproduce the experiment and generate the results.

1. Set Up Ubuntu
Step 1: Start Ubuntu
Boot the laptop into Ubuntu 24.04.
Connect to the internet.
Plug in the laptop.
Make sure you have at least 70 GB of free storage.
Step 2: Check the NVIDIA GPU

Open Terminal using Ctrl + Alt + T.

Run:

bash
cat /etc/os-release
python3 --version
df -h "$HOME"
nvidia-smi


Check that Ubuntu is version 24.04, Python is version 3.12, and the NVIDIA GPU is detected.

If nvidia-smi does not work, install the recommended NVIDIA driver:

bash
sudo apt update
sudo apt install -y ubuntu-drivers-common
ubuntu-drivers devices
sudo ubuntu-drivers install
sudo reboot


After restarting, check again:

bash
nvidia-smi

Step 3: Install system packages

Run:

bash
sudo apt update

sudo apt install -y git gh curl unzip python3-venv python3-pip libgl1 libglib2.0-0t64 ubuntu-drivers-common tmux


Open Settings → Power and disable automatic suspend while plugged in.

2. Download the Project

Download ROB535_Ubuntu_Project.zip from the provided project files.

Extract it:

bash
mkdir -p "$HOME/rob535"

unzip -n "$HOME/Downloads/ROB535_Ubuntu_Project.zip" -d "$HOME/rob535"

cd "$HOME/rob535/rob535-yolov10"


All remaining commands should be run from this project directory.

3. Install the Python Environment

Run:

bash
bash scripts/setup_ubuntu.sh


Activate the environment:

bash
source .venv/bin/activate


Check that the installation works:

bash
rob535 doctor


Then run the project tests:

bash
python -m pytest -q


The GPU check should display:

CUDA smoke test passed

Whenever you open a new Terminal window, activate the environment again:

bash
cd "$HOME/rob535/rob535-yolov10"
source .venv/bin/activate

4. Download the Datasets

The experiment uses two datasets:

Bosch Small Traffic Lights
BDD100K
4.1 Bosch Dataset

The Bosch dataset contains:

1,000 development images.
8,334 test images.

Download automatically:

bash
rob535 download bosch


If the automatic download fails, download the following files manually from the Bosch dataset page:

dataset_train_rgb.zip
dataset_test_rgb.zip

Move both files into:

data/archives/bosch/

Then extract:

bash
rob535 extract bosch

4.2 BDD100K Dataset

The BDD100K dataset contains:

1,000 development images.
10,000 validation images.

Download automatically:

bash
rob535 download bdd


If the automatic download fails:

Open the BDD100K download instructions.
Open the ETH download page.
Download the 100K Images training and validation archives.
Download the Detection 2020 Labels training and validation archives.
Place the downloaded ZIP files in data/archives/bdd/.

Extract the files:

bash
rob535 extract bdd


If the ETH server is unavailable, use the Berkeley alternative:

bash
rob535 download bdd --bdd-release berkeley


Or download the Berkeley archives manually and run:

bash
rob535 extract bdd --bdd-release berkeley


Important: Use the same BDD100K annotation release throughout the experiment. Do not switch between Detection 2020 and Berkeley annotations after starting.

5. Prepare the Datasets

Prepare Bosch:

bash
rob535 prepare bosch


Prepare BDD100K using Detection 2020:

bash
rob535 prepare bdd


If using Berkeley annotations:

bash
rob535 prepare bdd --bdd-release berkeley


Check the number of images:

bash
wc -l data/manifests/*.jsonl


Expected counts:

Dataset	Images
BDD100K Development	1,000
BDD100K Validation	10,000
Bosch Development	1,000
Bosch Test	8,334

Check the annotations:

bash
rob535 audit bosch --count 20

rob535 audit bdd --count 20


Open the audit images:

bash
xdg-open results/audit


Check that the bounding boxes correctly surround the traffic lights.

6. Export and Validate the Model

Export the pretrained YOLOv10-S model:

bash
rob535 export


This creates the model files required for the experiment.

Validate the model on the GPU:

bash
rob535 validate --dataset bosch --count 5


If Bosch is not ready, use:

bash
rob535 validate --dataset bdd --count 5


Wait for validation to finish successfully before continuing.

7. Run a Small Test

Before running the full experiment, test the model on a smaller number of images.

Run:

bash
rob535 infer --dataset all --split dev --limit 100


This tests all five configurations on up to 100 development images from each dataset.

If the command finishes without errors, continue.

8. Run the Full Experiment

The experiment compares five configurations:

Configuration	Description
F640	Full image resized to 640 pixels
F960	Full image resized to 960 pixels
F1280	Full image resized to 1280 pixels
T0	Four 640 × 640 image tiles
T20	Six overlapping 640 × 640 image tiles
Step 1: Generate Development Predictions

Run:

bash
rob535 infer --dataset all --split dev


Then generate the confidence thresholds:

bash
rob535 calibrate --dataset all


These thresholds are calculated using development images.

Do not change the generated calibration files after this step.

Step 2: Run the Final Accuracy Evaluation

Run:

bash
rob535 infer --dataset all --split final


Then:

bash
rob535 evaluate --dataset all


This evaluates all five configurations on the final Bosch and BDD100K images.

Step 3: Run the Timing Experiment

First, run a small timing test:

bash
time rob535 benchmark --dataset all --limit 100


Then run the full timing experiment:

bash
time rob535 benchmark --dataset all


This measures the processing time for every configuration across the final datasets.

The full experiment measures every image three times per configuration, so it may take several hours.

Keep the laptop plugged in and avoid running other GPU-intensive applications.

Step 4: Generate the Final Results

After the accuracy and timing experiments finish, run:

bash
rob535 report --dataset all


This generates the final reports and comparison graphs.

If only one dataset is available, replace --dataset all with either --dataset bosch or --dataset bdd.

9. View and Understand the Results

Open the reports folder:

bash
xdg-open reports


The main output files are:

File	Description
accuracy_bdd.csv	BDD100K accuracy results
accuracy_bosch.csv	Bosch accuracy results
summary.csv	Combined accuracy and timing results
run_metadata.json	Experiment and hardware information
recall_latency.pdf	Recall versus latency graph
recall_by_setting.pdf	Recall comparison between configurations

You can also generate example predictions:

bash
rob535 examples bosch --index 0

rob535 examples bdd --index 0


View them:

bash
xdg-open results/examples

Important Measurements

When comparing the five configurations, focus on:

Small-light recall: Percentage of small traffic lights successfully detected.
Precision: Percentage of predicted traffic lights that are correct.
AP50: Overall detection accuracy at an IoU threshold of 0.50.
FP per image: Average number of false detections per image.
Median latency: Typical processing time per image.
P95 latency: Time within which 95% of images are processed.

The best configuration should achieve the highest small-light recall while maintaining at least 90% precision and a P95 latency of 50 ms or less.

If no configuration meets both requirements, report that clearly.

10. Troubleshooting
Problem	Solution
rob535: command not found	Navigate to the project folder and activate .venv.
NVIDIA GPU not detected	Check the NVIDIA driver using nvidia-smi.
CUDA is not working	Run rob535 doctor and check the PyTorch installation.
Model export fails	Check GPU memory and rerun rob535 export.
Dataset download fails	Download the dataset ZIP files manually.
BDD100K download fails	Use the Berkeley alternative.
Images are missing	Check that the correct archives were downloaded and extracted.
Experiment stops	Rerun the same command. Completed outputs are reused where possible.
11. Final Reproduction Checklist

Before considering the experiment complete, verify that:

Ubuntu and the NVIDIA driver are working.
Python environment is installed.
Bosch dataset is downloaded and prepared.
BDD100K dataset is downloaded and prepared.
Dataset annotations have been checked.
YOLOv10-S model has been exported.
GPU validation has succeeded.
Small test run has completed successfully.
Development confidence thresholds have been generated.
Final accuracy evaluation has completed.
Full timing experiment has completed.
Final reports and graphs have been generated.

Note: Keep the calibration files, model exports, dataset manifests and experiment results together. These files contain information needed to reproduce and verify the experiment.
