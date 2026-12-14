# E-RAFT: Dense Optical Flow from Event Cameras

<p align="center">
  <a href="https://youtu.be/dN8fl7-XfNw">
    <img src="http://rpg.ifi.uzh.ch/eraft/eraft_thumbnail_play.png" alt="E-RAFT" width="400"/>
  </a>
</p>

This is the code for the paper **E-RAFT: Dense Optical Flow from Event Cameras** by [Mathias Gehrig](https://magehrig.github.io/), Mario Millhäusler, [Daniel Gehrig](https://danielgehrig18.github.io/) and [Davide Scaramuzza](http://rpg.ifi.uzh.ch/people_scaramuzza.html).

We also introduce DSEC-Flow ([download here](https://dsec.ifi.uzh.ch/dsec-datasets/download/)), the optical flow extension of the [DSEC](https://dsec.ifi.uzh.ch/) dataset. We are also hosting an automatic evaluation server and a [public benchmark](https://dsec.ifi.uzh.ch/uzh/dsec-flow-optical-flow-benchmark/)!

Visit our [project webpage](http://rpg.ifi.uzh.ch/ERAFT.html) or download the paper directly [here](https://dsec.ifi.uzh.ch/wp-content/uploads/2021/10/eraft_3dv.pdf) for more details.
If you use any of this code, please cite the following publication:

```bibtex
@InProceedings{Gehrig3dv2021,
  author = {Mathias Gehrig and Mario Millh\"ausler and Daniel Gehrig and Davide Scaramuzza},
  title = {E-RAFT: Dense Optical Flow from Event Cameras},
  booktitle = {International Conference on 3D Vision (3DV)},
  year = {2021}
}
```

## Download

Download the network checkpoints and place them in the folder ```checkpoints/```:


[Checkpoint trained on DSEC](https://download.ifi.uzh.ch/rpg/ERAFT/checkpoints/dsec.tar)

[Checkpoint trained on MVSEC 20 Hz](https://download.ifi.uzh.ch/rpg/ERAFT/checkpoints/mvsec_20.tar)

[Checkpoint trained on MVSEC 45 Hz](https://download.ifi.uzh.ch/rpg/ERAFT/checkpoints/mvsec_45.tar)


## Installation
Please install [conda](https://www.anaconda.com/download).
Then, create new conda environment with python3.7 and all dependencies by running
```
conda env create --file environment.yml
```

## Datasets
### DSEC
The DSEC dataset for optical flow can be downloaded [here](https://dsec.ifi.uzh.ch/dsec-datasets/download/).
We prepared a script [download_dsec_test.py](download_dsec_test.py) for your convenience.
It downloads the dataset directly into the `OUTPUT_DIRECTORY` with the expected directory structure.
```python
download_dsec_test.py OUTPUT_DIRECTORY
```

### MVSEC
To use the MVSEC dataset for our approach, it needs to be pre-processed into the right format. For your convenience, we provide the pre-processed dataset here:

[MVSEC Outdoor Day 1 for 20 Hz evaluation](https://download.ifi.uzh.ch/rpg/ERAFT/datasets/mvsec_outdoor_day_1_20Hz.tar)

[MVSEC Outdoor Day 1 for 45 Hz evaluation](https://download.ifi.uzh.ch/rpg/ERAFT/datasets/mvsec_outdoor_day_1_45Hz.tar)

## Experiments
### MVSEC 20 Hz weights on DSEC voxels (this local snapshot)

This snapshot contains the network and NumPy event preprocessing, but not the
official `main.py` or HDF5 dataset loader. The restored
[`config/dsec_standard.json`](https://github.com/uzh-rpg/E-RAFT/blob/main/config/dsec_standard.json)
matches the official Standard configuration. `config/dsec_mvsec20.json` changes
only its experiment name and checkpoint path.

Place the official MVSEC 20 Hz checkpoint linked above at
`checkpoints/mvsec_20.tar` (it is not bundled here). From this directory:

```python
import numpy as np
import torch
from inference import load_model, bidirectional_flow

device = "cuda"
model = load_model(device=device)
history = torch.from_numpy(np.load("history.npy")).float().unsqueeze(0).to(device)
current = torch.from_numpy(np.load("current.npy")).float().unsqueeze(0).to(device)
forward, backward = bidirectional_flow(model, history, current)
# Each output: [1, 2, 480, 640], displacement in pixels.
```

Each `.npy` input must already be a normalized `[15, 480, 640]` event voxel.
Retained `mvsec_voxel.py` loads NumPy raw events `[t, x, y, p]` and constructs
15-bin voxels at 480 x 640, retaining signed polarity, trilinear accumulation
and normalization over nonzero entries. Supply rectified DSEC coordinates as
before; this NumPy helper does not perform HDF5 loading or rectification.
For already prepared voxels, no additional normalization, resize or crop is
applied. Arbitrary event windows can also be passed directly to
`events_to_voxel_grid(x, y, p, t)`; the flow API imposes no timestamp interval.

The model is strictly loaded, frozen and placed in evaluation mode. Both
directions share its parameters and each uses 12 iterations with
`flow_init=None`. Backward flow swaps the input voxels without reversing bins
or polarity. There is no warm start or flow chaining. The obsolete fixed-frame
scripts `inference_npy.py` and `batch_inference_scene.py` have been removed;
the original network code and checkpoints are retained.

The upstream evaluation commands below are retained for reference and require
the full official repository; they are not entry points in this local snapshot.

### DSEC Dataset
For the evaluation of our method with warm-starting, execute the following command:
```
python3 main.py --path <path_to_dataset>
```
For the evaluation of our method **without** warm-starting, execute the following command:
```
python3 main.py --path <path_to_dataset> --type standard
```
### MVSEC Dataset
For the evaluation of our method with warm-starting, trained on 20Hz MVSEC data, execute the following command:
```
python3 main.py --path <path_to_dataset> --dataset mvsec --frequency 20
```
For the evaluation of our method with warm-starting, trained on 45Hz MVSEC data, execute the following command:
```
python3 main.py --path <path_to_dataset> --dataset mvsec --frequency 45
```

### Arguments
```--path``` : Path where you stored the dataset

```--dataset``` : Which dataset to use: ([dsec]/mvsec)

```--type``` : Evaluation type ([warm_start]/standard)

```--frequency``` : Evaluation frequency of MVSEC dataset ([20]/45) Hz

```--visualize``` : Provide this argument s.t. DSEC results are visualized. MVSEC experiments are always visualized.

```--num_workers``` : How many sub-processes to use for data loading (default=0)
