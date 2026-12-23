# Synthetic satellite scenes

Farmland and a container port, written as Python and rendered in Blender, scored against real aerial images and against samples from [FlowSat](https://github.com/dsp81/flowsat-satellite-image).

Site: https://nipunbatra.github.io/satellite-scenes/

`index.html` is the site. It needs no build step. `./deploy.sh` sends it to the `gh-pages` branch.

## Run

```bash
pip install bpy==5.3.1 numpy scipy opencv-python-headless torch torchvision   # bpy 5.3.1 needs Python 3.13
mkdir -p renders
OUT=renders python src/fields.py 0.6 7 12        # farmland: version, seed, samples
OUT=renders PSEED=2 python src/port.py 0.6 - 16 wide   # port: seed, version, resolutions or -, samples, wide view
```

Each run writes reflectance (`.npy`) and labels (`.json`). `src/sensor.py` turns reflectance into an image.

For scoring:

```bash
git clone https://github.com/dsp81/flowsat-satellite-image
curl -L -o src/inception.pth https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth
curl -L -o src/pf_inception.py https://raw.githubusercontent.com/mseitzer/pytorch-fid/master/src/pytorch_fid/inception.py
python src/safe_weights.py src/inception.pth src/inception.npz
VIEW=307.2 OUT=renders python src/farm.py 7 1024 40 && cp /tmp/farm_7.npy renders/farm_v0.1.npy && cp /tmp/farm_7_E.npy renders/farm_v0.1_E.npy
python src/ladder.py                              # after rendering all versions and seeds
```

## Labels

`[class, x, y, length, width, angle]`, in metres east and north of the image centre and radians anticlockwise from east.

## Images

Real scenes in `real/` are USDA NAIP aerial images, exported from the USGS National Map. They are in the public domain. FlowSat samples are from its repository (MIT licence).
