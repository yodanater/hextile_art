# hextiler2 — Inspired for Bitcraft art by yodanater :)

A minimal README to create a Python virtual environment named `uv` and run `hextiler2.py` .

## Prerequisites
- Python 3.12 installed and on PATH
- Git (optional)
- Terminal (PowerShell, CMD or Bash)

## Setup (Windows PowerShell)
1. git clone repo
2. Create the virtual environment named `uv`:
```powershell
pip install uv
uv venv .venv
```
3. Activate the virtual environment:
```powershell
# PowerShell
.venv\Scripts\Activate.ps1

# or CMD
.venv\Scripts\activate.bat
```
4. Upgrade uv and install project dependencies:
```powershell
uv sync
```

## Run hextiler2.py
### Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--image_path` | Path to the input image | `image.png` |
| `--output_path` | Save path to the output image | `output.png` |
| `--hex_size` | Size of the hexagons in the output image | `20` |
| `--n_colors` | Number of colors in the palette | `12` |
| `--contrast_weight` | Weight for contrast enhancement | `0.6` |
| `--smoothing_passes` | Number of smoothing passes | `2` |
| `--enhance_contrast` | Enhance contrast of the output image | `True` |

From the activated `uv` environment and inside the main folder:
```bash
python hex_tiler2.py --image_path "input_images/blue_dragon_head.png" --output_path "output_images/output.png" --hex_size 5 --n_colors 8 --contrast_weight 0.3 --smoothing_passes 2
```