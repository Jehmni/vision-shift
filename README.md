# Vision Shift

**What did the classifier actually learn?** A controlled PyTorch experiment separates shape recognition from a background shortcut. The images are generated locally. No photographs, patient data or pretrained weights are used.

[Training loop](experiment.py) · [Per-seed confusion matrices](results.json) · [Checks](test_experiment.py)

| Training backgrounds | Matched | Independent | Reversed |
| --- | ---: | ---: | ---: |
| Correlated with label | 100% | 49.87% | 0.07% |
| Randomised | 100% | 100% | 100% |

These are mean accuracies across three CPU runs, rounded from the per-seed counts. The first training strategy lets brightness identify the class perfectly. Both training strategies look equally good on an ordinary matched test split. Reversing the background exposes the shortcut.

## Design

Generate balanced 24 × 24 images containing either a disk or a square. Vary shape size, centre and sensor noise. Approximate area matching makes object area less informative. Keep the same held-out object and noise realisations across the three evaluation conditions, changing only the background.

For each seed (17, 29, 53), train two convolutional networks from the same initialisation on 1,024 samples for eight epochs. Use 512 held-out samples per condition. Rows in each confusion matrix denote true class and columns denote prediction. Disk is index zero.

## Reproduce

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install "numpy>=2.2,<3"
python experiment.py
python -m unittest discover -v
```

Python 3.13 with CPU PyTorch 2.9.1 produced the checked-in results. Rerunning replaces `results.json`. Hardware and library versions can change the exact counts. The tests check the intervention, network output shape and reported accuracy arithmetic.

## What the result permits

Randomising one known cue worked on this small generator. A perfect score here says little about real photographs. The generator covers two simple shapes and a narrow range of backgrounds. Some drawings can recur across splits. The next test would hold out an entire rendering process, vary contrast separately from brightness and compare multiple nuisance factors.

[Engineering profile](https://github.com/Jehmni)
