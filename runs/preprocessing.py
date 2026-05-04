from ultralytics import YOLO
from pathlib import Path
import yaml

# Load dataset yaml
data_yaml = Path("C:/Users/ASHIRWAD PRATAPSINGH/Aircraft_AI/data.yaml")
with open(data_yaml) as f:
    data = yaml.safe_load(f)

# Print classes and dataset paths
print("Classes:", data["names"])
print("Train images:", len(list(Path(data["train"]).rglob("*.jpg"))))
print("Val images:", len(list(Path(data["val"]).rglob("*.jpg"))))

import os
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
from pathlib import Path

label_dir = "C:/Users/ASHIRWAD PRATAPSINGH/Downloads/Innovation Hangar v2.v1-aug.yolov9/train/labels"
counts = Counter()

# Collect counts from label files (expecting YOLO-format labels: class x y w h)
if not os.path.isdir(label_dir):
    print(f"Label directory not found: {label_dir}")
else:
    for file in os.listdir(label_dir):
        file_path = os.path.join(label_dir, file)
        if not os.path.isfile(file_path):
            continue
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    cls_id = int(line.split()[0])
                    counts[cls_id] += 1
                except Exception as e:
                    # robust to malformed lines
                    print(f"Skipping malformed line in {file}: {line!r} ({e})")

df = pd.DataFrame.from_dict(counts, orient='index', columns=['count'])

# If there are no labels, inform the user and exit
if df.empty:
    print("No labels found in label_dir — DataFrame is empty.")
    print("counts:", counts)
else:
    # Map numeric class ids to human-readable names if available from data.yaml
    names = data.get("names", []) if isinstance(data, dict) else []
    try:
        # ensure index is list of ints (or strings of ints)
        df.index = [names[int(i)] if 0 <= int(i) < len(names) else str(i) for i in df.index]
    except Exception:
        # fallback: string indices
        df.index = [str(i) for i in df.index]

    # Sort by count for easier visualization
    df = df.sort_values(by='count', ascending=False)
    print("Class counts:\n", df)

    # Plotting: save the figure and show it. df.plot by itself doesn't display a figure
    ax = df.plot(kind='bar', title='Class Distribution', ylabel='Instances', legend=False)
    plt.tight_layout()
    out_path = Path("class_distribution.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved class distribution plot to: {out_path.resolve()}")
    # Show the plot interactively (works in local GUI environments and notebooks)
    plt.show()
