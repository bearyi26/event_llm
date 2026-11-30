# from pathlib import Path
# from collections import Counter
# import random
# import numpy as np

# root = Path("../datasets/event_npy")

# files = sorted(root.rglob("*.npy"))
# rng = random.Random(42)

# samples = rng.sample(
#     files, min(10000, len(files))
# )

# max_x = -1
# max_y = -1
# sizes = Counter()
# violations = []

# for path in samples:
#     events = np.load(path, allow_pickle=True).item()

#     x = np.asarray(events["x"])
#     y = np.asarray(events["y"])

#     if x.size == 0:
#         continue

#     w = int(x.max()) + 1
#     h = int(y.max()) + 1

#     max_x = max(max_x, int(x.max()))
#     max_y = max(max_y, int(y.max()))

#     sizes[(w, h)] += 1

#     if x.min() < 0 or y.min() < 0 or w > 640 or h > 480:
#         violations.append((str(path), w, h))

# print("Total files:", len(files))
# print("Sampled files:", len(samples))

# print("Global observed max x:", max_x)
# print("Global observed max y:", max_y)

# print("Most common observed dimensions:")
# for size, count in sizes.most_common(20):
#     print(size, count)

# print("Files outside 640x480:", len(violations))
# print(violations[:10])


from pathlib import Path
from collections import Counter
import random
import numpy as np

root = Path("../datasets/event_npy")

files = sorted(root.rglob("*.npy"))
assert files, "No event files found"

samples = random.Random(42).sample(
    files, min(1000, len(files))
)

polarity_counts = Counter()
file_patterns = Counter()
positive_ratios = []

for path in samples:
    events = np.load(path, allow_pickle=True).item()
    p = np.asarray(events["p"]).reshape(-1)

    values, counts = np.unique(p, return_counts=True)

    file_patterns[tuple(values.tolist())] += 1

    for value, count in zip(values, counts):
        polarity_counts[value.item()] += int(count)

    positive_ratios.append(np.mean(p == 1))

print("Sampled files:", len(samples))

print("\nPolarity distribution:")
for value, count in sorted(polarity_counts.items()):
    print(value, count)

print("\nPer-file polarity patterns:")
print(file_patterns)

print("\nPositive event ratio percentiles:")
for q in [0, 5, 25, 50, 75, 95, 100]:
    print(f"P{q}: {np.percentile(positive_ratios, q):.4f}")