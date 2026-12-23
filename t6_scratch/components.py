"""T6 - connected components labeling from scratch using NumPy only."""
import numpy as np


def connected_components(mask, connectivity=8):
    mask = np.asarray(mask) != 0
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    next_label = 1
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            neighbors = []
            if x > 0 and mask[y, x - 1]:
                neighbors.append(labels[y, x - 1])
            if y > 0:
                if mask[y - 1, x]:
                    neighbors.append(labels[y - 1, x])
                if connectivity == 8:
                    if x > 0 and mask[y - 1, x - 1]:
                        neighbors.append(labels[y - 1, x - 1])
                    if x + 1 < w and mask[y - 1, x + 1]:
                        neighbors.append(labels[y - 1, x + 1])
            if not neighbors:
                labels[y, x] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                root = min(find(n) for n in neighbors)
                labels[y, x] = root
                for n in neighbors:
                    union(n, root)

    remap, out, count = {}, np.zeros((h, w), dtype=np.int32), 0
    for y in range(h):
        for x in range(w):
            if labels[y, x]:
                root = find(labels[y, x])
                if root not in remap:
                    count += 1
                    remap[root] = count
                out[y, x] = remap[root]

    num = count + 1
    stats = np.zeros((num, 5), dtype=np.int32)
    centroids = np.zeros((num, 2), dtype=np.float64)
    stats[0] = [0, 0, w, h, int((out == 0).sum())]
    for y in range(h):
        for x in range(w):
            i = out[y, x]
            if i == 0:
                continue
            if stats[i, 4] == 0:
                stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3] = x, y, x, y
            else:
                stats[i, 0] = min(stats[i, 0], x)
                stats[i, 1] = min(stats[i, 1], y)
                stats[i, 2] = max(stats[i, 2], x)
                stats[i, 3] = max(stats[i, 3], y)
            stats[i, 4] += 1
            centroids[i, 0] += x
            centroids[i, 1] += y
    for i in range(1, num):
        x0, y0, x1, y1, area = stats[i]
        stats[i] = [x0, y0, x1 - x0 + 1, y1 - y0 + 1, area]
        centroids[i] /= area
    return num, out, stats, centroids
