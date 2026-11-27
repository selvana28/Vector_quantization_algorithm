import numpy as np


class DistanceMetric:
    def __init__(self, mode="manhattan"):
        self.mode = mode

    def distance(self, x, y):
        x = np.array(x)
        y = np.array(y)
        if self.mode == "manhattan":
            return np.sum(np.abs(x - y))
        return np.sqrt(np.sum((x - y) ** 2))

    def calculate_distances(self, blocks, codewords):
        blocks = np.asarray(blocks)
        codewords = np.asarray(codewords)

        distances = np.zeros((blocks.shape[0], codewords.shape[0]))

        for i in range(codewords.shape[0]):
            if self.mode == "manhattan":
                distances[:, i] = np.sum(np.abs(blocks - codewords[i]), axis=1)
            else:
                distances[:, i] = np.sqrt(np.sum((blocks - codewords[i]) ** 2, axis=1))

        return distances

class LBGTrainer:
    def __init__(self, target_size, metric, max_iterations=100, round_codewords=True, refine_every_level=False):
        self.target_size = target_size
        self.metric = metric
        self.max_iterations = max_iterations
        self.round_codewords = round_codewords
        self.refine_every_level = refine_every_level
        self.codewords = None

    def train(self, blocks):
        vectors = np.array(blocks, dtype=float)

        self.codewords = np.mean(vectors, axis=0, keepdims=True)

        while len(self.codewords) < self.target_size:
            assignments = self.assign(vectors, self.codewords)
            to_split = self._pick_codewords_to_split(assignments)
            self.codewords = self.split(self.codewords, to_split)

            if self.refine_every_level or len(self.codewords) >= self.target_size:
                self._refine(vectors)
            else:
                self._single_pass(vectors)

        if self.round_codewords:
            self.codewords = np.round(self.codewords).astype(int)

        return self.codewords

    def split(self, codewords, to_split=None):
        new_codewords = []
        for i, cw in enumerate(codewords):
            if to_split is not None and i not in to_split:
                new_codewords.append(cw)
                continue

            is_int = (cw == np.floor(cw))
            lower = np.where(is_int, cw - 1, np.floor(cw))
            upper = np.where(is_int, cw + 1, np.ceil(cw))

            new_codewords.append(lower)
            new_codewords.append(upper)
        return np.array(new_codewords)

    def assign(self, blocks, codewords):
        distances = self.metric.calculate_distances(blocks, codewords)
        return np.argmin(distances, axis=1)

    def recompute_centroids(self, blocks, assignments):
        new_codewords = np.zeros_like(self.codewords, dtype=float)
        for i in range(len(self.codewords)):
            cluster_points = blocks[assignments == i]
            if len(cluster_points) > 0:
                new_codewords[i] = np.mean(cluster_points, axis=0)
            else:
                new_codewords[i] = self.codewords[i]
        return new_codewords

    def has_converged(self, old_assignments, new_assignments):
        return np.array_equal(old_assignments, new_assignments)

    def _refine(self, vectors):
        assignments = self.assign(vectors, self.codewords)
        for _ in range(self.max_iterations):
            self.codewords = self.recompute_centroids(vectors, assignments)
            new_assignments = self.assign(vectors, self.codewords)
            if self.has_converged(assignments, new_assignments):
                break
            assignments = new_assignments

    def _single_pass(self, vectors):
        assignments = self.assign(vectors, self.codewords)
        self.codewords = self.recompute_centroids(vectors, assignments)

    def _pick_codewords_to_split(self, assignments):
        current = len(self.codewords)
        remaining = self.target_size - current
        if remaining >= current:
            return None

        counts = np.bincount(assignments, minlength=current)
        order = sorted(range(current), key=lambda i: (-counts[i], i))
        return set(order[:remaining])

class Encoder:
    def __init__(self, codebook, metric=None):
        self.codebook = np.array(codebook)
        self.metric = metric if metric is not None else DistanceMetric()

    def find_nearest(self, block):
        distances = self.metric.calculate_distances([block], self.codebook)
        return np.argmin(distances)

    def encode(self, blocks):
        distances = self.metric.calculate_distances(blocks, self.codebook)
        return np.argmin(distances, axis=1)

class Decoder:
    def __init__(self, codebook):
        self.codebook = np.array(codebook)

    def decode(self, indices):
        return self.codebook[indices]