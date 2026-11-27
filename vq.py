# vq.py - vector quantization part (LBG with splitting)
# gets blocks from image_processor, gives codebook + indices to file_handler
#
# notes (from lecture 8):
# - distance is manhattan like the example (euclidean also works)
# - first codeword = average of all blocks
# - split: number with fraction -> floor and ceil, whole number -> -1 and +1
# - if two codewords are at the same distance, take the smaller index
# - blocks must be flat lists, decode gives flat lists back

import math


def _flatten(block):
    # make sure the block is a flat list of numbers
    flat = []
    for v in block:
        if hasattr(v, "__iter__"):
            flat.extend(_flatten(v))
        else:
            flat.append(float(v))
    return flat


def _nearest_index(vector, codewords, metric):
    # index of the closest codeword (first one wins if equal)
    best_index = 0
    best_dist = metric.distance(vector, codewords[0])
    for i in range(1, len(codewords)):
        d = metric.distance(vector, codewords[i])
        if d < best_dist:
            best_dist = d
            best_index = i
    return best_index


class DistanceMetric:
    # measures how far two vectors are from each other

    def __init__(self, mode="manhattan"):
        # mode is "manhattan" or "euclidean"
        if mode not in ("manhattan", "euclidean"):
            raise ValueError("mode must be 'manhattan' or 'euclidean'")
        self.mode = mode

    def distance(self, x, y):
        # distance between x and y (same length)
        if len(x) != len(y):
            raise ValueError("vectors must have the same length")
        if self.mode == "manhattan":
            return sum(abs(a - b) for a, b in zip(x, y))
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))


class LBGTrainer:
    # builds the codebook:
    # start with 1 codeword, split, assign blocks, average, repeat
    # until we have target_size codewords

    def __init__(self, target_size, metric, max_iterations=100,
                 round_codewords=True, refine_every_level=False):
        # target_size: how many codewords we want
        # metric: DistanceMetric object
        # max_iterations: stop the loop after this many tries (just in case)
        # round_codewords: round the final codewords to ints
        # refine_every_level: False = like the lecture example (loop until no
        #   change only at the last level), True = loop after every split
        if target_size < 1:
            raise ValueError("target_size must be at least 1")
        self.target_size = target_size
        self.metric = metric
        self.max_iterations = max_iterations
        self.round_codewords = round_codewords
        self.refine_every_level = refine_every_level
        self.codewords = []

    def train(self, blocks):
        # main function, returns the final codebook
        vectors = [_flatten(b) for b in blocks]
        if not vectors:
            raise ValueError("blocks is empty")
        dim = len(vectors[0])
        if any(len(v) != dim for v in vectors):
            raise ValueError("all blocks must have the same length")

        # first codeword = average of everything
        self.codewords = [[0.0] * dim]
        self.codewords = self.recompute_centroids(vectors, [0] * len(vectors))

        # keep splitting until we reach the size we want
        while len(self.codewords) < self.target_size:
            assignments = self.assign(vectors, self.codewords)
            to_split = self._pick_codewords_to_split(assignments)
            self.codewords = self.split(self.codewords, to_split)
            if self.refine_every_level or len(self.codewords) >= self.target_size:
                self._refine(vectors)
            else:
                self._single_pass(vectors)

        if self.round_codewords:
            self.codewords = [[int(math.floor(v + 0.5)) for v in cw]
                              for cw in self.codewords]
        return self.codewords

    def split(self, codewords, to_split=None):
        # every codeword becomes two (one lower, one higher)
        # to_split: indices to split, None means split all
        result = []
        for i, cw in enumerate(codewords):
            if to_split is not None and i not in to_split:
                result.append(list(cw))
                continue
            lower = []
            upper = []
            for v in cw:
                lo, hi = self._split_value(v)
                lower.append(lo)
                upper.append(hi)
            result.append(lower)
            result.append(upper)
        return result

    def assign(self, blocks, codewords):
        # for each block, the index of its nearest codeword
        return [_nearest_index(v, codewords, self.metric) for v in blocks]

    def recompute_centroids(self, blocks, assignments):
        # new codeword = average of the blocks assigned to it
        dim = len(self.codewords[0])
        sums = [[0.0] * dim for _ in self.codewords]
        counts = [0] * len(self.codewords)
        for vec, a in zip(blocks, assignments):
            counts[a] += 1
            for j in range(dim):
                sums[a][j] += vec[j]

        centroids = []
        for i, cw in enumerate(self.codewords):
            if counts[i] == 0:
                # nothing assigned, keep the old one
                centroids.append(list(cw))
            else:
                centroids.append([s / counts[i] for s in sums[i]])
        return centroids

    def has_converged(self, old_assignments, new_assignments):
        # True if nothing changed between two rounds
        if old_assignments is None or new_assignments is None:
            return False
        return list(old_assignments) == list(new_assignments)

    def _refine(self, vectors):
        # assign + average again and again until nothing changes
        assignments = self.assign(vectors, self.codewords)
        for _ in range(self.max_iterations):
            self.codewords = self.recompute_centroids(vectors, assignments)
            new_assignments = self.assign(vectors, self.codewords)
            done = self.has_converged(assignments, new_assignments)
            assignments = new_assignments
            if done:
                break

    def _single_pass(self, vectors):
        # only one assign + average
        assignments = self.assign(vectors, self.codewords)
        self.codewords = self.recompute_centroids(vectors, assignments)

    def _pick_codewords_to_split(self, assignments):
        # if doubling is fine, split all
        # if not, split only the ones with the most blocks
        current = len(self.codewords)
        remaining = self.target_size - current
        if remaining >= current:
            return None
        counts = [0] * current
        for a in assignments:
            counts[a] += 1
        order = sorted(range(current), key=lambda i: (-counts[i], i))
        return set(order[:remaining])

    @staticmethod
    def _split_value(v):
        # 6.9 -> (6, 7)   10 -> (9, 11)
        if float(v).is_integer():
            return v - 1, v + 1
        return math.floor(v), math.ceil(v)


class Encoder:
    # turns each block into the index of its nearest codeword

    def __init__(self, codebook, metric=None):
        # use the same metric as the trainer
        self.codebook = codebook
        self.metric = metric if metric is not None else DistanceMetric()

    def find_nearest(self, block):
        # index of the closest codeword for one block
        return _nearest_index(_flatten(block), self.codebook, self.metric)

    def encode(self, blocks):
        # list of indices, one for each block
        return [self.find_nearest(b) for b in blocks]


class Decoder:
    # turns indices back into blocks using the codebook

    def __init__(self, codebook):
        self.codebook = codebook

    def decode(self, indices):
        # list of blocks, one for each index
        blocks = []
        for i in indices:
            if i < 0 or i >= len(self.codebook):
                raise IndexError("index %d is not in the codebook" % i)
            blocks.append(list(self.codebook[i]))
        return blocks


# test with the lecture example: python vq.py
if __name__ == "__main__":
    demo_blocks = [
        [1, 2, 3, 4], [7, 9, 6, 6], [4, 11, 12, 12],
        [4, 9, 10, 10], [15, 14, 20, 18], [9, 9, 8, 8],
        [4, 3, 4, 5], [17, 16, 18, 18], [1, 4, 5, 6],
    ]
    metric = DistanceMetric("manhattan")
    codebook = LBGTrainer(4, metric).train(demo_blocks)
    indices = Encoder(codebook, metric).encode(demo_blocks)
    rebuilt = Decoder(codebook).decode(indices)
    errors = [(a - b) ** 2 for o, r in zip(demo_blocks, rebuilt) for a, b in zip(o, r)]
    print("codebook:", codebook)
    print("indices :", indices)
    print("MSE     :", sum(errors) / len(errors))
