import faiss
import numpy as np


class FaissIndex:
    def __init__(self, dim: int, nlist: int = 10):
        self.dim = dim
        self.nlist = nlist

        quantizer = faiss.IndexFlatIP(dim)
        self.index = faiss.IndexIVFFlat(
            quantizer,
            dim,
            nlist,
            faiss.METRIC_INNER_PRODUCT
        )

        self.id_map = []
        self.trained = False
        self.train_buffer = []

    def add(self, vectors: np.ndarray, token_ids: np.ndarray):
        """
        Add vectors to the index.
        If index is not trained yet, buffer vectors and train once we have >= nlist samples.
        """
        if not self.trained:
            self.train_buffer.append(vectors)
            self.id_map.extend(token_ids.tolist())

            total = sum(v.shape[0] for v in self.train_buffer)
            if total >= self.nlist:
                train_data = np.vstack(self.train_buffer)
                self.index.train(train_data)
                self.index.add(train_data)
                self.trained = True
                self.train_buffer = []
        else:
            self.index.add(vectors)
            self.id_map.extend(token_ids.tolist())

    def is_ready(self) -> bool:
        return self.trained

    def search(self, query_vectors: np.ndarray, topk: int, nprobe: int = 1):
        """
        Search with a caller-provided nprobe (controls speed/recall).
        """
        if not self.trained:
            return [[] for _ in range(len(query_vectors))], [[]]

        # clamp
        nprobe = int(max(1, min(nprobe, self.nlist)))
        self.index.nprobe = nprobe

        scores, idxs = self.index.search(query_vectors, topk)

        token_ids = []
        for row in idxs:
            token_ids.append([self.id_map[i] for i in row if 0 <= i < len(self.id_map)])

        return token_ids, scores
