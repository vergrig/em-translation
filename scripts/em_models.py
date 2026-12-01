from abc import ABC, abstractmethod
from itertools import product
from typing import List, Tuple
from time import time
import sys 


import numpy as np

from scripts.process_xml import TokenizedSentencePair


class BaseAligner(ABC):
    """
    Describes a public interface for word alignment models.
    """

    @abstractmethod
    def fit(self, parallel_corpus: List[TokenizedSentencePair]):
        """
        Estimate alignment model parameters from a collection of parallel sentences.
        Args:
            parallel_corpus: list of sentences with translations, given as numpy arrays of vocabulary indices
        Returns:
        """
        pass

    @abstractmethod
    def align(self, sentences: List[TokenizedSentencePair]) -> List[List[Tuple[int, int]]]:
        """
        Given a list of tokenized sentences, predict alignments of source and target words.
        Args:
            sentences: list of sentences with translations, given as numpy arrays of vocabulary indices
        Returns:
            alignments: list of alignments for each sentence pair, i.e. lists of tuples (source_pos, target_pos).
            Alignment positions in sentences start from 1.
        """
        pass


class DiceAligner(BaseAligner):
    def __init__(self, num_source_words: int, num_target_words: int, threshold=0.5):
        self.cooc = np.zeros((num_source_words, num_target_words), dtype=np.uint32)
        self.dice_scores = None
        self.threshold = threshold

    def fit(self, parallel_corpus):
        self.cooc.fill(0)
        for sentence in parallel_corpus:
            # using np.unique, because we add 1 only once for a pair of words for each sentence
            for source_token in np.unique(sentence.source_tokens):
                for target_token in np.unique(sentence.target_tokens):
                    self.cooc[source_token, target_token] += 1
    
        totals = (
            self.cooc.sum(axis=0, keepdims=True)
            + self.cooc.sum(axis=1, keepdims=True)
        )
        
        self.dice_scores = np.divide(
            2 * self.cooc.astype(np.float32),
            totals,
            out=np.zeros(self.cooc.shape, dtype=np.float32),
            where=totals > 0,
        )
        
    def align(self, sentences):
        result = []
        for sentence in sentences:
            alignment = []
            for (i, source_token), (j, target_token) in product(
                    enumerate(sentence.source_tokens, 1),
                    enumerate(sentence.target_tokens, 1)):
                if self.dice_scores[source_token, target_token] > self.threshold:
                    alignment.append((i, j))
            result.append(alignment)
        return result
        


class WordAligner(BaseAligner):
    def __init__(self, num_source_words, num_target_words, num_iters):
        self.num_source_words = num_source_words
        self.num_target_words = num_target_words
        self.translation_probs = np.full((num_source_words, num_target_words), 1 / num_target_words, dtype=np.float32)
        self.num_iters = num_iters



    def _e_step(self, 
                parallel_corpus: List[TokenizedSentencePair]
               ) -> List[np.ndarray]:
        posteriors = []
    
        for pair in parallel_corpus:
            translate = self.translation_probs[np.ix_(
                pair.source_tokens, pair.target_tokens
            )]
    
            totals = translate.sum(axis=0, keepdims=True)
    
            if np.any(totals == 0):
                raise ValueError("A target token has no possible alignment.")
    
            posteriors.append(translate / totals)
    
        return posteriors



    def _m_step(self,
                parallel_corpus: List[TokenizedSentencePair],
                posteriors: List[np.ndarray],
               ) -> float:
            
        self.translation_probs.fill(0)
    
        for pair, posterior in zip(parallel_corpus, posteriors):
            np.add.at(
                self.translation_probs,
                np.ix_(pair.source_tokens, pair.target_tokens),
                posterior,
            )
    
        totals = self.translation_probs.sum(axis=1, keepdims=True)
    
        np.divide(
            self.translation_probs,
            totals,
            out=self.translation_probs,
            where=totals > 0,
        )
    
        self.translation_probs[totals[:, 0] == 0] = (
            1 / self.num_target_words
        )
    
        return self._compute_elbo(parallel_corpus, posteriors)


    def _compute_elbo(self,
                      parallel_corpus: List[TokenizedSentencePair],
                      posteriors: List[np.ndarray]
                     ) -> float:
    
        elbo = 0.0
    
        for pair, posterior in zip(parallel_corpus, posteriors):
            translate = self.translation_probs[
                np.ix_(pair.source_tokens, pair.target_tokens)
            ]
    
            positive = posterior > 0
            q = posterior[positive]
            theta = translate[positive]
    
            elbo += np.sum(
                q * (
                    np.log(theta)
                    - np.log(q)
                    - np.log(len(pair.source_tokens))
                )
            )
    
        return float(elbo)


    def fit(self, parallel_corpus):
        history = []
        eps = 1e-7

        start_t = time()

        for i in range(self.num_iters):
            print("Iter ", i, ", Time elapsed %.3f" %(time() - start_t), ';', sep='')
            posteriors = self._e_step(parallel_corpus)
            elbo = self._m_step(parallel_corpus, posteriors)
            history.append(elbo)

            if len(history) > 1 and history[-1] < history[-2] - eps:
                print("Warning: ELBO decreased.")

        return history


    def align(self, sentences):

        all_aligns = []
        
        for pair in sentences:
            source = pair.source_tokens
            target = pair.target_tokens
            len_s = len(source)
            len_t = len(target)

            cur_aligns = []

            for t_ind in range(len_t):
                t = target[t_ind]
                max_prob = (0, -1)

                for s_ind in range(len_s):
                    s = source[s_ind]

                    max_prob = max(max_prob, (self.translation_probs[s][t], s_ind))

                cur_aligns.append((max_prob[1] + 1, t_ind + 1))

            all_aligns.append(cur_aligns)

        return all_aligns

