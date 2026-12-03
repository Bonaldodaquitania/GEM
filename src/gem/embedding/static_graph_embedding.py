from abc import ABCMeta, ABC, abstractmethod
from typing import ClassVar, LiteralString
import jax.numpy as jnp


class StaticGraphEmbedding(ABC):
    __metaclass__ = ABCMeta
    _max_iter: ClassVar[int] = 10000
    _eta: ClassVar[float] = 1e-4
    _regu: ClassVar[float] = 1.0
    _eps: ClassVar[float] = 1e-6
    _precision: ClassVar[str] = "float32"
    _hyper_params: ClassVar[dict] = {}
    _seed: ClassVar[int|None] = None
    _patience: ClassVar[int] = 10000
    _win: ClassVar[int] = 10
    _mode: ClassVar[LiteralString] = 'rel'

    def __init__(self, *args, **kwargs):
        """Initialize the Embedding class
        """
        self._method_name = None
        self._node_num = 0
        self._d = 2
        self._X = None
        self._losses = None
        self._min_loss = 1.0
        self._n_iter = 0
        self.hyper_params.update(kwargs)
        for key in self.hyper_params:
            self.__setattr__(f'_{key}', self.hyper_params[key])
        for dictionary in args:
            for key in dictionary:
                self.__setattr__(f'_{key}', dictionary[key])

    @property
    def hyper_params(self)->dict:
        """ Returns the dictionary containning the hyper paramaters.

        Returns:
            Hyperparameters dictionary
        """
        return self._hyper_params

    def get_method_name(self)->str:
        """ Returns the name for the embedding method

        Return:
            The name of embedding
        """
        if self._method_name is None:
            raise ValueError("invalid method 'None'")
        return self._method_name

    def get_method_summary(self)->str:
        """ Returns the summary for the embedding include method name and paramater setting

        Return:
            A summary string of the method
        """

        return f'{self._method_name} {self._d}'

    def get_embedding(self)->jnp.ndarray:
        """ Returns the learnt embedding

        Return:
            A jax.numpy array of size #nodes * d
        """
        if self._X is None:
            raise ValueError("Embedding not learned yet")
        return self._X

    def get_reconstructed_adj(self, X=None, node_l=None)->jnp.ndarray:
        """Compute the adjacency matrix from the learned embedding

        Returns:
            A numpy array of size #nodes * #nodes containing the reconstructed adjacency matrix.
        """
        if X is not None:
            node_num = X.shape[0]
            self._X = X
        else:
            node_num = self._node_num
        adj_mtx_r = jnp.zeros((node_num, node_num))
        for v_i in range(node_num):
            for v_j in range(node_num):
                if v_i == v_j:
                    continue
                adj_mtx_r[v_i, v_j] = self.get_edge_weight(v_i, v_j)
        return adj_mtx_r

    @abstractmethod
    def learn_embedding(self, graph):
        """Learning the graph embedding from the adjcency matrix.

        Args:
            graph: the graph to embed in networkx DiGraph format
        """

    @abstractmethod
    def get_edge_weight(self, i, j):
        """Compute the weight for edge between node i and node j

        Args:
            i, j: two node id in the graph for embedding
        Returns:
            A single number represent the weight of edge between node i and node j

        """

    def get_losses(self):
        """ Return the training losses history.
        
        Returns:
            An array of floats of lenght equal to the number of iterations.
        """
        return self._losses
    
    def get_min_loss(self)->float:
        """ Return the minimum loss relative to the embeddings.
        
        Returns:
            A float with the value of the minimum training loss.
        """
        return self._min_loss
