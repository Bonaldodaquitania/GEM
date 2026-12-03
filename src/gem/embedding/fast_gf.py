from typing import ClassVar
import numpy as np
from numpy.random import randn
import networkx as nx
import scipy.sparse as sp
import jax
import jax.numpy as jnp

from gem.embedding.static_graph_embedding import StaticGraphEmbedding
# from fast_gem.utils import graph_util

SPARSE_FORMAT = "coo"

class GraphFactorization(StaticGraphEmbedding):

    """`Graph Factorization`_.
    Graph Factorization factorizes the adjacency matrix with regularization.

    Args:
        hyper_dict (object): Hyper parameters.
        kwargs (dict): keyword arguments, form updating the parameters

    Examples:
        >>> from gem.embedding.gf import GraphFactorization
        >>> edge_f = 'data/karate.edgelist'
        >>> G = graph_util.loadGraphFromEdgeListTxt(edge_f, directed=False)
        >>> G = G.to_directed()
        >>> res_pre = 'results/testKarate'
        >>> graph_util.print_graph_stats(G)
        >>> t1 = time()
        >>> embedding = GraphFactorization(2, 100000, 1 * 10**-4, 1.0)
        >>> embedding.learn_embedding(graph=G, edge_f=None,
                                  is_weighted=True, no_python=True)
        >>> print ('Graph Factorization:Training time: %f' % (time() - t1))
        >>> viz.plot_embedding2D(embedding.get_embedding(),
                             di_graph=G, node_colors=None)
        >>> plt.show()
    .. _Graph Factorization:
        https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/40839.pdf
    """
    _hyper_params: ClassVar[dict]={
        'print_step': 10000,
        'method_name': 'graph_factor_sgd',
        'd': 2,
        'max_iter': 10000,
        'regu': 1.0,
        'eta': 1e-4,
        'precision': 'float32',
        'eps': 1e-6,
        'mode': 'rel',
        'win': 10,
        'patience': 100
    }

    def __init__(self, *args, **kwargs):
        """ Initialize the GraphFactorization class
        Args:
            X: pre-initialized embedding matrix of shape (num nodes, embedding dim)
            d: dimension of the embedding
            eta: learning rate of sgd
            regu: regularization coefficient of magnitude of weights
            max_iter: max iterations in sgd
            print_step: #iterations to log the prgoress (step%print_step)
            eps: training loss tolerance

        """
        super().__init__(*args, **kwargs)
    
    @staticmethod
    @jax.jit
    def compute_loss(X, W, mask, deg, eta: float=1e-4, regu: float=1.0):
        S = mask * (W - X @ X.T)
        grad = -(S @ X) + deg * regu * X    # term1 + term2, for every row
        return eta * grad
    
    @staticmethod
    def _improved(
            losses: np.ndarray, 
            loss: float,
            n_iter: int,
            mode: str="rel", 
            eps: float=1e-6, 
            win: int=10
        )->bool:
        if n_iter < win+1:
            return True
        prev_loss = losses[n_iter - (win+1): n_iter-1]
        if mode == "rel":
            return ((loss < prev_loss[-1]) - (loss/prev_loss[-1])) >= eps
        elif mode == "abs":
            return ((loss < prev_loss[-1]) - (loss - prev_loss[-1])) >= eps
        elif mode == "smooth":
            return ((loss < np.mean(prev_loss)) - (loss/np.mean(prev_loss))) >= eps
        else:
            raise ValueError(f"invalid mode: {mode}")

    def learn_embedding(
            self,
            graph: nx.Graph|np.ndarray|jnp.ndarray|sp.sparray,
            is_weighted=False
        )->jnp.ndarray:
        """ Compute node embeddings using of a graph G(V,E) using graph factorization.
        Args:
            graph: graph structure in the form of networkx Graph or Adjacency matrix
        """
        if self._seed is not None:
            np.random.seed(self._seed)

        if isinstance(graph, sp.sparray):
            A = sp.triu(graph)
            node_num = A.shape[0]
        elif isinstance(graph, np.ndarray or jnp.ndarray): 
            A = sp.triu(sp.coo_matrix(graph))
            node_num = A.shape[0]
        elif isinstance(graph, nx.Graph):
            A = sp.triu(nx.adjacency_matrix(graph).asformat(SPARSE_FORMAT))
            node_num = graph.number_of_nodes()
        else:
            raise TypeError(f"Invalid input graph type {type(graph)}")
        
        losses = np.ones((self._max_iter,))
        # self._node_num = len(graph.nodes)
        if self._X is None:
            X = jnp.array(1e-2 * randn(node_num, self._d)).astype(self._precision) 
        else:
            X = self._X
        W = jnp.triu(A.todense()).astype(self._precision)
        mask = (W != 0).astype(self._precision)
        deg = mask.sum(axis=1, keepdims=True).astype(self._precision)
        n_iter = 0
        counter = 0 
        # substitute this:
        # for _ in range(self._max_iter):
            # for i, j, w in zip(*A.nonzero()): 
            #     if j <= i:
            #       continue
            #     term1 = -(w - jnp.dot(self._X[i, :], self._X[j, :])) * self._X[j, :]
            #     term2 = self._regu * self._X[i, :]
            #     del_phi = term1 + term2
            #     self._X[i, :] -= self._eta * del_phi
        # with this:
        while (n_iter < self._max_iter) and (counter <= self._patience):
            L = self.compute_loss(X, W, mask, deg, eta=self._eta, regu=self._regu)
            loss = L.sum()**2
            losses[n_iter] = loss
            X = X - L
            n_iter += 1
            if self._improved(
                losses, loss, n_iter, mode=self._mode, 
                eps=self._eps, win=self._win
                ):
                counter = 0
            else:
                counter += 1
        
        self._X = X
        self._n_iter = n_iter
        self._losses = losses[:n_iter]

    def get_edge_weight(self, i, j):
        return jnp.dot(self._X[i, :], self._X[j, :])
