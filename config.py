# RQ 1 Constants
DEFAULT_GRAPH_SIZE = 15
DEFAULT_EDGE_PROB = 0.2
DEFAULT_SEED = 42
DEFAULT_MAX_WALK_LENGTH = 3
DEFAULT_MAX_NEIGHBORHOOD_RADIUS = 2
DEFAULT_ROOT_NODE = 0
MC_SAMPLE_SIZES = [100, 500, 1000]
TIMEOUT = 90  # seconds
N_TRIALS = 20

# RQ 2 Constants
SAMPLE_SIZE = 1000
N_EVAL_NODES = 20
VARIANCE_TRIALS = 5

# Barabasi-Albert: preferential attachment model with 300 nodes and 3 edges added per new node.
BA_N = 300
BA_M = 3 
BA_HUB_QUANTILE       = 0.90   # top 10% by degree = "hub"
BA_PERIPHERY_QUANTILE = 0.30   # bottom 30% by degree = "periphery"
# mid 60% by degree = "connector" (default)

# Barbell: two cliques of size 75 joined by a 4-node bridge = 154 nodes total.
CLIQUE_SIZE = 75
BRIDGE_LEN  = 4

# Hierarchical tree: balanced tree with branching factor 4 and depth 4 = 341 nodes total.
TREE_BRANCHING = 4
TREE_DEPTH     = 4

# Node2Vec hyperparameters
N2V_P = 1.0   # return parameter
N2V_Q = 0.5   # in-out parameter

# Control variate
ALPHA_MAX = 0.9  # cap alpha to prevent over-reliance on the baseline


# RQ 3 Constants
SMALL_CLIQUE_SIZE = 15
SMALL_BRIDGE_LEN  = 3

# Fraction of nodes used to fit CV baselines (held out from nothing — CV fit
# nodes are still included in clustering, we just use them to estimate baselines).
CV_FIT_FRACTION = 0.5

KMEANS_N_CLUSTERS = 3
KMEANS_INIT       = 50
KMEANS_MAX_ITER   = 1000