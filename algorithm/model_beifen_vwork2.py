# =============================================================================
# Neural Network Models for DDPG / MADDPG Bidding Strategy
# =============================================================================
# This module defines all Actor and Critic network architectures used across
# the DDPG and MADDPG bidding experiments, organised as follows:
#
#   Section 1 — Baseline MLP Networks
#       ANet1 / CNet1   : 3-layer MLP actor / 4-layer MLP critic
#       ANet2 / CNet2   : 1-hidden-layer MLP with weight init (64-dim)
#       ANet25 / CNet25 : Wider 1-hidden-layer MLP (128-dim)
#       ANet3 / CNet3   : 3-layer MLP actor / concatenated-input critic
#       ANet4 / CNet4   : 2-stage MLP with wider critic (64→128 dims)
#
#   Section 2 — Graph Convolutional Network (GCN) Utilities
#       nconv           : Single graph convolution kernel (AX product)
#       multi_gcn       : Multi-order GCN layer (Wave-Net style)
#       T_cheby_conv_ds : Chebyshev GCN with temporal convolution
#       cheby_conv_ds   : Chebyshev GCN (spatial only, no temporal conv)
#
#   Section 3 — Adaptive Adjacency Matrix
#       multi_head_A    : Multi-head learnable adjacency matrix
#
#   Section 4 — Temporal Encoders
#       GRU             : GRU-based temporal feature extractor
#       load_adj        : Utility to load a pre-computed adjacency matrix
#
#   Section 5 — GCN-Augmented Actor and Critic Networks
#       ANet_GCN        : GCN-based Actor (graph topology-aware)
#       CNet_GCN        : GCN-based Critic (graph topology-aware)
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from algorithm.att import MHSA
from torch.autograd import Variable


# =============================================================================
# Section 1 — Baseline MLP Actor / Critic Networks
# =============================================================================

# -----------------------------------------------------------------------------
# Variant 1 — ANet1 / CNet1 : Deeper MLP (3/4 layers, no weight init)
# -----------------------------------------------------------------------------

class ANet1(nn.Module):
    """Actor network: 3-layer MLP (s_dim → 128 → 64 → a_dim).

    Output is squashed through tanh to bound actions to [-1, 1].

    Args:
        s_dim (int): State (observation) dimensionality.
        a_dim (int): Action dimensionality.
    """

    def __init__(self, s_dim, a_dim):
        super(ANet1, self).__init__()
        self.FC1 = nn.Linear(s_dim, 128)
        self.FC2 = nn.Linear(128, 64)
        self.FC3 = nn.Linear(64, a_dim)

    def forward(self, obs):
        result = F.relu(self.FC1(obs))
        result = F.relu(self.FC2(result))
        result = torch.tanh(self.FC3(result))  # Bound output to [-1, 1]
        return result


class CNet1(nn.Module):
    """Critic network: 4-layer MLP that fuses state and action representations.

    The state is first projected through FC1, then concatenated with the action
    before being passed through subsequent layers to produce a scalar Q-value.

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
    """

    def __init__(self, s_dim, a_dim):
        super(CNet1, self).__init__()
        self.FC1 = nn.Linear(s_dim, 128)
        # After FC1 the state embedding (128) is concatenated with the actions (a_dim)
        self.FC2 = nn.Linear(128 + a_dim, 128)
        self.FC3 = nn.Linear(128, 64)
        self.FC4 = nn.Linear(64, 1)  # Scalar Q-value output

    def forward(self, obs, acts):
        # Project state separately to capture higher-level state features first
        result   = F.relu(self.FC1(obs))
        combined = torch.cat([result, acts], 1)  # Fuse state embedding + action
        result   = F.relu(self.FC2(combined))
        return self.FC4(F.relu(self.FC3(result)))


# -----------------------------------------------------------------------------
# Variant 2 — ANet2 / CNet2 : Shallow MLP with weight initialisation (64-dim)
# -----------------------------------------------------------------------------

class ANet2(nn.Module):
    """Actor network: 2-layer MLP (s_dim → hidden_dim → a_dim).

    Weights are initialised from N(0, 0.1) for stable early training.

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
        hidden_dim (int): Hidden layer size (default 64).
        cfg: Optional configuration object (currently unused).
    """

    def __init__(self, s_dim, a_dim, hidden_dim=64, cfg=None):
        super(ANet2, self).__init__()
        self.fc1 = nn.Linear(s_dim, hidden_dim)
        self.fc1.weight.data.normal_(0, 0.1)   # Weight init
        self.out = nn.Linear(hidden_dim, a_dim)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = torch.tanh(self.out(x))  # Bound to [-1, 1]
        return x


class CNet2(nn.Module):
    """Critic network: parallel state/action streams merged via element-wise addition.

    Both state and action are independently projected to hidden_dim, then summed
    and passed through two more layers to produce a scalar Q-value.

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
        hidden_dim (int): Internal hidden size (default 64).
        cfg: Optional configuration object (currently unused).
        device (str): Torch device string.
    """

    def __init__(self, s_dim, a_dim, hidden_dim=64, cfg=None, device='cpu'):
        super(CNet2, self).__init__()
        # Independent projections for state and action
        self.fcs  = nn.Linear(s_dim, hidden_dim)
        self.fcs.weight.data.normal_(0, 0.1)
        self.fca  = nn.Linear(a_dim, hidden_dim)
        self.fca.weight.data.normal_(0, 0.1)
        # Merged processing
        self.fcsa = nn.Linear(hidden_dim, hidden_dim)
        self.fcsa.weight.data.normal_(0, 0.1)
        self.out  = nn.Linear(hidden_dim, 1)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, s, a):
        x  = self.fcs(s)
        y  = self.fca(a)
        xy = F.relu(x + y)          # Element-wise addition fuses state and action
        xy = F.relu(self.fcsa(xy))
        return self.out(xy)


# -----------------------------------------------------------------------------
# Variant 2.5 — ANet25 / CNet25 : Wider shallow MLP (128-dim)
# -----------------------------------------------------------------------------

class ANet25(nn.Module):
    """Actor network: 2-layer MLP with 128 hidden units.

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
        hidden_dim (int): Hidden layer size (default 128).
    """

    def __init__(self, s_dim, a_dim, hidden_dim=128):
        super(ANet25, self).__init__()
        self.fc1 = nn.Linear(s_dim, hidden_dim)
        self.fc1.weight.data.normal_(0, 0.1)
        self.out = nn.Linear(hidden_dim, a_dim)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = torch.tanh(self.out(x))
        return x


class CNet25(nn.Module):
    """Critic network: parallel state/action streams, 128 hidden units.

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
        hidden_dim (int): Internal hidden size (default 128).
    """

    def __init__(self, s_dim, a_dim, hidden_dim=128):
        super(CNet25, self).__init__()
        self.fcs  = nn.Linear(s_dim, hidden_dim)
        self.fcs.weight.data.normal_(0, 0.1)
        self.fca  = nn.Linear(a_dim, hidden_dim)
        self.fca.weight.data.normal_(0, 0.1)
        self.fcsa = nn.Linear(hidden_dim, hidden_dim)
        self.fcsa.weight.data.normal_(0, 0.1)
        self.out  = nn.Linear(hidden_dim, 1)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, s, a):
        x  = self.fcs(s)
        y  = self.fca(a)
        xy = F.relu(x + y)   # Element-wise fusion
        return self.out(xy)


# -----------------------------------------------------------------------------
# Variant 3 — ANet3 / CNet3 : 3-layer MLP, concatenated state+action for Critic
# -----------------------------------------------------------------------------

class ANet3(nn.Module):
    """Actor network: 3-layer MLP (o_dim → 64 → 64 → a_dim).

    Note: fc2 is defined but skipped in forward (commented out) to act
    as a 2-effective-layer network.

    Args:
        o_dim (int): Observation dimensionality.
        a_dim (int): Action dimensionality.
    """

    def __init__(self, o_dim, a_dim):
        super(ANet3, self).__init__()
        self.fc1        = nn.Linear(o_dim, 64)
        self.fc2        = nn.Linear(64, 64)   # Defined but currently bypassed
        self.fc3        = nn.Linear(64, 64)
        self.action_out = nn.Linear(64, a_dim)

    def forward(self, x):
        x       = F.relu(self.fc1(x))
        # fc2 skipped for ablation; fc3 used directly
        x       = F.relu(self.fc3(x))
        actions = torch.tanh(self.action_out(x))
        return actions


class CNet3(nn.Module):
    """Critic network: concatenates state and action before FC layers.

    Input = [s || a] → (o_dim + a_dim)

    Args:
        o_dim (int): Observation dimensionality (all agents' combined obs in MADDPG).
        a_dim (int): Action dimensionality (all agents' combined actions in MADDPG).
    """

    def __init__(self, o_dim, a_dim):
        super(CNet3, self).__init__()
        self.fc1   = nn.Linear(o_dim + a_dim, 64)   # Concatenated input
        self.fc2   = nn.Linear(64, 64)               # Defined but currently bypassed
        self.fc3   = nn.Linear(64, 64)
        self.q_out = nn.Linear(64, 1)

    def forward(self, s, a):
        x       = torch.cat([s, a], dim=1)  # Concatenate state and action
        x       = F.relu(self.fc1(x))
        # fc2 skipped; fc3 used directly
        x       = F.relu(self.fc3(x))
        q_value = self.q_out(x)
        return q_value


# -----------------------------------------------------------------------------
# Variant 4 — ANet4 / CNet4 : Expanding width MLP (64 → 128)
# -----------------------------------------------------------------------------

class ANet4(nn.Module):
    """Actor network: 2-effective-layer MLP (s_dim → 64 → a_dim).

    fc2 is defined but bypassed in forward (ablation placeholder).

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
    """

    def __init__(self, s_dim, a_dim):
        super(ANet4, self).__init__()
        self.fc1 = nn.Linear(s_dim, 64)
        self.fc1.weight.data.normal_(0, 0.1)
        self.fc2 = nn.Linear(64, 128)        # Defined but bypassed
        self.fc2.weight.data.normal_(0, 0.1)
        self.out = nn.Linear(64, a_dim)      # Note: takes fc1 output (64-dim)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        # fc2 bypassed intentionally for current experiment config
        x = torch.tanh(self.out(x))
        return x


class CNet4(nn.Module):
    """Critic network: parallel streams + expanding hidden layer (64 → 128).

    Args:
        s_dim (int): State dimensionality.
        a_dim (int): Action dimensionality.
    """

    def __init__(self, s_dim, a_dim):
        super(CNet4, self).__init__()
        self.fcs  = nn.Linear(s_dim, 64)
        self.fcs.weight.data.normal_(0, 0.1)
        self.fca  = nn.Linear(a_dim, 64)
        self.fca.weight.data.normal_(0, 0.1)
        self.fcsa = nn.Linear(64, 128)       # Expanded capacity after fusion
        self.fcsa.weight.data.normal_(0, 0.1)
        self.out  = nn.Linear(128, 1)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, s, a):
        x  = self.fcs(s)
        y  = self.fca(a)
        xy = F.relu(x + y)          # Element-wise fusion
        xy = F.relu(self.fcsa(xy))  # Expand to 128-dim representation
        return self.out(xy)


# =============================================================================
# Section 2 — Graph Convolutional Network (GCN) Utility Layers
# =============================================================================

class nconv(nn.Module):
    """Single graph convolution: computes the product A · X.

    Supports both static and dynamic (batch-wise) adjacency matrices.

    Args:
        dynamic_GCN (bool): If True, the adjacency matrix A varies per sample
                            in the batch (shape: B × N × N). If False, a shared
                            A is used for all samples (shape: N × N).
    """

    def __init__(self, dynamic_GCN=False):
        super(nconv, self).__init__()
        self.dynamic_GCN = dynamic_GCN

    def forward(self, x, A):
        """Compute A · X via Einstein summation.

        Args:
            x (Tensor): Node feature tensor.
            A (Tensor): Adjacency matrix (static or dynamic).

        Returns:
            Tensor: Graph-convolved feature tensor.
        """
        if self.dynamic_GCN:
            # Batch-wise adjacency: A shape (B, N, N), x shape (B, N, C, T)
            x = torch.einsum('bnm,bmct->bnct', (A, x))
        else:
            # Shared adjacency: A shape (N, N), x shape (B, N, C, T)
            x = torch.einsum('nm,bmct->bnct', (A, x))
        return x.contiguous()


class multi_gcn(nn.Module):
    """Multi-order GCN layer (WaveNet-style graph convolution).

    Computes higher-order graph convolutions by repeatedly multiplying
    the adjacency matrix with node features, then aggregates via a
    linear projection (all orders share the same weight matrix W).

    Args:
        c_in (int): Input feature dimension per node.
        c_out (int): Output feature dimension per node.
        support_len (int): Number of adjacency matrices in the support set.
        order (int): Maximum polynomial order for diffusion convolutions.
        dynamic_GCN (bool): Use batch-wise (dynamic) adjacency matrices.
    """

    def __init__(self, c_in, c_out, support_len=2, order=1, dynamic_GCN=False):
        super(multi_gcn, self).__init__()
        self.nconv = nconv(dynamic_GCN)
        # Total input channels after concatenation of all orders + identity
        c_in = (order * support_len + 1) * c_in
        self.mlp   = nn.Linear(c_in, c_out)   # Shared weight W for all diffusion steps
        self.order = order

    def forward(self, x, support):
        """Forward pass: multi-order graph diffusion + linear projection.

        Args:
            x (Tensor): Node features (B, N, C, T).
            support (list[Tensor]): List of adjacency matrices.

        Returns:
            Tensor: Updated node features (B, N, c_out, T).
        """
        out = [x]  # Start with the identity (0-th order: X itself)

        for a in support:
            # First-order diffusion: A · X
            x1 = self.nconv(x, a)
            out.append(x1)
            # Higher-order diffusion: A^k · X
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        # Concatenate along feature dimension, then permute for linear projection
        h = torch.cat(out, dim=-2).permute(0, 3, 1, 2)  # (B, T, N, C_concat)
        h = F.relu(self.mlp(h)).permute(0, 3, 1, 2)     # (B, N, c_out, T)
        return h


class T_cheby_conv_ds(nn.Module):
    """Chebyshev spectral GCN with integrated temporal (1-D) convolution.

    Computes K-order Chebyshev graph convolution, then applies a Conv2d
    kernel along the time dimension to extract spatio-temporal features.

    Tensor shape convention:
        x       : (batch, feat_in, num_node, tem_size)
        adj     : (batch, num_node, num_node)  — dynamic Laplacian
        output  : (batch, c_out, num_node, reduced_tem_size)

    Args:
        c_in (int): Input feature channels.
        c_out (int): Output feature channels.
        K (int): Number of Chebyshev polynomial orders.
        Kt (int): Temporal convolution kernel size.
    """

    def __init__(self, c_in, c_out, K, Kt):
        super(T_cheby_conv_ds, self).__init__()
        c_in_new = K * c_in   # Channels expand after K-order Chebyshev expansion
        self.conv1 = nn.Conv2d(
            c_in_new, c_out,
            kernel_size=(1, Kt), padding=(0, 1), stride=(1, 1), bias=True
        )
        self.K = K

    def forward(self, x, adj):
        """Forward pass: Chebyshev expansion → spatial conv → temporal conv.

        Args:
            x   (Tensor): (B, C_in, N, T)
            adj (Tensor): (B, N, N) — dynamic or pre-computed Laplacian

        Returns:
            Tensor: (B, C_out, N, T')
        """
        nSample, feat_in, nNode, length = x.shape

        # Build Chebyshev basis matrices up to order K
        Ls = []
        L1 = adj
        L0 = torch.eye(nNode).repeat(nSample, 1, 1).cuda()  # Identity (L_0)
        Ls.append(L0)
        Ls.append(L1)
        for k in range(2, self.K):
            L2 = 2 * torch.matmul(adj, L1) - L0    # Chebyshev recurrence
            L0, L1 = L1, L2
            Ls.append(L2)

        Lap = torch.stack(Ls, 1)            # (B, K, N, N)
        Lap = Lap.transpose(-1, -2)         # Transpose for proper einsum orientation

        # Apply K-order graph convolution in parallel
        x   = torch.einsum('bcnl,bknq->bckql', x, Lap).contiguous()  # (B, C, K, N, T)
        x   = x.view(nSample, -1, nNode, length)                      # (B, C*K, N, T)
        out = self.conv1(x)                                            # (B, C_out, N, T')
        return out


class cheby_conv_ds(nn.Module):
    """Chebyshev spectral GCN — spatial only (no temporal convolution).

    Same Chebyshev expansion as T_cheby_conv_ds, but the Conv2d kernel is
    (1, 1), so the time dimension passes through unchanged.

    Tensor shape convention:
        x       : (batch, feat_in, num_node, tem_size)
        adj     : (batch, num_node, num_node)
        output  : (batch, c_out, num_node, tem_size)

    Args:
        c_in (int): Input feature channels.
        c_out (int): Output feature channels.
        K (int): Number of Chebyshev polynomial orders (default 1).
        device (str): Torch device string.
    """

    def __init__(self, c_in, c_out, K=1, device='cpu'):
        super(cheby_conv_ds, self).__init__()
        c_in_new = K * c_in
        self.conv1 = nn.Conv2d(
            c_in_new, c_out,
            kernel_size=(1, 1), stride=(1, 1), bias=True
        )
        self.K      = K
        self.device = device

    def forward(self, x, adj):
        """Forward pass: permute → Chebyshev expansion → 1×1 spatial conv.

        Args:
            x   (Tensor): (B, N, C_in, T) — note node dimension is second here
            adj (Tensor): (B, N, N)

        Returns:
            Tensor: (B, N, C_out, T)
        """
        x = x.permute(0, 2, 1, 3)  # Reorder to (B, C_in, N, T)
        nSample, feat_in, nNode, length = x.shape

        # Build Chebyshev basis matrices
        Ls = []
        L1 = adj
        L0 = torch.eye(nNode).repeat(nSample, 1, 1).to(self.device)
        Ls.append(L0)
        Ls.append(L1)
        for k in range(2, self.K):
            L2 = 2 * torch.matmul(adj, L1) - L0
            L0, L1 = L1, L2
            Ls.append(L2)

        Lap = torch.stack(Ls, 1)        # (B, K, N, N)
        Lap = Lap.transpose(-1, -2)

        # K-order graph convolution + reshape
        x   = torch.einsum('bcnl,bknq->bckql', x, Lap).contiguous()
        x   = x.view(nSample, -1, nNode, length)
        out = self.conv1(x)             # (B, C_out, N, T)
        return out


# =============================================================================
# Section 3 — Adaptive (Learnable) Adjacency Matrix
# =============================================================================

class multi_head_A(nn.Module):
    """Multi-head learnable adjacency matrix for adaptive GCN.

    Learns H independent (N × N) adjacency matrices via node embedding
    outer products, then normalises each by its row sums (degree normalisation).

    When `aggregate=True`, the H heads are averaged into a single fused matrix,
    which is returned alongside the per-head matrices.

    Args:
        head (int): Number of attention heads (independent adjacency matrices).
        node_embedding (int): Embedding dimension for each node.
        num_nodes (int): Total number of nodes in the graph.
        device (str/torch.device): Device for parameter tensors.
        epsilon (float): Small regulariser to prevent division by zero.
        aggregate (bool): If True, also return a mean-aggregated adjacency.
    """

    def __init__(self, head=4, node_embedding=10, num_nodes=None,
                 device='cuda', epsilon=1e-8, aggregate=False):
        super(multi_head_A, self).__init__()
        self.head      = head
        # Learnable node embedding vectors (one pair per head)
        self.nodevec1  = nn.Parameter(
            torch.randn(head, num_nodes, node_embedding).to(device),
            requires_grad=True
        ).to(device)
        self.nodevec2  = nn.Parameter(
            torch.randn(head, node_embedding, num_nodes).to(device),
            requires_grad=True
        ).to(device)
        self.epsilon   = epsilon
        self.aggregate = aggregate

    def forward(self, input=None):
        """Compute the (optionally aggregated) multi-head adjacency matrix.

        Returns:
            adp (Tensor): Per-head adjacency matrices (H, N, N).
            adp_agg (Tensor, optional): Mean-aggregated matrix (1, N, N),
                                        returned only when aggregate=True.
        """
        # Compute raw attention scores via outer product of node embeddings
        # adp[h, i, j] = ReLU(nodevec1[h,i,:] @ nodevec2[h,:,j])
        adp = F.relu(torch.einsum('hnc,hcm->hnm', (self.nodevec1, self.nodevec2)))

        # Degree-based row normalisation: D^{-1} · A
        d = 1 / (torch.sum(adp, -1) + self.epsilon)  # Inverse degree
        D = torch.diag_embed(d)                       # Diagonal degree matrix
        adp = torch.einsum('hnc,hcm->hnm', (D, adp)) # Normalised adjacency

        if self.aggregate:
            adp_agg = torch.mean(adp, dim=0, keepdim=True)   # Average over heads
            return adp.contiguous(), adp_agg.contiguous()
        else:
            return adp.contiguous()


# =============================================================================
# Section 4 — Utility: Load Pre-computed Adjacency Matrix
# =============================================================================

def load_adj(path):
    """Load a pre-computed adjacency matrix from a CSV file.

    The CSV is expected to have no header row; each row represents one
    row of the adjacency matrix.

    Args:
        path (str): Path to the CSV file containing the adjacency matrix.

    Returns:
        numpy.ndarray: The adjacency matrix as a 2D NumPy array.
    """
    import pandas as pd
    load_data = pd.read_csv(path, header=None)
    return load_data.values


# =============================================================================
# Section 4 (cont.) — Temporal Feature Extractor: GRU
# =============================================================================

class GRU(nn.Module):
    """GRU-based temporal feature extractor for graph time-series data.

    Projects each node's time-series features individually through a GRU,
    then collapses the time dimension via a 1-D Conv2d to produce a compact
    spatial-temporal embedding.

    Input shape  : (B, C_in=1, N, T)
    Output shape : (B, C_out, N, 1)

    Args:
        length (int): Sequence length (number of time steps).
        in_dim (int): Input feature dimension per time step.
        hidden_dim (int): GRU hidden state size.
        out_dim (int): Output feature dimension after temporal collapse.
        device (str): Torch device string.
    """

    def __init__(self, length=12, in_dim=1, hidden_dim=32, out_dim=12, device='cuda'):
        super(GRU, self).__init__()
        self.device  = device
        self.gru     = nn.GRU(in_dim, hidden_dim, batch_first=True)  # (B*N, T, C)
        self.c_out   = hidden_dim
        self.tem_size = length

        # Collapse the time dimension from T to 1
        self.conv1 = nn.Conv2d(
            hidden_dim, out_dim,
            kernel_size=(1, length), stride=(1, 1), bias=True
        )

    def forward(self, input):
        """Forward pass: reshape → GRU → reshape → temporal Conv2d.

        Args:
            input (Tensor): (B, C_in, N, T)

        Returns:
            Tensor: (B, C_out, N, 1) — temporal dimension collapsed to 1.
        """
        x     = input                            # (B, 1, N, T)
        shape = x.shape

        # Initialise GRU hidden state
        h = Variable(torch.zeros((1, shape[0] * shape[2], self.c_out))).to(self.device)

        # Reshape for batch GRU: treat each (sample, node) pair as a sequence
        x = x.permute(0, 2, 3, 1).contiguous().view(
            shape[0] * shape[2], shape[3], shape[1]
        )  # (B*N, T, C_in)

        x, hidden = self.gru(x, h)  # (B*N, T, hidden_dim)

        # Restore spatial dimensions and apply temporal convolution
        x = x.view(shape[0], shape[2], shape[3], self.c_out).permute(
            0, 3, 1, 2
        ).contiguous()           # (B, hidden_dim, N, T)
        x = self.conv1(x)        # (B, out_dim, N, 1)
        return x


# =============================================================================
# Section 5 — GCN-Augmented Actor and Critic Networks
# =============================================================================

class ANet_GCN(nn.Module):
    """GCN-augmented Actor network.

    Encodes the agent's state observation through a graph convolutional
    backbone that captures inter-agent topology, then maps the resulting
    embedding to a bounded action output.

    Architecture:
        1. Feature lifting      : Conv2d (1 → start_dim)
        2. Adaptive adjacency   : multi_head_A (if adaptive_GCN=True)
        3. Graph convolution    : multi_gcn or cheby_conv_ds (1 or 2 layers)
        4. Temporal aggregation : Conv2d TCN or GRU (if time_step > 1)
        5. Action output        : Linear → tanh

    Args:
        o_dim (int): Observation (state) dimensionality.
        a_dim (int): Action dimensionality.
        cfg: Configuration object with GCN hyper-parameters:
             start_dim, GCN_out_dim, num_nodes, adaptive_GCN,
             multi_head_fuse, GCN_layer, hidden_dim_a, supports,
             head_num, node_embedding, epsilon, time_step, TCN_out_dim,
             GCN_model ('DGCN' or 'GWNET').
        device (str): Torch device string.
    """

    def __init__(self, o_dim, a_dim, cfg, device='cpu'):
        super(ANet_GCN, self).__init__()

        # -------------------------------------------------------------------
        # Read GCN hyper-parameters from config
        # -------------------------------------------------------------------
        self.o_dim          = o_dim
        self.start_dim      = cfg.start_dim          # Initial feature lifting dim
        self.GCN_out_dim    = cfg.GCN_out_dim         # GCN output feature dim
        self.num_nodes      = cfg.num_nodes           # Number of graph nodes
        self.device         = device
        self.adaptive_GCN   = cfg.adaptive_GCN        # Learn the adjacency matrix?
        self.multi_head_fuse = cfg.multi_head_fuse    # Aggregate multi-head A?
        self.GCN_layer      = cfg.GCN_layer           # Number of GCN layers (1 or 2)
        self.hidden_dim_a   = cfg.hidden_dim_a        # Optional hidden layer before action out

        # -------------------------------------------------------------------
        # Initialise adaptive adjacency matrix attributes
        # -------------------------------------------------------------------
        self.adp      = None
        self.adp_fuse = None

        # -------------------------------------------------------------------
        # Static adjacency matrix (loaded from CSV if supports=True)
        # -------------------------------------------------------------------
        if cfg.supports is False:
            self.supports = []
        else:
            data_path    = r'../data/adjacency_P_self_{}.csv'.format(self.num_nodes)
            self.supports = [
                torch.tensor(load_adj(data_path), requires_grad=False).float().to(device)
            ]

        # -------------------------------------------------------------------
        # Determine total number of adjacency matrices (support set length)
        # -------------------------------------------------------------------
        if self.multi_head_fuse:
            head_num_multigcn = 1           # Aggregated to a single matrix
        else:
            head_num_multigcn = cfg.head_num  # One matrix per head

        # Count = static + adaptive (per-head or aggregated)
        supports_len = (
            1 if (cfg.supports is True and cfg.adaptive_GCN is False)
            else (1 + head_num_multigcn) if (cfg.supports is True and cfg.adaptive_GCN is True)
            else head_num_multigcn
        )

        if self.dynamic_GCN is True:
            supports_len += 1  # Additional batch-wise dynamic adjacency

        self.time_step   = cfg.time_step
        self.TCN_out_dim = cfg.TCN_out_dim

        # -------------------------------------------------------------------
        # Feature lifting layer (1 → start_dim channels)
        # -------------------------------------------------------------------
        self.fc0 = nn.Conv2d(1, self.start_dim, kernel_size=(1, 1), stride=(1, 1), bias=True)

        # -------------------------------------------------------------------
        # Action output layers (with optional hidden layer)
        # -------------------------------------------------------------------
        if self.hidden_dim_a is not None:
            self.fc1        = nn.Linear(self.GCN_out_dim * self.num_nodes, self.hidden_dim_a)
            self.action_out = nn.Linear(self.hidden_dim_a, a_dim)
        else:
            self.action_out = nn.Linear(self.TCN_out_dim * self.num_nodes, a_dim)

        # -------------------------------------------------------------------
        # Graph convolution backbone
        # -------------------------------------------------------------------
        self.GCN_model = cfg.GCN_model
        if self.GCN_model == 'DGCN':
            # Chebyshev GCN (K=2 polynomial orders, spatial only)
            self.gconv = cheby_conv_ds(
                self.start_dim, self.GCN_out_dim, K=2, device=self.device
            )
        elif self.GCN_model == 'GWNET':
            # WaveNet-style multi-order GCN
            self.gconv = multi_gcn(
                self.start_dim, self.GCN_out_dim,
                order=1, support_len=supports_len, dynamic_GCN=self.dynamic_GCN
            )

        self.gconv1 = None   # Placeholder for optional second GCN layer

        # -------------------------------------------------------------------
        # Adaptive adjacency module (multi-head learnable A)
        # -------------------------------------------------------------------
        self.multi_head_A = multi_head_A(
            head=cfg.head_num, node_embedding=cfg.node_embedding,
            num_nodes=self.num_nodes, device=device,
            epsilon=cfg.epsilon, aggregate=self.multi_head_fuse
        )

        # -------------------------------------------------------------------
        # Temporal aggregation: Conv2d TCN or GRU
        # -------------------------------------------------------------------
        # TCN collapses all T time steps into 1 in a single strided convolution
        self.TCN = nn.Conv2d(
            self.GCN_out_dim, self.TCN_out_dim,
            kernel_size=(1, self.time_step), padding=(0, 0), stride=(1, 1), bias=True
        )
        self.gru = GRU(
            length=self.time_step, in_dim=self.GCN_out_dim,
            hidden_dim=self.GCN_out_dim * 2, out_dim=self.TCN_out_dim, device=self.device
        )

        self.TCN_adj = nn.Linear(self.time_step, 1)
        self.LSTM    = nn.LSTM(self.num_nodes, self.num_nodes, batch_first=True)

    def forward(self, x):
        """Forward pass: reshape → lift → GCN → TCN → action.

        Args:
            x (Tensor): Flattened state (B, num_nodes * time_step).

        Returns:
            Tensor: Action values in [-1, 1], shape (B, a_dim).
        """
        # -------------------------------------------------------------------
        # Reshape flat input into graph-structured tensor (B, N, C=1, T)
        # -------------------------------------------------------------------
        if self.time_step == 1:
            x = x.reshape(-1, self.num_nodes, 1, 1)            # (B, N, 1, 1)
        elif self.time_step > 1:
            x = x.unsqueeze(-1).reshape(-1, self.num_nodes, 1, self.time_step)  # (B, N, 1, T)

        # -------------------------------------------------------------------
        # Feature lifting: expand C from 1 → start_dim
        # -------------------------------------------------------------------
        if self.start_dim > 1:
            x = F.relu(self.fc0(x))  # (B, N, start_dim, T)

        # -------------------------------------------------------------------
        # Compute (adaptive) adjacency matrix for this forward pass
        # -------------------------------------------------------------------
        new_supports = None
        if self.adaptive_GCN:
            if not self.multi_head_fuse:
                # Per-head adjacency (H independent N×N matrices)
                self.adp     = self.multi_head_A(x if self.adaptive_GCN else None)
                new_supports = self.supports + list(self.adp)
            else:
                # Aggregated adjacency (1 fused N×N matrix from H heads)
                self.adp, self.adp_fuse = self.multi_head_A(x if self.adaptive_GCN else None)
                new_supports = self.supports + list(self.adp_fuse)
        else:
            new_supports = self.supports  # Use only the static pre-computed adjacency

        # -------------------------------------------------------------------
        # Graph Convolution (1 or 2 layers)
        # -------------------------------------------------------------------
        if self.GCN_layer < 2:
            x = F.relu(self.gconv(x, new_supports))
            if self.time_step == 1:
                # No temporal dimension to aggregate — flatten directly
                x = x.reshape(-1, self.GCN_out_dim * self.num_nodes)
            elif self.time_step > 1:
                # Aggregate time dimension using TCN (strided 1-D conv)
                x = x.permute(0, 1, 3, 2)   # Reorder dims for TCN kernel
                x = F.relu(self.TCN(x)).squeeze(-1).reshape(
                    -1, self.TCN_out_dim * self.num_nodes
                )
        else:
            # Two GCN layers with residual connection
            x        = F.relu(self.gconv(x, new_supports))
            residual = x
            x        = F.relu(self.gconv1(x, new_supports))
            x        = (x + residual).reshape(-1, self.GCN_out_dim * self.num_nodes)

        # -------------------------------------------------------------------
        # Optional hidden FC layer before action output
        # -------------------------------------------------------------------
        if self.hidden_dim_a is not None:
            x = F.relu(self.fc1(x))

        # -------------------------------------------------------------------
        # Action output — squashed to [-1, 1] via tanh
        # -------------------------------------------------------------------
        actions = torch.tanh(self.action_out(x))

        if torch.isnan(actions).any():
            print('error nan: NaN detected in actor output!')

        return actions


class CNet_GCN(nn.Module):
    """GCN-augmented Critic network.

    Encodes the (joint or individual) state observation through the same
    GCN backbone as ANet_GCN, concatenates the action, and outputs a
    scalar Q-value.

    Architecture:
        1. Feature lifting      : Conv2d (1 → start_dim)
        2. Adaptive adjacency   : multi_head_A (if adaptive_GCN=True)
        3. Graph convolution    : multi_gcn or cheby_conv_ds
        4. Temporal aggregation : Conv2d TCN or GRU (if time_step > 1)
        5. Action fusion        : concat(GCN_out, action) → Linear → Q-value

    Args:
        s_dim (int): State (observation) dimensionality passed to the GCN.
        a_dim (int): Action dimensionality.
        cfg: Same configuration object as ANet_GCN.
        device (str): Torch device string.
    """

    def __init__(self, s_dim, a_dim, cfg, device='cpu'):
        super(CNet_GCN, self).__init__()

        # -------------------------------------------------------------------
        # Read GCN hyper-parameters from config
        # -------------------------------------------------------------------
        self.s_dim          = s_dim
        self.start_dim      = cfg.start_dim
        self.hidden_dim     = cfg.hidden_dim     # Optional hidden dim before Q output
        self.GCN_out_dim    = cfg.GCN_out_dim
        self.num_nodes      = cfg.num_nodes
        self.device         = device
        self.adaptive_GCN   = cfg.adaptive_GCN
        self.multi_head_fuse = cfg.multi_head_fuse
        self.GCN_layer      = cfg.GCN_layer

        # -------------------------------------------------------------------
        # Adaptive adjacency attributes
        # -------------------------------------------------------------------
        self.adp      = None
        self.adp_fuse = None

        # -------------------------------------------------------------------
        # Static adjacency matrix
        # -------------------------------------------------------------------
        if cfg.supports is False:
            self.supports = []
        else:
            data_path    = r'../data/adjacency_P_self_{}.csv'.format(self.num_nodes)
            self.supports = [
                torch.tensor(load_adj(data_path), requires_grad=False).float().to(device)
            ]

        # -------------------------------------------------------------------
        # Support set length (mirrors ANet_GCN logic)
        # -------------------------------------------------------------------
        if self.multi_head_fuse:
            head_num_multigcn = 1
        else:
            head_num_multigcn = cfg.head_num

        supports_len = (
            1 if (cfg.supports is True and cfg.adaptive_GCN is False)
            else (1 + head_num_multigcn) if (cfg.supports is True and cfg.adaptive_GCN is True)
            else head_num_multigcn
        )

        if self.dynamic_GCN is True:
            supports_len += 1

        self.time_step   = cfg.time_step
        self.TCN_out_dim = cfg.TCN_out_dim

        # -------------------------------------------------------------------
        # Feature lifting layer
        # -------------------------------------------------------------------
        self.fc0s = nn.Conv2d(1, self.start_dim, kernel_size=(1, 1), stride=(1, 1), bias=True)

        # -------------------------------------------------------------------
        # Graph convolution backbone
        # -------------------------------------------------------------------
        self.GCN_model = cfg.GCN_model
        if self.GCN_model == 'DGCN':
            self.gconv = cheby_conv_ds(
                self.start_dim, self.GCN_out_dim, K=2, device=self.device
            )
        elif self.GCN_model == 'GWNET':
            self.gconv = multi_gcn(
                self.start_dim, self.GCN_out_dim,
                order=1, support_len=supports_len, dynamic_GCN=self.dynamic_GCN
            )

        self.gconv1 = None   # Placeholder for optional second GCN layer

        # -------------------------------------------------------------------
        # Q-value output layers (with optional hidden layer)
        # -------------------------------------------------------------------
        if self.hidden_dim is not None:
            # GCN embedding concatenated with action → hidden → Q
            self.fcsa  = nn.Linear(self.TCN_out_dim * self.num_nodes + a_dim, self.hidden_dim)
            self.q_out = nn.Linear(self.hidden_dim, 1)
        else:
            # Direct concatenation → Q
            self.q_out = nn.Linear(self.GCN_out_dim * self.num_nodes + a_dim, 1)

        # -------------------------------------------------------------------
        # Adaptive adjacency module
        # -------------------------------------------------------------------
        self.multi_head_A = multi_head_A(
            head=cfg.head_num, node_embedding=cfg.node_embedding,
            num_nodes=self.num_nodes, device=device,
            epsilon=cfg.epsilon, aggregate=self.multi_head_fuse
        )

        # -------------------------------------------------------------------
        # Temporal aggregation
        # -------------------------------------------------------------------
        self.TCN = nn.Conv2d(
            self.GCN_out_dim, self.TCN_out_dim,
            kernel_size=(1, self.time_step), padding=(0, 0), stride=(1, 1), bias=True
        )
        self.gru = GRU(
            length=self.time_step, in_dim=self.GCN_out_dim,
            hidden_dim=self.GCN_out_dim * 2, out_dim=self.TCN_out_dim, device=self.device
        )
        self.TCN_adj = nn.Linear(self.time_step, 1)
        self.LSTM    = nn.LSTM(self.num_nodes, self.num_nodes, batch_first=True)

    def forward(self, s, a):
        """Forward pass: reshape state → GCN → concat action → Q-value.

        Args:
            s (Tensor): Flattened state (B, num_nodes * time_step).
            a (Tensor): Action vector (B, a_dim).

        Returns:
            Tensor: Scalar Q-value, shape (B, 1).
        """
        # -------------------------------------------------------------------
        # Reshape flat state into graph-structured tensor (B, N, C=1, T)
        # -------------------------------------------------------------------
        if self.time_step == 1:
            s = s.reshape(-1, self.num_nodes, 1, 1)
        elif self.time_step > 1:
            s = s.unsqueeze(-1).reshape(-1, self.num_nodes, 1, self.time_step)

        # -------------------------------------------------------------------
        # Feature lifting
        # -------------------------------------------------------------------
        if self.start_dim > 1:
            s = F.relu(self.fc0s(s))

        # -------------------------------------------------------------------
        # Compute adaptive adjacency
        # -------------------------------------------------------------------
        new_supports = None
        if self.adaptive_GCN:
            if not self.multi_head_fuse:
                self.adp     = self.multi_head_A(s if self.adaptive_GCN else None)
                new_supports = self.supports + list(self.adp)
            else:
                self.adp, self.adp_fuse = self.multi_head_A(s if self.adaptive_GCN else None)
                new_supports = self.supports + list(self.adp_fuse)
        else:
            new_supports = self.supports

        # -------------------------------------------------------------------
        # Graph Convolution (1 or 2 layers)
        # -------------------------------------------------------------------
        if self.GCN_layer < 2:
            s = F.relu(self.gconv(s, new_supports))
            if self.time_step == 1:
                s = s.reshape(-1, self.GCN_out_dim * self.num_nodes)
            elif self.time_step > 1:
                s = s.permute(0, 1, 3, 2)
                s = F.relu(self.TCN(s)).squeeze(-1).reshape(
                    -1, self.TCN_out_dim * self.num_nodes
                )
        else:
            # Two GCN layers with residual connection (under construction)
            x        = F.relu(self.gconv(x, new_supports))
            residual = x
            x        = F.relu(self.gconv1(x, new_supports))
            x        = (x + residual).reshape(-1, self.GCN_out_dim * self.num_nodes)

        # -------------------------------------------------------------------
        # Fuse GCN state embedding with action, then compute Q-value
        # -------------------------------------------------------------------
        x = torch.cat([s, a], dim=1)    # Concatenate along feature axis
        if self.hidden_dim is not None:
            x = F.relu(self.fcsa(x))    # Optional non-linear mixing
        actions_value = self.q_out(x)   # Scalar Q-value

        return actions_value
