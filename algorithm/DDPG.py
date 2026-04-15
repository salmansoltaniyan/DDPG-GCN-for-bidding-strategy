# =============================================================================
# DDPG Agent — Deep Deterministic Policy Gradient
# =============================================================================
# A single-agent DDPG implementation with:
#   - Replay memory buffer (circular/ring buffer)
#   - Separate Actor and Critic eval/target network pairs
#   - Soft (Polyak) target-network updates
#   - TD-error Critic loss + deterministic policy gradient Actor loss
# =============================================================================

import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# DDPG Class
# =============================================================================

class DDPG:
    """Deep Deterministic Policy Gradient (DDPG) agent for continuous action spaces.

    Maintains two pairs of networks (eval + target) for both the Actor and Critic.
    The target networks are updated slowly (soft update) to stabilise training.

    Args:
        s_dim (int): Dimensionality of the state/observation space.
        a_dim (int): Dimensionality of the action space.
        ANet (nn.Module): Constructor for the Actor network class.
        CNet (nn.Module): Constructor for the Critic network class.
        memory_capacity (int): Maximum number of transitions stored in the replay buffer.
        gamma (float): Discount factor for future rewards.
        lr_a (float): Learning rate for the Actor optimiser.
        lr_c (float): Learning rate for the Critic optimiser.
    """

    def __init__(self, s_dim, a_dim, ANet, CNet,
                 memory_capacity=1000, gamma=0.0, lr_a=0.001, lr_c=0.001):

        # --- Dimension bookkeeping ---
        self.a_dim, self.s_dim = a_dim, s_dim
        self.gamma = gamma                          # Discount factor (γ)
        self.memory_capacity = memory_capacity

        # --- Replay buffer ---
        # Each row stores: [state | action | reward | next_state]
        # Total columns = s_dim + a_dim + 1 + s_dim = s_dim*2 + a_dim + 1
        self.memory = np.zeros(
            (self.memory_capacity, s_dim * 2 + a_dim + 1), dtype=np.float32
        )
        self.pointer = 0  # Points to the next write index (wraps around)

        # --- Actor networks (eval + target) ---
        self.Actor_eval   = ANet(s_dim, a_dim)   # Trained actor
        self.Actor_target = ANet(s_dim, a_dim)   # Slowly-updated target actor

        # --- Critic networks (eval + target) ---
        self.Critic_eval   = CNet(s_dim, a_dim)  # Trained critic
        self.Critic_target = CNet(s_dim, a_dim)  # Slowly-updated target critic

        # --- Optimisers ---
        self.atrain = torch.optim.Adam(self.Actor_eval.parameters(),  lr=lr_a)
        self.ctrain = torch.optim.Adam(self.Critic_eval.parameters(), lr=lr_c)

        # --- Loss function for Critic (TD error) ---
        self.loss_td = nn.MSELoss()

    # -------------------------------------------------------------------------
    # Action Selection
    # -------------------------------------------------------------------------

    def choose_action(self, s):
        """Select a deterministic action for a given state using the eval Actor.

        Args:
            s (array-like): Current state observation.

        Returns:
            torch.Tensor: Chosen action (detached from the computation graph).
        """
        s = torch.unsqueeze(torch.FloatTensor(s), 0)
        return self.Actor_eval(s)[0].detach()

    # -------------------------------------------------------------------------
    # Learning / Network Update
    # -------------------------------------------------------------------------

    def learn(self, batch_size=100, tau=0.01):
        """Sample a mini-batch from the replay buffer and perform one gradient step.

        Steps performed:
        1. Soft-update target networks:  θ_target ← (1-τ)·θ_target + τ·θ_eval
        2. Sample a random mini-batch of transitions.
        3. Update Actor by maximising the expected Q-value (policy gradient).
        4. Update Critic by minimising the TD error (Bellman residual).

        Args:
            batch_size (int): Number of transitions sampled per update.
            tau (float): Soft-update interpolation factor (0 < τ << 1).
        """

        # --- Step 1: Soft update of target networks (Polyak averaging) ---
        # θ_target ← (1 - τ) · θ_target  +  τ · θ_eval
        for x in self.Actor_target.state_dict().keys():
            eval('self.Actor_target.' + x + '.data.mul_((1 - tau))')
            eval('self.Actor_target.' + x + '.data.add_(tau*self.Actor_eval.' + x + '.data)')
        for x in self.Critic_target.state_dict().keys():
            eval('self.Critic_target.' + x + '.data.mul_((1 - tau))')
            eval('self.Critic_target.' + x + '.data.add_(tau*self.Critic_eval.' + x + '.data)')

        # --- Step 2: Sample a random mini-batch from the replay buffer ---
        indices = np.random.choice(self.memory_capacity, batch_size)
        bt  = self.memory[indices, :]                                   # (batch, cols)
        bs  = torch.FloatTensor(bt[:, :self.s_dim])                     # Current states
        ba  = torch.FloatTensor(bt[:, self.s_dim: self.s_dim + self.a_dim])  # Actions taken
        br  = torch.FloatTensor(bt[:, -self.s_dim - 1: -self.s_dim])   # Rewards
        bs_ = torch.FloatTensor(bt[:, -self.s_dim:])                    # Next states

        # --- Step 3: Actor update — maximise Q(s, π(s)) ---
        a       = self.Actor_eval(bs)       # Current policy's actions
        q       = self.Critic_eval(bs, a)   # Q-values for those actions
        loss_a  = -torch.mean(q)            # Negative because we maximise
        self.atrain.zero_grad()
        loss_a.backward()
        self.atrain.step()

        # --- Step 4: Critic update — minimise Bellman residual (TD error) ---
        a_      = self.Actor_target(bs_)             # Target actions for next states
        q_      = self.Critic_target(bs_, a_)        # Target Q-values
        q_target = br + self.gamma * q_              # Bellman target: r + γ · Q'(s', a')
        q_v      = self.Critic_eval(bs, ba)          # Current Q-estimate for taken actions
        td_error = self.loss_td(q_target, q_v)       # MSE loss
        self.ctrain.zero_grad()
        td_error.backward()
        self.ctrain.step()

    # -------------------------------------------------------------------------
    # Experience Storage
    # -------------------------------------------------------------------------

    def store_transition(self, s, a, r, s_):
        """Store a single (s, a, r, s') transition in the circular replay buffer.

        When the buffer is full, older transitions are overwritten (FIFO).

        Args:
            s  (array-like): Current state.
            a  (array-like): Action taken.
            r  (float):      Reward received.
            s_ (array-like): Next state.
        """
        transition = np.hstack((s, a, [r], s_))          # Flatten into one row
        index = self.pointer % self.memory_capacity       # Circular index
        self.memory[index, :] = transition
        self.pointer += 1
