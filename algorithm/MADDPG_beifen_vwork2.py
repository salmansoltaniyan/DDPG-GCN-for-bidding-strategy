# =============================================================================
# MADDPG Agent Implementations
# =============================================================================
# This module provides two MADDPG-based agent classes:
#
#   1. MADDPG_true  — Standard MADDPG / DDPG agent with an optional
#                     Prioritised Experience Replay (PER) buffer.
#                     Supports both MADDPG (centralised critic) and
#                     DDPG (decentralised critic) configurations.
#
#   2. MADDPG_GCN   — Extended agent where the Actor/Critic networks
#                     incorporate a Graph Convolutional Network (GCN)
#                     to capture inter-agent structural relationships.
#
# Both classes share the same high-level API:
#   - __init__      : Network construction + buffer initialisation + checkpoint loading
#   - choose_action : Deterministic action selection via the eval Actor
#   - learn         : One gradient step (soft-target update + batch update)
#   - save_model    : Persist eval network weights to disk
#   - store_transition / store_experience : Add transitions to the replay buffer
# =============================================================================

import math
import os

import numpy as np
import torch
import torch.nn as nn
import copy
import pandas as pd

from collections import namedtuple, deque
import random
import pytz
from collections import namedtuple
from algorithm.model import compute_matrix_dissimilarity_loss


# =============================================================================
# MADDPG_true — Standard MADDPG / DDPG Agent
# =============================================================================

class MADDPG_true:
    """Standard MADDPG or DDPG agent with optional Prioritised Experience Replay.

    In MADDPG mode the Critic has access to the joint (all-agent) states and
    actions (centralised training, decentralised execution).  In DDPG mode each
    agent's Critic sees only its own state and action.

    Args:
        agent_id (int): Unique index of this agent.
        agent_flag (int): 1 if this is a learning agent, 0 if it acts as environment.
        model_name (str): 'MADDPG' or 'DDPG'.
        s_dim (int): Per-agent state dimensionality.
        a_dim (int): Per-agent action dimensionality.
        n_agents (int): Total number of participants (agents + non-agents).
        n_agents_gen (int): Number of generator-type participants.
        n_agents_true (int): Number of true learning agents (agent_flag == 1).
        ANet (nn.Module): Actor network constructor.
        CNet (nn.Module): Critic network constructor.
        true_gen_a (float): Fixed action value for non-agent generators.
        true_load_a (float): Fixed action value for non-agent loads.
        true_gamma_a (float, optional): Fixed gamma action for non-agents (if applicable).
        MADDPG_critic_input (bool): If True, Critic uses all agents' data;
                                    if False, only true agents' data.
        memory_capacity (int): Replay buffer size.
        gamma (float): Discount factor.
        lr_a (float): Actor learning rate.
        lr_c (float): Critic learning rate.
        per (bool): Enable Prioritised Experience Replay.
        device (str): Torch device string ('cpu' or 'cuda').
        save_rate (int): Save model every N training steps.
        evaluate_begin_step (int): Step from which periodic saving begins.
        episode_length (int): Number of steps per episode.
        save_dir (str): Root directory for model checkpoints.
        experiment_id (int): Experiment identifier (used for sub-directory naming).
        batch_size (int): Mini-batch size for network updates.
        mode (str): 'train' or 'test'.
        test_round (int): Checkpoint step index to load when mode == 'test'.
        save_checkpoint (bool): Whether to periodically save model checkpoints.
        soft_rate (float): Soft-update (Polyak) interpolation factor τ.
    """

    def __init__(self, agent_id, agent_flag, model_name, s_dim, a_dim,
                 n_agents, n_agents_gen, n_agents_true, ANet, CNet,
                 true_gen_a, true_load_a, true_gamma_a=None,
                 MADDPG_critic_input=True, memory_capacity=1000,
                 gamma=0.0, lr_a=0.001, lr_c=0.001, per=False,
                 device='cpu', save_rate=480, evaluate_begin_step=2000,
                 episode_length=24, save_dir='./model', experiment_id=0,
                 batch_size=128, mode='train', test_round=3120,
                 save_checkpoint=False, soft_rate=0.01):

        # -------------------------------------------------------------------
        # Identity & configuration
        # -------------------------------------------------------------------
        self.agent_id    = agent_id
        self.device      = device
        self.agent_flag  = agent_flag       # 1 = learning agent, 0 = environment actor
        self.model_name  = model_name       # 'MADDPG' or 'DDPG'

        # Fixed bid/action values for non-learning participants
        self.true_gen_a, self.true_load_a, self.true_gamma_a = (
            true_gen_a, true_load_a, true_gamma_a
        )

        # Dimension bookkeeping
        self.a_dim, self.s_dim, self.n_agent, self.n_agents_gen = (
            a_dim, s_dim, n_agents, n_agents_gen
        )

        self.gamma        = gamma
        self.soft_rate    = soft_rate
        self.batch_size   = batch_size

        # -------------------------------------------------------------------
        # Actor networks — decentralised (each agent has its own actor)
        # -------------------------------------------------------------------
        self.Actor_eval   = ANet(s_dim, a_dim).to(device)
        self.Actor_target = ANet(s_dim, a_dim).to(device)
        self.MADDPG_critic_input = MADDPG_critic_input

        # -------------------------------------------------------------------
        # Critic networks — centralised input varies by config
        # -------------------------------------------------------------------
        if model_name == 'MADDPG' and MADDPG_critic_input:
            # All agents (incl. non-agents) contribute to the critic input
            self.Critic_eval   = CNet(s_dim * n_agents, a_dim * n_agents).to(device)
            self.Critic_target = CNet(s_dim * n_agents, a_dim * n_agents).to(device)
        elif model_name == 'MADDPG' and (not MADDPG_critic_input):
            # Only true learning agents contribute to the critic input
            self.Critic_eval   = CNet(s_dim * n_agents_true, a_dim * n_agents_true).to(device)
            self.Critic_target = CNet(s_dim * n_agents_true, a_dim * n_agents_true).to(device)
        elif model_name == 'DDPG':
            # Decentralised critic: sees only this agent's own state/action
            self.Critic_eval   = CNet(s_dim, a_dim).to(device)
            self.Critic_target = CNet(s_dim, a_dim).to(device)

        # -------------------------------------------------------------------
        # Optimisers and loss
        # -------------------------------------------------------------------
        self.atrain  = torch.optim.Adam(self.Actor_eval.parameters(),  lr=lr_a)
        self.ctrain  = torch.optim.Adam(self.Critic_eval.parameters(), lr=lr_c)
        self.loss_td = nn.MSELoss()   # TD-error (Bellman residual) loss for Critic

        # -------------------------------------------------------------------
        # Training step counter and checkpoint configuration
        # -------------------------------------------------------------------
        self.train_step          = memory_capacity  # Step counter (starts after buffer fills)
        self.save_rate           = save_rate
        self.evaluate_begin_step = evaluate_begin_step
        self.episode_length      = episode_length
        self.save_dir            = save_dir
        self.experiment_id       = experiment_id
        self.mode                = mode
        self.save_checkpoint     = save_checkpoint

        # -------------------------------------------------------------------
        # Replay buffer (standard ring buffer or PER tree)
        # -------------------------------------------------------------------
        self.memory_capacity, self.per = memory_capacity, per
        if self.per:
            # Prioritised Experience Replay (SumTree-based)
            self.memory = ReplayTree(self.memory_capacity)
        else:
            # Standard circular replay buffer: each row = [s | a | r | s']
            self.memory  = np.zeros(
                (self.memory_capacity, s_dim * 2 + a_dim + 1), dtype=np.float32
            )
            self.pointer = 0  # Write pointer

        # -------------------------------------------------------------------
        # Model save directory (per-experiment, per-agent)
        # -------------------------------------------------------------------
        self.model_path = os.path.join(
            self.save_dir, 'ex_%d' % self.experiment_id, 'agent_%d' % self.agent_id
        )
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)

        # -------------------------------------------------------------------
        # Load pre-trained weights in test mode (only for learning agents)
        # -------------------------------------------------------------------
        if self.mode == 'test' and agent_flag == 1:
            self.Actor_eval.load_state_dict(
                torch.load(self.model_path + '/{}_actor_params.pkl'.format(test_round))
            )
            self.Critic_eval.load_state_dict(
                torch.load(self.model_path + '/{}_critic_params.pkl'.format(test_round))
            )
            print('Agent {} successfully loaded actor_network: {}'.format(
                self.agent_id,
                self.model_path + '/{}_actor_params.pkl'.format(test_round)
            ))
            print('Agent {} successfully loaded critic_network: {}'.format(
                self.agent_id,
                self.model_path + '/{}_critic_params.pkl'.format(test_round)
            ))

    # -------------------------------------------------------------------------
    # Action Selection
    # -------------------------------------------------------------------------

    def choose_action(self, s):
        """Select a deterministic action for the given state using the eval Actor.

        Args:
            s (array-like): Current state observation.

        Returns:
            torch.Tensor: Chosen action (detached from the computation graph).
        """
        s = torch.unsqueeze(torch.FloatTensor(s), 0).to(self.device)
        return self.Actor_eval(s)[0].detach()

    # -------------------------------------------------------------------------
    # Learning / Network Update
    # -------------------------------------------------------------------------

    def learn(self, memory_all, agents_list, agent_true_id):
        """Perform one gradient update step for both Actor and Critic.

        Workflow:
        1. Soft-update (Polyak) both Actor and Critic target networks.
        2. Sample a mini-batch from the individual replay buffer.
        3. For MADDPG: gather joint states/actions from all agents' buffers
           to form the centralised critic input.
        4. Compute and backpropagate Actor and Critic losses.
        5. Conditionally save a model checkpoint.

        Args:
            memory_all (list): List of replay buffers (one per agent).
            agents_list (list): List of all MADDPG_true agent objects.
            agent_true_id (list[int]): Indices of agents with agent_flag == 1.
        """
        tau = self.soft_rate

        # -----------------------------------------------------------------
        # Step 1: Soft update of target networks (Polyak averaging)
        # -----------------------------------------------------------------
        # θ_target ← (1 - τ) · θ_target + τ · θ_eval
        # This prevents the target from changing too rapidly, stabilising training.
        for x in self.Actor_target.state_dict().keys():
            eval('self.Actor_target.' + x + '.data.mul_((1 - tau))')
            eval('self.Actor_target.' + x + '.data.add_(tau*self.Actor_eval.' + x + '.data)')
        for x in self.Critic_target.state_dict().keys():
            eval('self.Critic_target.' + x + '.data.mul_((1 - tau))')
            eval('self.Critic_target.' + x + '.data.add_(tau*self.Critic_eval.' + x + '.data)')

        # -----------------------------------------------------------------
        # Step 2: Sample a mini-batch from this agent's replay buffer
        # -----------------------------------------------------------------
        if self.per:
            # PER: sample with priorities; also retrieve importance weights
            experiences, indices, weights, data_indices = self.memory.sample(self.batch_size)
            weights = weights.to(self.device)
            bt  = torch.FloatTensor(np.array(experiences)).to(self.device)
        else:
            # Uniform random sampling
            indices = np.random.choice(self.memory_capacity, self.batch_size)  # (batch,)
            bt  = torch.FloatTensor(self.memory[indices, :]).to(self.device)   # (batch, cols)

        # Parse individual components from the batch
        bs  = bt[:, :self.s_dim]                           # Current states
        ba  = bt[:, self.s_dim: self.s_dim + self.a_dim]  # Actions taken
        br  = bt[:, -self.s_dim - 1: -self.s_dim]         # Rewards
        bs_ = bt[:, -self.s_dim:]                          # Next states

        # -----------------------------------------------------------------
        # Step 3: MADDPG — build joint (all-agent) state/action tensors
        # -----------------------------------------------------------------
        if self.model_name == 'MADDPG':
            if self.MADDPG_critic_input:
                # Gather transitions from ALL agents (incl. non-agents)
                if not self.per:
                    bt_all = [torch.FloatTensor(i[indices, :]) for i in memory_all]
                else:
                    bt_all = [
                        torch.FloatTensor(np.vstack(memory.tree.data)[data_indices, :])
                        for memory in memory_all
                    ]
            else:
                # Gather transitions from ONLY the true learning agents
                if not self.per:
                    bt_all = [
                        torch.FloatTensor(g[indices, :])
                        for id, g in enumerate(memory_all)
                        if agents_list[id].agent_flag == 1
                    ]
                else:
                    bt_all = [
                        torch.FloatTensor(np.vstack(g.tree.data)[data_indices, :])
                        for id, g in enumerate(memory_all)
                        if agents_list[id].agent_flag == 1
                    ]

            # Move all tensors to the target device in one pass (GPU parallelism)
            bt_all = [t.to(self.device) for t in bt_all]

            # Extract per-agent components
            bs_all  = [i[:, :self.s_dim] for i in bt_all]                           # States
            ba_all  = [i[:, self.s_dim: self.s_dim + self.a_dim] for i in bt_all]   # Actions
            bs_all_ = [i[:, -self.s_dim:] for i in bt_all]                          # Next states

            # Compute target actions for the *next* states (no gradient needed)
            with torch.no_grad():
                if self.MADDPG_critic_input:
                    if self.true_gamma_a is not None:
                        # Non-agents use their fixed action; true agents use their target actor
                        ba_all_ = [
                            (agent.Actor_target(bs_all_[id])
                             if agent.agent_flag == 1
                             else (torch.ones((self.batch_size, self.a_dim))
                                   * torch.tensor([self.true_gen_a, self.true_gamma_a])
                                   if id < self.n_agents_gen
                                   else torch.ones((self.batch_size, self.a_dim))
                                   * torch.tensor([self.true_load_a, self.true_gamma_a])))
                            for id, agent in enumerate(agents_list)
                        ]
                    else:
                        ba_all_ = [
                            (agent.Actor_target(bs_all_[id])
                             if agent.agent_flag == 1
                             else (torch.ones((self.batch_size, self.a_dim)) * self.true_gen_a
                                   if id < self.n_agents_gen
                                   else torch.ones((self.batch_size, self.a_dim)) * self.true_load_a))
                            for id, agent in enumerate(agents_list)
                        ]
                else:
                    # Only true agents contribute to the target critic input
                    ba_all_ = [agents_list[g].Actor_target(bs_all_[i])
                                for i, g in enumerate(agent_true_id)]

            # Inject this agent's current policy actions into the joint action list
            # (to allow gradient flow through the actor)
            if self.MADDPG_critic_input:
                actor_input_ba_all = copy.deepcopy(ba_all)
                actor_input_ba_all[self.agent_id] = self.Actor_eval(bs)
            else:
                idx = int(np.where(np.array(agent_true_id) == self.agent_id)[0])
                actor_input_ba_all = copy.deepcopy(ba_all)
                actor_input_ba_all[idx] = self.Actor_eval(bs)

            # Concatenate per-agent tensors into single joint tensors
            bs_all  = torch.cat(bs_all,  dim=1)
            ba_all  = torch.cat(ba_all,  dim=1)
            bs_all_ = torch.cat(bs_all_, dim=1)
            ba_all_ = [t.to(self.device) for t in ba_all_]   # Ensure all on correct device
            ba_all_ = torch.cat(ba_all_, dim=1)
            actor_input_ba_all = torch.cat(actor_input_ba_all, dim=1)

            # -------------------------------------------------------------
            # Step 4a: Critic loss
            # -------------------------------------------------------------
            q_       = self.Critic_target(bs_all_, ba_all_).detach()  # Target Q-values
            q_v      = self.Critic_eval(bs_all, ba_all)                # Current Q-estimates
            q_target = br + self.gamma * q_                            # Bellman target

            if self.per:
                # PER: weight the loss by importance-sampling weights
                td_errors = q_target - q_v
                self.memory.batch_update(indices, td_errors.cpu().detach().numpy())
                loss_c = (weights * td_errors.pow(2)).mean()
            else:
                loss_c = self.loss_td(q_target, q_v)

            # -------------------------------------------------------------
            # Step 4b: Actor loss — maximise Q(s_joint, π(s_i), a_{-i})
            # -------------------------------------------------------------
            q      = self.Critic_eval(bs_all, actor_input_ba_all)
            loss_a = -torch.mean(q)  # Negative sign: we *maximise* Q

        # -----------------------------------------------------------------
        # DDPG branch — decentralised (single-agent) critic
        # -----------------------------------------------------------------
        elif self.model_name == 'DDPG':
            # Actor loss
            a      = self.Actor_eval(bs)
            q      = self.Critic_eval(bs, a)
            loss_a = -torch.mean(q)

            # Critic loss (Bellman residual)
            a_       = self.Actor_target(bs_)
            q_       = self.Critic_target(bs_, a_)
            q_v      = self.Critic_eval(bs, ba)
            q_target = br + self.gamma * q_
            loss_c   = self.loss_td(q_target, q_v)

        # -----------------------------------------------------------------
        # Step 5: Apply gradients (Actor first, then Critic)
        # -----------------------------------------------------------------
        # Note: ordering matters — updating Critic first can cause gradient
        # computation errors due to PyTorch's graph tracking.
        self.atrain.zero_grad()
        loss_a.backward()    # Actor gradient
        self.atrain.step()

        self.ctrain.zero_grad()
        loss_c.backward()    # Critic gradient
        self.ctrain.step()

        # -----------------------------------------------------------------
        # Step 6: Periodic checkpoint save
        # -----------------------------------------------------------------
        if (self.save_checkpoint
                and (self.train_step >= self.evaluate_begin_step)
                and (self.train_step % self.save_rate == 0)
                and (self.mode == 'train')):
            self.save_model(self.train_step)

        self.train_step += 1  # Increment global training step counter

    # -------------------------------------------------------------------------
    # Checkpoint I/O
    # -------------------------------------------------------------------------

    def save_model(self, train_step):
        """Save the current eval Actor and Critic network weights to disk.

        Files are saved as: <model_path>/<train_step>_actor_params.pkl
                            <model_path>/<train_step>_critic_params.pkl

        Args:
            train_step (int): Current training step (used as filename prefix).
        """
        num = str(train_step)
        torch.save(self.Actor_eval.state_dict(),
                   self.model_path + '/' + num + '_actor_params.pkl')
        torch.save(self.Critic_eval.state_dict(),
                   self.model_path + '/' + num + '_critic_params.pkl')
        print('Agent {}'.format(self.agent_id), 'checkpoint step', num, 'saved')

    # -------------------------------------------------------------------------
    # Experience Storage
    # -------------------------------------------------------------------------

    def store_transition(self, s, a, r, s_):
        """Store a (s, a, r, s') transition in the standard circular replay buffer.

        Args:
            s  (array-like): Current state.
            a  (array-like): Action taken.
            r  (float):      Reward received.
            s_ (array-like): Next state.
        """
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % self.memory_capacity  # Circular write index
        self.memory[index, :] = transition
        self.pointer += 1

    def store_experience(self, s, a, r, s_, done):
        """Store a transition in the Prioritised Experience Replay (PER) tree.

        Args:
            s    (array-like): Current state.
            a    (array-like): Action taken.
            r    (float):      Reward received.
            s_   (array-like): Next state.
            done (bool):       Whether the episode terminated after this step.
        """
        experience = np.hstack((s, a, [r], s_))
        self.memory.push(experience, 1)   # Initial priority = 1 (max priority for new samples)


# =============================================================================
# MADDPG_GCN — MADDPG/DDPG Agent with Graph Convolutional Network
# =============================================================================

class MADDPG_GCN:
    """MADDPG or DDPG agent whose Actor/Critic networks embed a GCN encoder.

    The GCN layer captures the structural (graph-theoretic) relationships
    among market participants, enabling each agent to reason about the
    network topology when forming bidding strategies.

    The API mirrors MADDPG_true; the main differences are:
     - ANet / CNet receive `cfg` (configuration object) for GCN hyper-parameters.
     - An adaptive adjacency matrix can be learned end-to-end.
     - Loss values are stored as instance attributes (loss_a, loss_c, etc.)
       for monitoring purposes.

    Args:
        (Same as MADDPG_true, plus:)
        cfg: Configuration object carrying GCN hyper-parameters
             (adaptive_GCN, GCN_out_dim, num_nodes, etc.).
    """

    def __init__(self, agent_id, agent_flag, model_name, s_dim, a_dim,
                 n_agents, n_agents_gen, n_agents_true, ANet, CNet,
                 true_gen_a, true_load_a, true_gamma_a=None,
                 MADDPG_critic_input=True, memory_capacity=1000,
                 gamma=0.0, lr_a=0.001, lr_c=0.001, per=False,
                 device='cpu', save_rate=480, evaluate_begin_step=2000,
                 episode_length=24, save_dir='./model', experiment_id=0,
                 batch_size=128, mode='train', test_round=3120,
                 save_checkpoint=False, cfg=None):

        # -------------------------------------------------------------------
        # GCN-specific config flag
        # -------------------------------------------------------------------
        self.adaptive_GCN = cfg.adaptive_GCN  # Whether to learn the adjacency matrix

        # -------------------------------------------------------------------
        # Identity & configuration (same as MADDPG_true)
        # -------------------------------------------------------------------
        self.agent_id    = agent_id
        self.device      = device
        self.agent_flag  = agent_flag
        self.model_name  = model_name
        self.true_gen_a, self.true_load_a, self.true_gamma_a = (
            true_gen_a, true_load_a, true_gamma_a
        )
        self.a_dim, self.s_dim, self.n_agent, self.n_agents_gen = (
            a_dim, s_dim, n_agents, n_agents_gen
        )
        self.gamma      = gamma
        self.batch_size = batch_size

        # -------------------------------------------------------------------
        # Actor networks — GCN-augmented
        # -------------------------------------------------------------------
        # DDPG uses GCN+DDPG (second paper); MADDPG uses GCN+MADDPG (third paper)
        if model_name == 'DDPG':
            self.Actor_eval   = ANet(s_dim, a_dim, cfg, device=device).to(device)
            self.Actor_target = ANet(s_dim, a_dim, cfg, device=device).to(device)
        elif model_name == 'MADDPG':
            self.Actor_eval   = ANet(s_dim, a_dim, cfg=cfg).to(device)
            self.Actor_target = ANet(s_dim, a_dim, cfg=cfg).to(device)

        self.MADDPG_critic_input = MADDPG_critic_input

        # Loss tracking attributes (updated each learning step for logging)
        self.loss_a, self.loss_c, self.loss_a_KL, self.loss_c_KL = 0, 0, 0, 0

        # -------------------------------------------------------------------
        # Critic networks — GCN-augmented, centralised or decentralised
        # -------------------------------------------------------------------
        if model_name == 'MADDPG' and MADDPG_critic_input:
            # All agents contribute to the critic (joint observation + action)
            self.Critic_eval   = CNet(s_dim * n_agents, a_dim * n_agents, cfg, device=device).to(device)
            self.Critic_target = CNet(s_dim * n_agents, a_dim * n_agents, cfg, device=device).to(device)
        elif model_name == 'MADDPG' and (not MADDPG_critic_input):
            # Only true learning agents contribute
            self.Critic_eval   = CNet(s_dim * n_agents_true, a_dim * n_agents_true).to(device)
            self.Critic_target = CNet(s_dim * n_agents_true, a_dim * n_agents_true).to(device)
        elif model_name == 'DDPG':
            # Decentralised GCN-augmented critic
            self.Critic_eval   = CNet(s_dim, a_dim, cfg, device=device).to(device)
            self.Critic_target = CNet(s_dim, a_dim, cfg, device=device).to(device)

        # -------------------------------------------------------------------
        # Optimisers and loss
        # -------------------------------------------------------------------
        self.atrain  = torch.optim.Adam(self.Actor_eval.parameters(),  lr=lr_a)
        self.ctrain  = torch.optim.Adam(self.Critic_eval.parameters(), lr=lr_c)
        self.loss_td = nn.MSELoss()

        # -------------------------------------------------------------------
        # Training step counter and checkpoint config
        # -------------------------------------------------------------------
        self.train_step          = memory_capacity  # Start counting after buffer is filled
        self.save_rate           = save_rate
        self.evaluate_begin_step = evaluate_begin_step
        self.episode_length      = episode_length
        self.save_dir            = save_dir
        self.experiment_id       = experiment_id
        self.mode                = mode
        self.save_checkpoint     = save_checkpoint

        # -------------------------------------------------------------------
        # Standard ring-buffer replay memory (PER not used in GCN variant)
        # -------------------------------------------------------------------
        self.memory_capacity, self.per = memory_capacity, per
        self.memory  = np.zeros(
            (self.memory_capacity, s_dim * 2 + a_dim + 1), dtype=np.float32
        )
        self.pointer = 0

        # -------------------------------------------------------------------
        # Model save directory (per-experiment, per-agent)
        # -------------------------------------------------------------------
        self.model_path = os.path.join(
            self.save_dir, 'ex_%d' % self.experiment_id, 'agent_%d' % self.agent_id
        )
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)

        # -------------------------------------------------------------------
        # Load pre-trained weights in test mode (only for learning agents)
        # -------------------------------------------------------------------
        if self.mode == 'test' and agent_flag == 1:
            self.Actor_eval.load_state_dict(
                torch.load(self.model_path + '/{}_actor_params.pkl'.format(test_round))
            )
            self.Critic_eval.load_state_dict(
                torch.load(self.model_path + '/{}_critic_params.pkl'.format(test_round))
            )
            print('Agent {} successfully loaded actor_network: {}'.format(
                self.agent_id,
                self.model_path + '/{}_actor_params.pkl'.format(test_round)
            ))
            print('Agent {} successfully loaded critic_network: {}'.format(
                self.agent_id,
                self.model_path + '/{}_critic_params.pkl'.format(test_round)
            ))

    # -------------------------------------------------------------------------
    # Action Selection
    # -------------------------------------------------------------------------

    def choose_action(self, s):
        """Select a deterministic action using the GCN-augmented eval Actor.

        Args:
            s (array-like): Current state observation.

        Returns:
            torch.Tensor: Chosen action (detached from the computation graph).
        """
        s = torch.unsqueeze(torch.FloatTensor(s), 0).to(self.device)
        return self.Actor_eval(s)[0].detach()

    # -------------------------------------------------------------------------
    # Learning / Network Update
    # -------------------------------------------------------------------------

    def learn(self, memory_all, agents_list, agent_true_id, tau=0.01):
        """Perform one gradient update step for the GCN-augmented Actor and Critic.

        Workflow:
        1. Soft-update target networks.
        2. Sample a mini-batch from the ring buffer.
        3. Compute Actor and Critic losses (DDPG or MADDPG logic).
        4. Backpropagate and apply gradients.
        5. Optionally save a model checkpoint.

        Args:
            memory_all (list): Replay buffers for all agents (unused in DDPG GCN branch).
            agents_list (list): All agent objects (unused in DDPG GCN branch).
            agent_true_id (list[int]): Indices of true learning agents.
            tau (float): Soft-update factor (default 0.01).
        """

        # -----------------------------------------------------------------
        # Step 1: Soft update of target networks (Polyak averaging)
        # -----------------------------------------------------------------
        # θ_target ← (1 - τ) · θ_target + τ · θ_eval
        for x in self.Actor_target.state_dict().keys():
            eval('self.Actor_target.' + x + '.data.mul_((1 - tau))')
            eval('self.Actor_target.' + x + '.data.add_(tau*self.Actor_eval.' + x + '.data)')
        for x in self.Critic_target.state_dict().keys():
            eval('self.Critic_target.' + x + '.data.mul_((1 - tau))')
            eval('self.Critic_target.' + x + '.data.add_(tau*self.Critic_eval.' + x + '.data)')

        # -----------------------------------------------------------------
        # Step 2: Sample a mini-batch from the ring buffer
        # -----------------------------------------------------------------
        indices = np.random.choice(self.memory_capacity, self.batch_size)  # (batch,)
        bt  = torch.FloatTensor(self.memory[indices, :]).to(self.device)   # (batch, cols)
        bs  = bt[:, :self.s_dim]                           # Current states
        ba  = bt[:, self.s_dim: self.s_dim + self.a_dim]  # Actions taken
        br  = bt[:, -self.s_dim - 1: -self.s_dim]         # Rewards
        bs_ = bt[:, -self.s_dim:]                          # Next states

        # -----------------------------------------------------------------
        # Step 3: Compute Actor loss — maximise Q(s, π(s))
        # -----------------------------------------------------------------
        a      = self.Actor_eval(bs)     # Current policy actions
        q      = self.Critic_eval(bs, a) # Q-values for policy actions
        loss_a = -torch.mean(q)          # Negate because we maximise Q
        self.loss_a = loss_a.item()      # Store for monitoring

        loss_a_total = loss_a

        # -----------------------------------------------------------------
        # Step 4: Compute Critic loss — Bellman residual (TD error)
        # -----------------------------------------------------------------
        a_       = self.Actor_target(bs_)          # Target actor actions for next states
        q_       = self.Critic_target(bs_, a_)     # Target Q-values
        q_v      = self.Critic_eval(bs, ba)         # Current Q-estimate for taken actions
        q_target = br + self.gamma * q_             # Bellman target: r + γ·Q'(s', a')
        loss_c   = self.loss_td(q_target, q_v)      # MSE Bellman residual
        self.loss_c = loss_c.item()                 # Store for monitoring

        loss_c_total = loss_c

        # -----------------------------------------------------------------
        # Step 5: Backpropagate and apply gradients
        # -----------------------------------------------------------------
        self.atrain.zero_grad()
        if self.model_name == 'DDPG':
            loss_a_total.backward()  # GCN-DDPG: use total actor loss
        else:
            loss_a.backward()        # GCN-MADDPG: use standard actor loss
        self.atrain.step()

        self.ctrain.zero_grad()
        if self.model_name == 'DDPG':
            loss_c_total.backward()  # GCN-DDPG: use total critic loss
        else:
            loss_c.backward()        # GCN-MADDPG: use standard critic loss
        self.ctrain.step()

        # -----------------------------------------------------------------
        # Step 6: Periodic checkpoint save
        # -----------------------------------------------------------------
        if (self.save_checkpoint
                and (self.train_step >= self.evaluate_begin_step)
                and (self.train_step % self.save_rate == 0)
                and (self.mode == 'train')):
            self.save_model(self.train_step)

        self.train_step += 1  # Increment global training step counter

    # -------------------------------------------------------------------------
    # Checkpoint I/O
    # -------------------------------------------------------------------------

    def save_model(self, train_step):
        """Save the eval Actor and Critic weights to disk.

        Files are saved as: <model_path>/<train_step>_actor_params.pkl
                            <model_path>/<train_step>_critic_params.pkl

        Args:
            train_step (int): Current training step (used as filename prefix).
        """
        num = str(train_step)
        torch.save(self.Actor_eval.state_dict(),
                   self.model_path + '/' + num + '_actor_params.pkl')
        torch.save(self.Critic_eval.state_dict(),
                   self.model_path + '/' + num + '_critic_params.pkl')
        print('Agent {}'.format(self.agent_id), 'checkpoint step', num, 'saved')

    # -------------------------------------------------------------------------
    # Experience Storage
    # -------------------------------------------------------------------------

    def store_transition(self, s, a, r, s_):
        """Store a (s, a, r, s') transition in the circular replay buffer.

        Args:
            s  (array-like): Current state.
            a  (array-like): Action taken.
            r  (float):      Reward received.
            s_ (array-like): Next state.
        """
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % self.memory_capacity  # Circular write index
        self.memory[index, :] = transition
        self.pointer += 1

    def store_experience(self, s, a, r, s_, done):
        """Store a transition in the PER tree (placeholder for GCN variant).

        Args:
            s    (array-like): Current state.
            a    (array-like): Action taken.
            r    (float):      Reward received.
            s_   (array-like): Next state.
            done (bool):       Whether the episode terminated after this step.
        """
        experience = np.hstack((s, a, [r], s_))
        self.memory.push(experience, 1)