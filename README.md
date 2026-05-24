# Dreamer World Family

Dreamer World Family is a compact, educational implementation of a Dreamer-style
model-based reinforcement learning system built around a shared world model,
latent imagination, and multiple policy heads with different objectives.

This is not a classifier or a standard feedforward RL baseline. The project is
structured around the same core ideas that make Dreamer-style agents powerful:

- learn a latent world model from experience,
- predict future latent states with an RSSM,
- train actor and critic inside imagined rollouts,
- share one world model across multiple agents,
- let different agents diverge through different reward shaping and policy objectives.

## Core Architecture

### 1. Encoder
File: `world_model/encoder.py`

The encoder compresses raw observations into latent embeddings.

- For CartPole-style vector observations, it uses an MLP encoder.
- For image observations, it uses a CNN encoder.
- The output embedding is consumed by the RSSM posterior.

### 2. RSSM
File: `world_model/rssm.py`

The Recurrent State Space Model is the heart of the world model.

It maintains two state parts:

- deterministic hidden state, updated with a GRU,
- stochastic latent state, sampled from learned prior and posterior distributions.

The RSSM:

- predicts latent dynamics forward in time,
- computes a prior from the previous latent state and action,
- computes a posterior from the prior hidden state and encoded observation,
- trains with KL divergence between posterior and prior.

### 3. Decoder
File: `world_model/decoder.py`

The decoder reconstructs observations from latent features.

- For vector observations it uses an MLP decoder.
- For images it uses a deconvolutional decoder.
- Reconstruction loss is MSE.

### 4. Reward and Continue Heads
Files:

- `world_model/reward_head.py`
- `world_model/continue_head.py`

These heads predict:

- reward from latent features,
- continuation probability, which acts like a learned discount/termination signal.

They are trained jointly with the world model.

## Dreamer-Style Actor-Critic

Files:

- `agent/actor.py`
- `agent/critic.py`
- `agent/imagination.py`

### Actor

The actor is stochastic and produces an action distribution from latent features.

- For CartPole it uses a categorical policy.
- During imagination it uses a straight-through Gumbel-Softmax path so gradients can flow through discrete actions.
- It is trained only on imagined rollouts.

### Critic

The critic estimates value from latent features and supports lambda returns.

### Imagination

The imagination module rolls out latent trajectories using:

- the RSSM prior,
- the actor’s actions,
- the reward and continue prediction heads.

This is where the policy is trained. The actor is optimized inside imagined trajectories rather than directly from raw environment rollouts.

## Multi-Agent Family System

Files:

- `family/shared_world_model.py`
- `family/agent_A.py`
- `family/agent_B.py`

The family system shares a single world model across multiple agents.

### Shared World Model

All agents use the same encoder, RSSM, decoder, reward head, and continue head.

### Agent A: Survival Policy

Agent A emphasizes:

- predicted reward,
- continuation probability.

This pushes it toward stable behavior.

### Agent B: Novelty Policy

Agent B adds an intrinsic exploration bonus from latent feature changes.

This pushes its policy toward different, more exploratory behavior.

Because both agents use the same world model but different objectives, their policies naturally diverge.

## Replay Buffer

File: `replay_buffer/replay_buffer.py`

The replay buffer stores full trajectories and supports sampling sequential batches.

It also supports optional latent storage so the project can be extended with cached latent trajectories later.

## Environment

File: `environments/cartpole_env.py`

The default environment is Gymnasium `CartPole-v1`.

CartPole is a good educational target because it is:

- small enough to train quickly,
- discrete-action,
- easy to visualize,
- compatible with Dreamer-style latent learning.

## Training

Files:

- `training/train_world_model.py`
- `training/train_actor_critic.py`
- `training/train_family.py`

### 1. Train the World Model

This stage trains:

- encoder,
- RSSM,
- decoder,
- reward head,
- continue head.

Losses:

- reconstruction loss,
- KL divergence,
- reward prediction loss,
- continue prediction loss.

### 2. Train the Actor-Critic

This stage freezes the world model and trains:

- actor,
- critic.

The actor and critic are optimized on imagined rollouts only.

### 3. Train the Family

This stage trains two agents that share the same world model but use different objectives.

- Agent A: survival-oriented objective.
- Agent B: novelty-oriented objective.

## Visualization

File:

- `app/app.py`

The visualization app saves:

- reconstruction plots,
- latent trajectory plots,
- imagined return curves.

You can extend it to save reward curves and actor learning curves as you log training metrics.

## Flask Demo App

The repository now includes a Flask dashboard so you can test the project in a browser or deploy it on a platform.

### Run locally

```bash
python app/app.py
```

Then open:

```text
http://127.0.0.1:5000
```

### Available routes

- `/` dashboard
- `/run` POST form that launches a quick test
- `/api/health` health check
- `/api/run/world` quick world-model demo
- `/api/run/imagination` quick imagination demo
- `/api/run/family` quick multi-agent demo

### Deployment note

For Linux-based platforms you can also run:

```bash
gunicorn app.app:app
```

The Flask app writes generated plots to `app/static/generated/`, which makes them easy to serve directly from the platform.

## Installation

```bash
pip install -r requirements.txt
```

## Training Workflow

### World Model

```bash
python training/train_world_model.py --updates 100
```

### Actor-Critic

```bash
python training/train_actor_critic.py --updates 100 --horizon 5
```

### Family Training

```bash
python training/train_family.py --updates 100 --horizon 5
```

### Visualization

```bash
python app/app.py --output-dir artifacts
```

## Testing

```bash
pytest
```

The test suite checks:

- reconstruction quality,
- RSSM KL behavior,
- imagined return improvement,
- policy divergence between agents.

## Design Notes

This project follows the main Dreamer principles:

- learning is latent and model-based,
- planning happens inside imagination,
- policy learning is decoupled from direct environment optimization,
- a single world model can support multiple agents with different objectives.

It is intentionally educational, compact, and modular so you can study each piece independently and then scale it up into a larger DreamerV3-style system.
