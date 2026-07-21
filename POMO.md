# TOP-Former + POMO: multi-start training, testing, and visualization

This document covers the POMO-style additions on top of the base TOP-Former usage described in
[`README.md`](README.md): **multi-start ("POMO") decoding** and **8-fold dihedral coordinate
augmentation**. Both are opt-in and default off, so every command in `README.md` still works
unchanged.

## What changed

Exploiting the graph symmetries used in [POMO](https://arxiv.org/abs/2010.16011):

- **POMO multi-start (`--pomo_size`)** — instead of one greedy/sampled rollout per instance, the
  encoder runs once and the decoder is unrolled `pomo_size` times in parallel ("lanes"), with
  agent 0's first move forced to a distinct customer per lane. During training this gives a
  shared **in-batch baseline** (the cross-lane mean reward, no critic network or periodic rollout
  needed) via `--baseline pomo`. At eval/visualize time, the lane with the best (min-cost) tour is
  kept.
- **8-fold augmentation (`--augment_8fold`)** — each instance's coordinates are transformed by the
  8 symmetries of the square (identity, 3 rotations, and their mirror images). Since distances
  (and therefore tour length / budget feasibility) are preserved, this is a free way to give the
  model 8 "views" of the same instance and keep the best result. Prize values are just repeated,
  not recomputed, since prize distributions (e.g. `dist`) depend on raw, un-augmented
  coordinates.
- **Model instance**: `AttentionModel(..., pomo_size=N)` — see `nets/attention_model.py`.
  `pomo_size=1` (the default) reproduces the pre-POMO code path exactly. Only the `attention`
  model (`--model attention`) supports this; `pointer`/`gpn`/`gamma` are unaffected.

Constraints enforced in `utils/options.py`:
- `1 <= pomo_size <= graph_size` (each lane forces a distinct customer as agent 0's first stop).
- `--baseline pomo` requires `pomo_size > 1`.
- `--augment_8fold` is only compatible with `--baseline` in `{None, pomo, exponential}` — not
  `rollout`/`critic`, since those precompute one baseline value per un-augmented instance.

## Train

Data generation is unchanged — see `README.md`'s `generate_data.py` commands.

Base training command (unchanged flags in bold are the new ones):
```bash
python run.py --problem top --model attention \
  --val_dataset data/1depots/const/20/val_seed4321_L2.0.pkl \
  --graph_size 20 --data_distribution const --num_agents 2 --max_length 2.0 \
  --pomo_size 20 --augment_8fold True --baseline pomo
```

| Flag | Default | Meaning |
|---|---|---|
| `--pomo_size N` | `1` | Number of multi-start lanes. `1` disables POMO. A common choice is `N = graph_size` (one lane per customer). Must not exceed `graph_size`. |
| `--augment_8fold True\|False` | `False` | Apply the 8-fold coordinate augmentation to every training batch (multiplies the effective batch size by 8). |
| `--baseline pomo` | — | Use the in-batch cross-lane mean as the REINFORCE baseline. Requires `--pomo_size > 1`. Alternative baselines: `rollout`, `critic`, `exponential`, or omit for none — see `README.md`. |

Example variants:
```bash
# 1. Reproduce prior (pre-POMO) behavior exactly — the comparison baseline
python run.py --problem top --model attention --val_dataset .../val_seed4321_L2.0.pkl \
  --graph_size 20 --data_distribution const --num_agents 2 --max_length 2.0 --baseline rollout

# 2. POMO multi-start only, no augmentation
python run.py --problem top --model attention --val_dataset .../val_seed4321_L2.0.pkl \
  --graph_size 20 --data_distribution const --num_agents 2 --max_length 2.0 \
  --pomo_size 20 --baseline pomo

# 3. POMO + 8-fold augmentation (full POMO-style training)
python run.py --problem top --model attention --val_dataset .../val_seed4321_L2.0.pkl \
  --graph_size 20 --data_distribution const --num_agents 2 --max_length 2.0 \
  --pomo_size 20 --augment_8fold True --baseline pomo

# 4. Augmentation alone (no multi-start), e.g. with an exponential baseline
python run.py --problem top --model attention --val_dataset .../val_seed4321_L2.0.pkl \
  --graph_size 20 --data_distribution const --num_agents 2 --max_length 2.0 \
  --augment_8fold True --baseline exponential
```
`--resume <checkpoint>` / `--load_path <checkpoint>` work as before. All other flags (encoder
size, learning rate, epochs, etc.) are documented in `utils/options.py` (`python run.py -h`).

## Test / Evaluate

Same `eval.py` invocation as the base README:
```bash
python eval.py data/1depots/const/20/test_seed1234_L2.0.pkl \
  --model outputs/top_const20/attention_.../ --num_agents 2
```
By default this uses whatever `pomo_size` the checkpoint was trained with (baked into the saved
args). New flags let you override at eval time:

| Flag | Default | Meaning |
|---|---|---|
| `--pomo_size N` | trained value | Override the number of lanes decoded at eval time. |
| `--augment_8fold` | off | Apply 8-fold augmentation at eval time, independent of how the model was trained. |

When either is engaged, `eval.py` forces greedy decoding and takes the best (min-cost) result
across lanes/augmented copies per instance — `--decode_strategy` must be `greedy` (the default)
and `--width` must be `0`; `sample`/`bs` (beam search) are not supported together with POMO or
augmentation.

## Visualize

Same `visualize.py` invocation as the base README:
```bash
python visualize.py --graph_size 20 --num_agents 2 --max_length 2 --data_distribution const \
  --model outputs/top_const20/attention_...
```
`visualize.py` now accepts the same `--pomo_size`/`--augment_8fold` override flags as `eval.py`,
and internally reduces over the pomo-lane and augmentation axes (keeping the min-cost tour)
before handing it to the existing plotting code — so a checkpoint trained with `pomo_size > 1`
renders correctly instead of producing a malformed plot.
```bash
# Visualize a POMO-trained checkpoint, picking its best lane
python visualize.py --graph_size 20 --num_agents 2 --max_length 2 --data_distribution const \
  --model outputs/top_const20/attention_...

# Force a different lane count / add eval-time augmentation for comparison
python visualize.py --graph_size 20 --num_agents 2 --max_length 2 --data_distribution const \
  --model outputs/top_const20/attention_... --pomo_size 20 --augment_8fold
```
Baselines (`--model aco|pso|opga|gurobi|compass`) are unaffected by these flags — they don't go
through the neural model at all.

## Architecture: call graph and file responsibilities

```mermaid
flowchart TB
    subgraph Entry["Entry points (run from top-pomo/)"]
        GEN["generate_data.py\ncreate train/val/test .pkl datasets"]
        RUN["run.py\ntrain a model"]
        EVAL["eval.py\nevaluate a checkpoint on a dataset"]
        VIS["visualize.py\nplot one solved instance"]
        BASE["problems/top/eval_baselines.py\nrun ACO/PSO/GA/Gurobi/Compass on a dataset\n(python -m problems.top.eval_baselines)"]
    end

    subgraph Config
        OPTS["utils/options.py\nCLI flags for run.py\n(incl. --pomo_size/--augment_8fold/--baseline pomo)"]
    end

    subgraph Models["nets/ — model implementations"]
        AM["attention_model.py\nAttentionModel (Transformer, POMO logic lives here)"]
        GE["graph_encoder.py\nGraphAttentionEncoder used by AttentionModel"]
        PN["pointer_network.py\nPointerNetwork + CriticNetworkLSTM"]
        GPN["gpn.py\nGraph Pointer Network"]
        GAMMA["gamma.py\nGAMMA model"]
        CN["critic_network.py\nCriticNetwork (--baseline critic)"]
    end

    subgraph Problem["problems/top/ — TOP problem definition"]
        PTOP["problem_top.py\nTOP dataset gen/loading, get_costs()"]
        STOP["state_top.py\nStateTOP: per-step env state during rollout"]
        SOLVERS["aco.py / pso.py / opga.py / gurobi.py / compass.py\nnon-neural baseline solvers"]
    end

    subgraph Training["utils/ — training & baselines"]
        TRAIN["train.py\ntrain_epoch/validate/rollout\napplies --augment_8fold per batch"]
        RB["reinforce_baselines.py\nNoBaseline/Exponential/Critic/Rollout/PomoBaseline"]
        LOG["log_utils.py\nTensorBoard logging"]
    end

    subgraph Shared["utils/ — shared helpers"]
        FUNC["functions.py\nload_model, load_problem, adapt_top,\ndo_batch_rep, augment_xy_data_by_8_fold, sample_many"]
        DATA["data_utils.py\nset_seed, save/load_dataset, str2bool, assign_colors"]
        BS["beam_search.py\nbeam_search() used by AttentionModel/PointerNetwork"]
        TF["tensor_functions.py\ncompute_in_batches"]
        BM["boolmask.py\nmask encode/decode helpers used by StateTOP"]
    end

    GEN --> DATA

    RUN --> OPTS
    RUN --> FUNC
    RUN --> AM
    RUN --> PN
    RUN --> GAMMA
    RUN --> GPN
    RUN --> CN
    RUN --> RB
    RUN --> TRAIN

    TRAIN --> AM
    TRAIN --> FUNC
    TRAIN --> LOG
    RB --> TRAIN

    EVAL --> FUNC
    EVAL --> DATA

    VIS --> FUNC
    VIS --> DATA
    VIS --> AM
    VIS --> PN
    VIS --> GPN
    VIS --> SOLVERS

    BASE --> SOLVERS
    BASE --> FUNC

    AM --> GE
    AM --> BS
    AM --> FUNC
    AM --> TF

    FUNC --> PTOP
    PTOP --> STOP
    PTOP --> BS
    STOP --> BM
```

### File-by-file reference

| File | Role |
|---|---|
| `generate_data.py` | Generates train/val/test `.pkl` datasets for a set of graph sizes / budgets. |
| `run.py` | Entry point for training: wires `options → problem → model → baseline → utils.train.train_epoch`. |
| `eval.py` | Loads a checkpoint and evaluates it on one or more datasets (greedy/sample/beam search, or POMO/augmented greedy). |
| `visualize.py` | Solves and plots a single random instance with a trained model or a non-neural baseline. |
| `utils/options.py` | Single source of truth for all `run.py` CLI flags, including `--pomo_size`/`--augment_8fold`/`--baseline`. |
| `utils/train.py` | Training/validation loop (`train_epoch`, `validate`, `rollout`); applies `--augment_8fold` per batch and reduces POMO cost for logging/rollout. |
| `utils/reinforce_baselines.py` | REINFORCE baseline strategies: `NoBaseline`, `ExponentialBaseline`, `CriticBaseline`, `RolloutBaseline`, `PomoBaseline` (new — in-batch cross-lane mean). |
| `utils/functions.py` | Shared utilities: `load_model`/`load_problem`, `adapt_top` (flattens per-agent tours), `do_batch_rep`, `augment_xy_data_by_8_fold` (new), `sample_many`. |
| `utils/data_utils.py` | Seeding, dataset save/load, small CLI helpers (`str2bool`), plotting color assignment. |
| `utils/beam_search.py` | Generic beam search used by `AttentionModel`/`PointerNetwork` decoding. |
| `utils/log_utils.py` | TensorBoard logging of training values. |
| `utils/tensor_functions.py` | `compute_in_batches` for memory-bounded batched evaluation. |
| `utils/boolmask.py` | Bit-packed boolean mask helpers used by `StateTOP` to track visited nodes efficiently. |
| `nets/attention_model.py` | `AttentionModel` — the Transformer model; owns the POMO multi-start decoding logic (`pomo_size`, forced first move, in-batch lane folding). |
| `nets/graph_encoder.py` | `GraphAttentionEncoder`, the Transformer encoder used inside `AttentionModel`. |
| `nets/pointer_network.py` | Pointer Network model + its LSTM critic. |
| `nets/gpn.py` | Graph Pointer Network model. |
| `nets/gamma.py` | GAMMA model. |
| `nets/critic_network.py` | Critic network used when `--baseline critic`. |
| `problems/top/problem_top.py` | `TOP` problem class: dataset generation/loading and `get_costs` (reward = total prize collected). |
| `problems/top/state_top.py` | `StateTOP`: step-by-step environment state (visited mask, remaining budget per agent) consumed during decoding. |
| `problems/top/{aco,pso,opga,gurobi,compass}.py` | Non-neural baseline solvers (Ant Colony Optimization, Particle Swarm Optimization, Genetic Algorithm, exact Gurobi, Compass) used by `visualize.py` and `eval_baselines.py`. |
| `problems/top/eval_baselines.py` | Batch-evaluates the non-neural baselines over a dataset (`python -m problems.top.eval_baselines`). |
