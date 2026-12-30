# Reverse Reversi AI

An agent for the CS303 course competition platform. In reversed Reversi, the player with **fewer discs** at the end wins. The agent combines Monte Carlo Tree Search with alpha-beta search in the endgame.

## Course platform interface

The platform manages the game and calls the `AI` class in [agent.py](agent.py).

1. The platform creates an agent with `AI(chessboard_size, color, time_out)`, where the time budget is in seconds.
2. Each turn it calls `agent.go(chessboard)` with an 8 by 8 NumPy array. Black is `-1`, white is `1`, and empty squares are `0`.
3. The agent clears `candidate_list`, lists legal moves as zero-based `(row, column)` pairs, and appends its chosen move last. An empty list signals a pass.

The course platform is external to this repository. To install the agent dependencies locally, use Python 3.10 and run `python -m pip install -r requirements.txt`.

## How the agent chooses a move

| Position | Search |
| --- | --- |
| More than 16 empty squares | Monte Carlo Tree Search with heuristic move ordering, progressive bias and root-level RAVE updates |
| 16 or fewer empty squares | Iterative deepening with alpha-beta pruning, up to eight plies subject to the time budget |

In [agent.py](agent.py), rollouts mix heuristic moves (70%) with random exploration (30%) for up to 20 moves. Rapid Action Value Estimation (RAVE) lets the root reuse evidence about moves seen later in a rollout. The evaluation combines square weights, mobility, frontier discs and late-game disc counts. The endgame search retains the best move from the last completed depth. Its time limit is approximate because a recursive search can finish after the deadline.

## Evolving positional weights

[evolve.py](evolve.py) is a separate genetic algorithm experiment. It evaluates candidate weight matrices through parallel matches against baseline strategies and members of the population, then applies selection, crossover and mutation.

Run `python evolve.py` for a long CPU-intensive experiment. The default run uses 20 candidates, 10 generations and all but one CPU core where possible. It writes local checkpoints under `checkpoints_2/`. Only resume checkpoints you created yourself, as they use Python pickle. The agent uses fixed weights and does not automatically load experiment outputs.
