# Reverse Reversi AI

Win by finishing with **fewer discs**. In this 8?8 variant of Reversi, a move that flips a whole row can give your opponent the advantage. The agent combines Monte Carlo Tree Search with a separate endgame search and runs in a terminal.

## Play a game

Use Python 3.10 in a virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python play.py --human
```

You play white (`W`). Black (`B`) moves first. Pick a coordinate from the prompt, such as `d3` when available. A legal move brackets at least one opposing disc along a row, column or diagonal. Passes are automatic, and the game ends when neither side can move.

Run `python play.py` to watch the agent play a random opponent and print the final board. The first launch takes longer while Numba compiles the board operations.

## How the agent chooses a move

| Position | Search |
| --- | --- |
| More than 16 empty squares | Monte Carlo Tree Search with heuristic move ordering, progressive bias and root-level RAVE updates |
| 16 or fewer empty squares | Iterative deepening with alpha-beta pruning, up to eight plies subject to the time budget |

In [agent.py](agent.py), rollouts mix heuristic moves (70%) with random exploration (30%) for up to 20 moves. Rapid Action Value Estimation (RAVE) lets the root reuse evidence about moves seen later in a rollout. The evaluation combines square weights, mobility, frontier discs and late-game disc counts. The endgame search retains the best move from the last completed depth. Its time limit is approximate because a recursive search can finish after the deadline.

[play.py](play.py) wraps the original course interface. Calling `AI(8, -1, 0.3).go(board)` populates the instance's `candidate_list`, with the chosen move last. The board uses -1 for black, 1 for white and 0 for empty squares.

## Evolving positional weights

[evolve.py](evolve.py) is a separate genetic algorithm experiment. It evaluates candidate weight matrices through parallel matches against baseline strategies and members of the population, then applies selection, crossover and mutation.

Run `python evolve.py` for a long CPU-intensive experiment. The default run uses 20 candidates, 10 generations and all but one CPU core where possible. It writes local checkpoints under `checkpoints_2/`. Only resume checkpoints you created yourself, as they use Python pickle. The playable agent uses fixed weights and does not automatically load experiment outputs.

## Background

Adapted from a CS303 artificial intelligence project. This edition adds the terminal runner and revises search scoring and depth handling. No competition ranking or measured win rate is claimed.
