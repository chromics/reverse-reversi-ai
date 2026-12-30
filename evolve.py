import numpy as np
import random
import time
import math
from copy import deepcopy
import pickle
import os
import json
import glob
from numba import njit, int8, int32, float64, boolean
from numba.types import Tuple
from multiprocessing import Pool, cpu_count
from functools import partial

COLOR_BLACK = -1
COLOR_WHITE = 1
COLOR_NONE = 0

# Precomputed directions
DIRECTIONS = np.array([
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],           [0, 1],
    [1, -1],  [1, 0],  [1, 1]
], dtype=np.int8)

# Multiple baseline strategies to prevent overfitting
STANDARD_WPC = np.array([
    [100,  -20,   10,    5,    5,   10,  -20,  100],
    [-20,  -50,   -2,   -2,   -2,   -2,  -50,  -20],
    [ 10,   -2,   -1,   -1,   -1,   -1,   -2,   10],
    [  5,   -2,   -1,   -1,   -1,   -1,   -2,    5],
    [  5,   -2,   -1,   -1,   -1,   -1,   -2,    5],
    [ 10,   -2,   -1,   -1,   -1,   -1,   -2,   10],
    [-20,  -50,   -2,   -2,   -2,   -2,  -50,  -20],
    [100,  -20,   10,    5,    5,   10,  -20,  100]
], dtype=np.int32)
BASELINE_POSITIONAL = -STANDARD_WPC

BASELINE_MOBILITY = np.array([
    [-80,   15,   -5,   -3,   -3,   -5,   15,  -80],
    [ 15,  -40,    1,    1,    1,    1,  -40,   15],
    [ -5,    1,    2,    2,    2,    2,    1,   -5],
    [ -3,    1,    2,    3,    3,    2,    1,   -3],
    [ -3,    1,    2,    3,    3,    2,    1,   -3],
    [ -5,    1,    2,    2,    2,    2,    1,   -5],
    [ 15,  -40,    1,    1,    1,    1,  -40,   15],
    [-80,   15,   -5,   -3,   -3,   -5,   15,  -80]
], dtype=np.int32)

BASELINE_EDGE = np.array([
    [-60,   25,   20,   15,   15,   20,   25,  -60],
    [ 25,  -30,    5,    5,    5,    5,  -30,   25],
    [ 20,    5,   -2,   -2,   -2,   -2,    5,   20],
    [ 15,    5,   -2,   -1,   -1,   -2,    5,   15],
    [ 15,    5,   -2,   -1,   -1,   -2,    5,   15],
    [ 20,    5,   -2,   -2,   -2,   -2,    5,   20],
    [ 25,  -30,    5,    5,    5,    5,  -30,   25],
    [-60,   25,   20,   15,   15,   20,   25,  -60]
], dtype=np.int32)

BASELINE_BALANCED = np.array([
    [-70,   10,    5,    2,    2,    5,   10,  -70],
    [ 10,  -35,    0,    0,    0,    0,  -35,   10],
    [  5,    0,   -1,   -1,   -1,   -1,    0,    5],
    [  2,    0,   -1,    0,    0,   -1,    0,    2],
    [  2,    0,   -1,    0,    0,   -1,    0,    2],
    [  5,    0,   -1,   -1,   -1,   -1,    0,    5],
    [ 10,  -35,    0,    0,    0,    0,  -35,   10],
    [-70,   10,    5,    2,    2,    5,   10,  -70]
], dtype=np.int32)

OTHELLO_ADVANCED = np.array([
    [500, -240,  85,  69,  69,  85, -240,  500],
    [-240, -130,  49,  23,  23,  49, -130, -240],
    [85,   49,   1,   9,   9,   1,   49,   85],
    [69,   23,   9,  32,  32,   9,   23,   69],
    [69,   23,   9,  32,  32,   9,   23,   69],
    [85,   49,   1,   9,   9,   1,   49,   85],
    [-240, -130,  49,  23,  23,  49, -130, -240],
    [500, -240,  85,  69,  69,  85, -240,  500]
], dtype=np.int32)
BASELINE_ADVANCED = -OTHELLO_ADVANCED

BASELINE_STRATEGIES = {
    'positional': BASELINE_POSITIONAL,
    'mobility': BASELINE_MOBILITY,
    'edge': BASELINE_EDGE,
    'balanced': BASELINE_BALANCED,
    'advanced': BASELINE_ADVANCED
}


@njit(boolean(int8[:, :], int32, int32, int8, int32), cache=True)
def is_valid_move(chessboard, x, y, color, size):
    """Check if a move is valid."""
    if chessboard[x, y] != COLOR_NONE:
        return False

    opponent = -color
    for d in range(8):
        dx, dy = DIRECTIONS[d, 0], DIRECTIONS[d, 1]
        nx, ny = x + dx, y + dy
        found_opponent = False

        while 0 <= nx < size and 0 <= ny < size:
            if chessboard[nx, ny] == opponent:
                found_opponent = True
            elif chessboard[nx, ny] == color:
                if found_opponent:
                    return True
                break
            else:
                break
            nx += dx
            ny += dy
    return False


@njit(int32[:, :](int8[:, :], int8, int32), cache=True)
def get_valid_moves(chessboard, color, size):
    """Get all valid moves."""
    max_moves = size * size
    moves = np.empty((max_moves, 2), dtype=np.int32)
    count = 0

    for x in range(size):
        for y in range(size):
            if is_valid_move(chessboard, x, y, color, size):
                moves[count, 0] = x
                moves[count, 1] = y
                count += 1

    return moves[:count]


@njit(int8[:, :](int8[:, :], int32, int32, int8, int32), cache=True)
def apply_move(chessboard, x, y, color, size):
    """Apply move and return new board."""
    new_board = chessboard.copy()
    new_board[x, y] = color
    opponent = -color

    for d in range(8):
        dx, dy = DIRECTIONS[d, 0], DIRECTIONS[d, 1]
        nx, ny = x + dx, y + dy

        flip_count = 0
        flip_x = np.empty(size, dtype=np.int32)
        flip_y = np.empty(size, dtype=np.int32)

        while 0 <= nx < size and 0 <= ny < size:
            if new_board[nx, ny] == opponent:
                flip_x[flip_count] = nx
                flip_y[flip_count] = ny
                flip_count += 1
            elif new_board[nx, ny] == color:
                for i in range(flip_count):
                    new_board[flip_x[i], flip_y[i]] = color
                break
            else:
                break
            nx += dx
            ny += dy

    return new_board


@njit(boolean(int8[:, :], int32), cache=True)
def is_terminal(chessboard, size):
    """Check if game is terminal."""
    for x in range(size):
        for y in range(size):
            if is_valid_move(chessboard, x, y, COLOR_BLACK, size):
                return False

    for x in range(size):
        for y in range(size):
            if is_valid_move(chessboard, x, y, COLOR_WHITE, size):
                return False

    return True


@njit(int32(int8[:, :], int8, int32[:, :]), cache=True)
def evaluate(chessboard, color, weights):
    """Evaluate board using WPC."""
    my_score = 0
    opp_score = 0
    opponent = -color

    for i in range(chessboard.shape[0]):
        for j in range(chessboard.shape[1]):
            if chessboard[i, j] == color:
                my_score += weights[i, j]
            elif chessboard[i, j] == opponent:
                opp_score += weights[i, j]

    return opp_score - my_score


@njit(int32(int8[:, :], int32, int32, int8, int32, int32[:, :]), cache=True)
def evaluate_move(chessboard, x, y, color, size, weights):
    """Fast move evaluation heuristic."""
    position_value = weights[x, y]
    flip_count = 0
    opponent = -color

    for d in range(8):
        dx, dy = DIRECTIONS[d, 0], DIRECTIONS[d, 1]
        nx, ny = x + dx, y + dy
        local_flips = 0

        while 0 <= nx < size and 0 <= ny < size:
            if chessboard[nx, ny] == opponent:
                local_flips += 1
            elif chessboard[nx, ny] == color:
                flip_count += local_flips
                break
            else:
                break
            nx += dx
            ny += dy

    return position_value * 10 + flip_count * 5


class MCT_Node:
    """Node in the Monte Carlo search tree."""
    __slots__ = ['parent', 'chessboard', 'color', 'move', 'U', 'N', 'children', 'untried_moves']

    def __init__(self, parent=None, chessboard=None, color=None, move=None, U=0, N=0):
        self.parent = parent
        self.chessboard = chessboard
        self.color = color
        self.move = move
        self.U = U
        self.N = N
        self.children = []
        self.untried_moves = None


def ucb(node, C=1.4):
    """Upper confidence bound."""
    if node.N == 0:
        return float('inf')
    return node.U / node.N + C * math.sqrt(math.log(node.parent.N) / node.N)


class MCTSAI:
    """Optimized MCTS AI."""
    def __init__(self, chessboard_size, color, weights, time_limit=1.0):
        self.chessboard_size = chessboard_size
        self.color = color
        self.weights = weights.astype(np.int32)
        self.time_limit = time_limit

    def choose_move(self, chessboard):
        """Choose move using MCTS."""
        board = chessboard.astype(np.int8)
        valid_moves = get_valid_moves(board, self.color, self.chessboard_size)

        if len(valid_moves) == 0:
            return None
        if len(valid_moves) == 1:
            return (int(valid_moves[0, 0]), int(valid_moves[0, 1]))

        start_time = time.time()
        root = MCT_Node(chessboard=board, color=self.color)
        root.untried_moves = valid_moves.copy()

        while time.time() - start_time < self.time_limit:
            node = root
            board_ref = board
            current_color = self.color
            path_copied = False

            # Selection
            while (node.untried_moves is not None and
                   len(node.untried_moves) == 0 and
                   len(node.children) > 0):
                node = max(node.children, key=ucb)
                board_ref = node.chessboard
                current_color = node.color
                path_copied = True

            # Expansion
            if node.untried_moves is not None and len(node.untried_moves) > 0:
                best_idx = 0
                best_score = -999999
                for i in range(len(node.untried_moves)):
                    x, y = node.untried_moves[i, 0], node.untried_moves[i, 1]
                    score = evaluate_move(board_ref, x, y, current_color,
                                        self.chessboard_size, self.weights)
                    if score > best_score:
                        best_score = score
                        best_idx = i

                move = node.untried_moves[best_idx]
                node.untried_moves = np.delete(node.untried_moves, best_idx, axis=0)

                x, y = move[0], move[1]
                new_board = apply_move(board_ref, x, y, current_color, self.chessboard_size)
                next_color = -current_color

                child_node = MCT_Node(parent=node, chessboard=new_board,
                                    color=next_color, move=(int(x), int(y)))
                child_node.untried_moves = get_valid_moves(new_board, next_color,
                                                          self.chessboard_size)
                node.children.append(child_node)
                node = child_node
                current_color = next_color
                board_ref = new_board
                path_copied = True

            # Simulation
            sim_board = board_ref if path_copied else board_ref.copy()
            sim_color = current_color
            depth = 0
            max_depth = 30

            while not is_terminal(sim_board, self.chessboard_size) and depth < max_depth:
                moves = get_valid_moves(sim_board, sim_color, self.chessboard_size)

                if len(moves) == 0:
                    sim_color = -sim_color
                    moves = get_valid_moves(sim_board, sim_color, self.chessboard_size)
                    if len(moves) == 0:
                        break

                # 70% greedy, 30% random
                if random.random() < 0.7 and len(moves) > 1:
                    best_idx = 0
                    best_score = -999999
                    for i in range(len(moves)):
                        x, y = moves[i, 0], moves[i, 1]
                        score = evaluate_move(sim_board, x, y, sim_color,
                                            self.chessboard_size, self.weights)
                        if score > best_score:
                            best_score = score
                            best_idx = i
                    move = moves[best_idx]
                else:
                    move = moves[random.randint(0, len(moves) - 1)]

                x, y = move[0], move[1]
                sim_board = apply_move(sim_board, x, y, sim_color, self.chessboard_size)
                sim_color = -sim_color
                depth += 1

            # Evaluation
            score = evaluate(sim_board, self.color, self.weights)

            # Backpropagation
            while node is not None:
                node.N += 1
                node.U += score
                score = -score
                node = node.parent

        if len(root.children) == 0:
            idx = random.randint(0, len(valid_moves) - 1)
            return (int(valid_moves[idx, 0]), int(valid_moves[idx, 1]))

        best_child = max(root.children, key=lambda c: c.N)
        return best_child.move


def play_game(ai1_weights, ai2_weights, board_size=8, randomize_opening=True,
              time_limit=0.5, ai1_color=COLOR_BLACK):
    """Play game between two AIs."""
    chessboard = np.zeros((board_size, board_size), dtype=np.int8)

    mid = board_size // 2
    chessboard[mid-1, mid-1] = COLOR_WHITE
    chessboard[mid, mid] = COLOR_WHITE
    chessboard[mid-1, mid] = COLOR_BLACK
    chessboard[mid, mid-1] = COLOR_BLACK

    ai2_color = -ai1_color
    ai1 = MCTSAI(board_size, ai1_color, ai1_weights, time_limit=time_limit)
    ai2 = MCTSAI(board_size, ai2_color, ai2_weights, time_limit=time_limit)

    current_color = COLOR_BLACK
    consecutive_passes = 0
    max_moves = 100
    move_count = 0

    # Randomize opening
    if randomize_opening:
        opening_moves = random.randint(0, 3)
        for _ in range(opening_moves):
            ai_to_use = ai1 if current_color == ai1_color else ai2
            moves = get_valid_moves(chessboard, current_color, board_size)

            if len(moves) > 0:
                move_idx = random.randint(0, len(moves) - 1)
                x, y = moves[move_idx, 0], moves[move_idx, 1]
                chessboard = apply_move(chessboard, x, y, current_color, board_size)
                current_color = -current_color
                move_count += 1

    while consecutive_passes < 2 and move_count < max_moves:
        ai_to_use = ai1 if current_color == ai1_color else ai2
        move = ai_to_use.choose_move(chessboard)

        if move is None:
            consecutive_passes += 1
        else:
            consecutive_passes = 0
            x, y = move
            chessboard = apply_move(chessboard, x, y, current_color, board_size)

        current_color = -current_color
        move_count += 1

    ai1_count = np.sum(chessboard == ai1_color)
    ai2_count = np.sum(chessboard == ai2_color)

    if ai1_count < ai2_count:
        return 1
    elif ai2_count < ai1_count:
        return -1
    else:
        return 0


# Parallelization helper functions
def evaluate_individual_worker(args):
    """Worker function for parallel fitness evaluation."""
    weights, baseline_opponents, population, board_size, games_per_opponent = args

    wins = draws = losses = 0

    # Play against baseline opponents
    for name, baseline_weights in baseline_opponents:
        for _ in range(games_per_opponent):
            result = play_game(weights, baseline_weights, board_size,
                             randomize_opening=True, time_limit=0.5, ai1_color=COLOR_BLACK)
            if result == 1:
                wins += 1
            elif result == -1:
                losses += 1
            else:
                draws += 1

            result = play_game(weights, baseline_weights, board_size,
                             randomize_opening=True, time_limit=0.5, ai1_color=COLOR_WHITE)
            if result == 1:
                wins += 1
            elif result == -1:
                losses += 1
            else:
                draws += 1

    # Play against population members
    num_opponents = min(3, len(population))
    opponents = random.sample(range(len(population)), num_opponents)

    for opp_idx in opponents:
        if np.array_equal(weights, population[opp_idx]):
            continue

        for _ in range(games_per_opponent):
            result = play_game(weights, population[opp_idx], board_size,
                             randomize_opening=True, time_limit=0.5, ai1_color=COLOR_BLACK)
            if result == 1:
                wins += 1
            elif result == -1:
                losses += 1
            else:
                draws += 1

            result = play_game(weights, population[opp_idx], board_size,
                             randomize_opening=True, time_limit=0.5, ai1_color=COLOR_WHITE)
            if result == 1:
                wins += 1
            elif result == -1:
                losses += 1
            else:
                draws += 1

    fitness = wins - losses + 0.5 * draws
    return fitness


class GeneticAlgorithm:
    """Genetic Algorithm for evolving WPC weights."""

    def __init__(self, board_size=8, population_size=50, mutation_rate=0.1,
                 crossover_rate=0.7, elite_size=5, checkpoint_dir='checkpoints_2',
                 baseline_checkpoint_dir='checkpoints', n_processes=None):
        self.board_size = board_size
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.population = []
        self.generation = 0
        self.checkpoint_dir = checkpoint_dir
        self.baseline_checkpoint_dir = baseline_checkpoint_dir
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.baseline_opponents = []

        # Multiprocessing configuration
        if n_processes is None:
            self.n_processes = max(1, cpu_count() - 1)  # Leave one core free
        else:
            self.n_processes = n_processes

        print(f"Using {self.n_processes} parallel processes")

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.load_baseline_opponents()

    def load_baseline_opponents(self):
        """Load baseline opponents."""
        for name, weights in BASELINE_STRATEGIES.items():
            self.baseline_opponents.append(('strategy_' + name, weights))

        checkpoint_files = glob.glob(os.path.join(self.baseline_checkpoint_dir, 'best_weights_gen_*.txt'))
        for checkpoint_file in checkpoint_files:
            try:
                weights = np.loadtxt(checkpoint_file).astype(np.int32)
                gen_num = os.path.basename(checkpoint_file).split('_')[-1].split('.')[0]
                self.baseline_opponents.append((f'checkpoint_gen_{gen_num}', weights))
            except Exception as e:
                print(f"Warning: Could not load {checkpoint_file}: {e}")

        print(f"Loaded {len(self.baseline_opponents)} baseline opponents:")
        for name, _ in self.baseline_opponents:
            print(f"  - {name}")

    def create_individual(self, seed_from_baseline=False):
        """Create individual with symmetry."""
        half = self.board_size // 2

        if seed_from_baseline and self.baseline_opponents:
            _, baseline = random.choice(self.baseline_opponents)
            quadrant = np.zeros((half, half), dtype=np.int32)
            for i in range(half):
                for j in range(half):
                    quadrant[i, j] = baseline[i, j] + np.random.randint(-30, 30)
        else:
            quadrant = np.random.randint(-100, 100, size=(half, half), dtype=np.int32)

        weights = np.zeros((self.board_size, self.board_size), dtype=np.int32)

        for i in range(half):
            for j in range(half):
                val = quadrant[i, j]
                weights[i, j] = val
                weights[i, self.board_size - 1 - j] = val
                weights[self.board_size - 1 - i, j] = val
                weights[self.board_size - 1 - i, self.board_size - 1 - j] = val

        return weights

    def initialize_population(self):
        """Initialize population."""
        self.population = []

        for _, weights in self.baseline_opponents[:5]:
            self.population.append(weights.copy())

        remaining = self.population_size - len(self.population)
        baseline_variants = int(remaining * 0.4)
        for _ in range(baseline_variants):
            self.population.append(self.create_individual(seed_from_baseline=True))

        while len(self.population) < self.population_size:
            self.population.append(self.create_individual(seed_from_baseline=False))

    def evaluate_fitness_parallel(self, games_per_opponent=5):
        """Evaluate fitness of all individuals in parallel."""
        # Prepare arguments for parallel execution
        eval_args = [
            (individual, self.baseline_opponents, self.population,
             self.board_size, games_per_opponent)
            for individual in self.population
        ]

        # Use multiprocessing pool
        with Pool(processes=self.n_processes) as pool:
            fitnesses = pool.map(evaluate_individual_worker, eval_args)

        return fitnesses

    def evaluate_vs_baselines(self, weights, num_games=10):
        """Evaluate against all baselines."""
        results = {}
        total_wins = total_losses = total_draws = 0

        for name, baseline_weights in self.baseline_opponents:
            wins = losses = draws = 0

            for _ in range(num_games // 2):
                result = play_game(weights, baseline_weights, self.board_size,
                                 randomize_opening=True, time_limit=0.5, ai1_color=COLOR_BLACK)
                if result == 1:
                    wins += 1
                elif result == -1:
                    losses += 1
                else:
                    draws += 1

                result = play_game(weights, baseline_weights, self.board_size,
                                 randomize_opening=True, time_limit=0.5, ai1_color=COLOR_WHITE)
                if result == 1:
                    wins += 1
                elif result == -1:
                    losses += 1
                else:
                    draws += 1

            win_rate = (wins + 0.5 * draws) / num_games
            results[name] = {
                'win_rate': win_rate,
                'wins': wins,
                'losses': losses,
                'draws': draws
            }

            total_wins += wins
            total_losses += losses
            total_draws += draws

        overall_win_rate = (total_wins + 0.5 * total_draws) / (num_games * len(self.baseline_opponents))
        return overall_win_rate, results

    def cross_generation_test(self, current_best):
        """Cross-generation testing."""
        print(f"\n{'='*60}")
        print("CROSS-GENERATION TESTING (both BLACK and WHITE)")
        print(f"{'='*60}")

        checkpoint_files = sorted(glob.glob(os.path.join(self.checkpoint_dir, 'best_weights_gen_*.txt')))

        if len(checkpoint_files) < 2:
            print("Not enough previous generations.")
            return

        test_against = checkpoint_files[::5][-5:]

        for checkpoint_file in test_against:
            try:
                old_weights = np.loadtxt(checkpoint_file).astype(np.int32)
                gen_num = checkpoint_file.split('_')[-1].split('.')[0]

                wins = losses = draws = 0
                num_games = 20

                for _ in range(num_games // 2):
                    result = play_game(current_best, old_weights, self.board_size,
                                     randomize_opening=True, time_limit=0.5, ai1_color=COLOR_BLACK)
                    if result == 1:
                        wins += 1
                    elif result == -1:
                        losses += 1
                    else:
                        draws += 1

                    result = play_game(current_best, old_weights, self.board_size,
                                     randomize_opening=True, time_limit=0.5, ai1_color=COLOR_WHITE)
                    if result == 1:
                        wins += 1
                    elif result == -1:
                        losses += 1
                    else:
                        draws += 1

                win_rate = (wins + 0.5 * draws) / num_games
                print(f"vs Gen {gen_num}: {win_rate*100:.1f}% ({wins}W-{losses}L-{draws}D)")
            except Exception as e:
                print(f"Could not test against {checkpoint_file}: {e}")

    def tournament_selection(self, fitnesses, tournament_size=3):
        """Tournament selection."""
        tournament = random.sample(range(len(self.population)), tournament_size)
        best_idx = max(tournament, key=lambda i: fitnesses[i])
        return self.population[best_idx].copy()

    def crossover(self, parent1, parent2):
        """Crossover with symmetry."""
        if random.random() > self.crossover_rate:
            return parent1.copy()

        child = np.zeros_like(parent1)

        for i in range(self.board_size):
            for j in range(self.board_size):
                if random.random() < 0.5:
                    child[i, j] = parent1[i, j]
                else:
                    child[i, j] = parent2[i, j]

        half = self.board_size // 2
        for i in range(half):
            for j in range(half):
                val = child[i, j]
                child[i, self.board_size - 1 - j] = val
                child[self.board_size - 1 - i, j] = val
                child[self.board_size - 1 - i, self.board_size - 1 - j] = val

        return child

    def mutate(self, individual):
        """Mutate with symmetry."""
        mutated = individual.copy()
        half = self.board_size // 2

        for i in range(half):
            for j in range(half):
                if random.random() < self.mutation_rate:
                    mutated[i, j] += random.randint(-20, 20)
                    mutated[i, j] = np.clip(mutated[i, j], -200, 200)

                    val = mutated[i, j]
                    mutated[i, self.board_size - 1 - j] = val
                    mutated[self.board_size - 1 - i, j] = val
                    mutated[self.board_size - 1 - i, self.board_size - 1 - j] = val

        return mutated

    def save_checkpoint(self, gen, best_weights, fitnesses):
        """Save checkpoint."""
        checkpoint = {
            'generation': gen,
            'population': [w.tolist() for w in self.population],
            'best_weights': best_weights.tolist(),
            'best_fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history,
            'config': {
                'board_size': self.board_size,
                'population_size': self.population_size,
                'mutation_rate': self.mutation_rate,
                'crossover_rate': self.crossover_rate,
                'elite_size': self.elite_size,
                'n_processes': self.n_processes
            }
        }

        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_gen_{gen}.pkl')
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)

        json_path = os.path.join(self.checkpoint_dir, f'checkpoint_gen_{gen}.json')
        with open(json_path, 'w') as f:
            json.dump({
                'generation': gen,
                'best_fitness_history': self.best_fitness_history,
                'avg_fitness_history': self.avg_fitness_history
            }, f, indent=2)

        np.savetxt(os.path.join(self.checkpoint_dir, f'best_weights_gen_{gen}.txt'),
                   best_weights, fmt='%.2f')

        print(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        with open(checkpoint_path, 'rb') as f:
            checkpoint = pickle.load(f)

        self.generation = checkpoint['generation']
        self.population = [np.array(w, dtype=np.int32) for w in checkpoint['population']]
        self.best_fitness_history = checkpoint['best_fitness_history']
        self.avg_fitness_history = checkpoint['avg_fitness_history']

        print(f"Loaded checkpoint from generation {self.generation}")
        print(f"Population size: {len(self.population)}")
        return checkpoint['generation']

    def evolve(self, generations=50, resume_from=None):
        """Run genetic algorithm with parallelization."""
        start_gen = 0

        if resume_from:
            start_gen = self.load_checkpoint(resume_from)
            self.load_baseline_opponents()
            print(f"Resuming from generation {start_gen + 1}")
        else:
            self.initialize_population()
            print("Initialized new population")

        for gen in range(start_gen + 1, start_gen + generations + 1):
            self.generation = gen
            print(f"\n{'='*60}")
            print(f"Generation {gen}/{start_gen + generations}")
            print(f"{'='*60}")

            # Evaluate fitness IN PARALLEL - this is the speedup!
            print(f"Evaluating population fitness across {self.n_processes} processes...")
            eval_start = time.time()
            fitnesses = self.evaluate_fitness_parallel(games_per_opponent=5)
            eval_time = time.time() - eval_start
            print(f"Evaluation completed in {eval_time:.1f} seconds")

            # Sort by fitness
            sorted_indices = np.argsort(fitnesses)[::-1]
            sorted_population = [self.population[i] for i in sorted_indices]
            sorted_fitnesses = [fitnesses[i] for i in sorted_indices]

            # Track statistics
            self.best_fitness_history.append(sorted_fitnesses[0])
            self.avg_fitness_history.append(np.mean(fitnesses))

            print(f"\nFitness Statistics:")
            print(f"  Best:    {sorted_fitnesses[0]:.2f}")
            print(f"  Average: {np.mean(fitnesses):.2f}")
            print(f"  Worst:   {sorted_fitnesses[-1]:.2f}")

            # Test best individual
            print(f"\nTesting best individual vs all baseline strategies...")
            overall_win_rate, results = self.evaluate_vs_baselines(sorted_population[0], num_games=10)
            print(f"Overall win rate: {overall_win_rate*100:.1f}%")
            for name, result in results.items():
                wr = result['win_rate']
                status = "✓" if wr >= 0.5 else "✗"
                print(f"  {status} {name}: {wr*100:.1f}% ({result['wins']}W-{result['losses']}L-{result['draws']}D)")

            # Save checkpoint
            self.save_checkpoint(gen, sorted_population[0], fitnesses)

            # Create next generation
            new_population = []

            # Elitism
            new_population.extend(sorted_population[:self.elite_size])

            # Create offspring
            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(fitnesses)
                parent2 = self.tournament_selection(fitnesses)
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                new_population.append(child)

            self.population = new_population

        # Final evaluation
        print(f"\n{'='*60}")
        print("FINAL EVALUATION")
        print(f"{'='*60}")
        fitnesses = self.evaluate_fitness_parallel(games_per_opponent=2)
        best_idx = np.argmax(fitnesses)
        best_weights = self.population[best_idx]

        print(f"\nBest fitness: {fitnesses[best_idx]:.2f}")

        print(f"\nFinal test vs all baseline strategies (30 games each)...")
        overall_win_rate, results = self.evaluate_vs_baselines(best_weights, num_games=30)
        print(f"\nOverall win rate: {overall_win_rate*100:.1f}%")
        for name, result in results.items():
            wr = result['win_rate']
            status = "✓✓" if wr >= 0.7 else "✓" if wr >= 0.5 else "✗"
            print(f"  {status} {name}: {wr*100:.1f}% ({result['wins']}W-{result['losses']}L-{result['draws']}D)")

        # Cross-generation testing
        self.cross_generation_test(best_weights)

        print(f"\nBest weights:")
        print(best_weights.astype(int))

        # Save final best
        np.savetxt(os.path.join(self.checkpoint_dir, 'best_weights_final.txt'),
                   best_weights, fmt='%.2f')
        np.save(os.path.join(self.checkpoint_dir, 'best_weights_final.npy'),
                best_weights)
        print(f"\nSaved final weights to '{self.checkpoint_dir}/best_weights_final.txt'")

        return best_weights


if __name__ == "__main__":
    print("Starting Genetic Algorithm for WPC Evolution (PARALLELIZED)")
    print("Using MCTS with Numba acceleration + Multiprocessing")
    print("=" * 60)

    # Configuration
    baseline_checkpoint_dir = 'checkpoints'
    checkpoint_dir = 'checkpoints_2'
    resume_checkpoint = None

    # Check for existing checkpoints
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir)
                      if f.startswith('checkpoint_gen_') and f.endswith('.pkl')]
        if checkpoints:
            latest_checkpoint = max(checkpoints,
                                   key=lambda f: int(f.split('_')[2].split('.')[0]))
            resume_path = os.path.join(checkpoint_dir, latest_checkpoint)

            print(f"\nFound existing checkpoint: {latest_checkpoint}")
            response = input("Resume from checkpoint? (y/n): ").strip().lower()
            if response == 'y':
                resume_checkpoint = resume_path

    print(f"\nConfiguration:")
    print(f"  - Reading baselines from: {baseline_checkpoint_dir}/")
    print(f"  - Saving checkpoints to: {checkpoint_dir}/")
    print(f"  - Numba JIT compilation: ENABLED")
    print(f"  - Multiprocessing: ENABLED (using {max(1, cpu_count()-1)} cores)")

    # Configure GA
    ga = GeneticAlgorithm(
        board_size=8,
        population_size=20,  # Increased since parallel
        mutation_rate=0.15,
        crossover_rate=0.7,
        elite_size=2,
        checkpoint_dir=checkpoint_dir,
        baseline_checkpoint_dir=baseline_checkpoint_dir,
        n_processes=None  # Auto-detect
    )

    # Run evolution
    print("\nStarting evolution (MUCH faster with parallel processing + Numba)...")
    best_weights = ga.evolve(generations=10, resume_from=resume_checkpoint)

    print("\n" + "=" * 60)
    print("Evolution complete!")
    print("=" * 60)
