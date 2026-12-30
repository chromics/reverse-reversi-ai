import numpy as np
import random
import time
import math
from numba import njit, int8, int32, float64, boolean
from numba.types import Tuple

COLOR_BLACK = -1
COLOR_WHITE = 1
COLOR_NONE = 0
random.seed(0)

# precompute directions
DIRECTIONS = np.array([
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],           [0, 1],
    [1, -1],  [1, 0],  [1, 1]
], dtype=np.int8)

# Positional weights for the 8 x 8 board.
WEIGHTS = -np.array([
    [-619,  196, -174,   74,   87, -176,  186, -735],
    [ 196, -323,  108,    8,   45,   -2, -232,  262],
    [-174,  108,   96,   46,   13,   19,   12, -133],
    [  74,    8,   46,   44,   59,   79,   51,  111],
    [  87,   45,   13,   59,   83,   92,   96,   14],
    [-176,   -2,   19,   79,   92,  -33,  104, -137],
    [ 186, -232,   12,   51,   96,  104, -389,  258],
    [-735,  262, -133,  111,   14, -137,  258, -420],
], dtype=np.int32)

@njit(boolean(int8[:, :], int32, int32, int8, int32), cache=True)
def is_valid_move(chessboard, x, y, color, size):
    """Check if a move is valid at position (x, y) for given color"""
    # if cell isnt empty, continue
    if chessboard[x, y] != COLOR_NONE:
        return False

    opponent = -color

    for d in range(8): # if cell is empty, look around it
        dx = DIRECTIONS[d, 0]
        dy = DIRECTIONS[d, 1]
        nx, ny = x + dx, y + dy
        found_opponent = False # marker if opponent piece found surrounding empty cell

        while 0 <= nx < size and 0 <= ny < size:
            # if opponent found, look further into the current direction
            # and if our piece found at the other end,
            # then the current empty cell is a valid move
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
    """Get all valid moves for a given color. Returns Nx2 array of moves."""
    # Pre-allocate maximum possible moves (all empty squares)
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
    """Apply a move and return the new board state"""
    new_board = chessboard.copy()
    new_board[x, y] = color
    opponent = -color

    for d in range(8): # look around cell where we placed the new piece
        dx = DIRECTIONS[d, 0]
        dy = DIRECTIONS[d, 1]
        nx, ny = x + dx, y + dy

        # track pieces to flip in this direction
        flip_count = 0
        flip_x = np.empty(size, dtype=np.int32)
        flip_y = np.empty(size, dtype=np.int32)

        while 0 <= nx < size and 0 <= ny < size:
            if new_board[nx, ny] == opponent: # add all found opponent pieces to flip list
                flip_x[flip_count] = nx
                flip_y[flip_count] = ny
                flip_count += 1
            elif new_board[nx, ny] == color: # if found my piece, flip all the pieces in between
                for i in range(flip_count):
                    new_board[flip_x[i], flip_y[i]] = color
                break
            else: # if this direction is actl not valid to flip, then break and move on to new direction
                break
            nx += dx
            ny += dy

    return new_board


@njit(boolean(int8[:, :], int32), cache=True)
def is_terminal(chessboard, size):
    """Checks if the game is over (no more valid moves for either player)"""
    # check for black valid moves
    for x in range(size):
        for y in range(size):
            if is_valid_move(chessboard, x, y, COLOR_BLACK, size):
                return False

    # check for white valid moves
    for x in range(size):
        for y in range(size):
            if is_valid_move(chessboard, x, y, COLOR_WHITE, size):
                return False

    return True

@njit(int32(int8[:, :], int8, int32), cache=True)
def count_frontier_discs(chessboard, color, size):
    """
    Count frontier discs (pieces with at least one empty adjacent square).
    In Reverse Reversi: FEWER frontier discs = BETTER (more internal/stable pieces)
    """
    frontier_count = 0

    for i in range(size):
        for j in range(size):
            if chessboard[i, j] == color:
                # Check if this piece has any empty neighbors
                is_frontier = False
                for d in range(8):
                    ni = i + DIRECTIONS[d, 0]
                    nj = j + DIRECTIONS[d, 1]
                    if 0 <= ni < size and 0 <= nj < size:
                        if chessboard[ni, nj] == COLOR_NONE:
                            is_frontier = True
                            break

                if is_frontier:
                    frontier_count += 1

    return frontier_count

@njit(int32(int8[:, :], int8, int32[:, :]), cache=True)
def evaluate(chessboard, color, weights):
    """Evaluates the board and returns positive score if current player is winning"""
    my_score = 0
    opp_score = 0
    opponent = -color

    # WPC scoring
    for i in range(chessboard.shape[0]):
        for j in range(chessboard.shape[1]):
            if chessboard[i, j] == color:
                my_score += weights[i, j]
            elif chessboard[i, j] == opponent:
                opp_score += weights[i, j]

    wpc_diff = opp_score - my_score

    # Add mobility consideration: fewer moves for us is better
    # -> Dynamic mobility weight based on game stage
    empty = np.sum(chessboard == COLOR_NONE)
    total_squares = chessboard.shape[0] * chessboard.shape[1]
    game_progress = 1.0 - (empty / total_squares)

    # Mobility matters most midgame
    mobility_weight = int(60.0 * (1.0 - abs(game_progress - 0.5) * 0.4)) # peak mobility at 50%

    my_mobility = len(get_valid_moves(chessboard, color, chessboard.shape[0]))
    opp_mobility = len(get_valid_moves(chessboard, opponent, chessboard.shape[0]))
    mobility_score = (opp_mobility - my_mobility) * mobility_weight # its bad if opponent has more moves

    # Fewer frontier discs = better -> more internal pieces
    # This becomes important in midgame
    if game_progress > 0.3:
        my_frontier = count_frontier_discs(chessboard, color, chessboard.shape[0])
        opp_frontier = count_frontier_discs(chessboard, opponent, chessboard.shape[0])
        frontier_score = (opp_frontier - my_frontier) * 25  # Opponent having more frontier = good
    else:
        frontier_score = 0

    # PARITY: Complex parity management
    # Goal: Create odd regions, play into even regions
    parity_bonus = 0
    if empty <= 16:  # Parity matters more in endgame
        if empty % 2 == 1:
            # Odd total empty squares
            # In reverse reversi, if we move last we might be forced to take pieces
            parity_bonus = -30  # Prefer opponent to move last
        else:
            parity_bonus = 30  # We want opponent to be forced into moves

    # ENDGAME: Prioritize FEWER pieces (reverse reversi win condition)
    if empty <= 8:
        my_pieces = np.sum(chessboard == color)
        opp_pieces = np.sum(chessboard == opponent)
        # fewer pieces better
        piece_count_bonus = (opp_pieces - my_pieces) * 200 # if they have more pieces, it is better
        return wpc_diff + mobility_score + frontier_score + piece_count_bonus

    return wpc_diff + mobility_score + frontier_score + parity_bonus


@njit(int32(int8[:, :], int32, int32, int8, int32, int32[:, :]), cache=True)
def evaluate_move(chessboard, x, y, color, size, weights):
    """Evaluate a move without creating a new board (faster for selection)."""
    # heuristic -> position weight + estimated flips
    position_value = weights[x, y]

    flip_count = 0
    opponent = -color

    for d in range(8): # look around cell where we placed the new piece
        dx = DIRECTIONS[d, 0]
        dy = DIRECTIONS[d, 1]
        nx, ny = x + dx, y + dy
        local_flips = 0

        # same logic as before but we just track flip count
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

    # Calculate if this creates a frontier disc
    is_frontier = False
    for d in range(8):
        ni = x + DIRECTIONS[d, 0]
        nj = y + DIRECTIONS[d, 1]
        if 0 <= ni < size and 0 <= nj < size:
            if chessboard[ni, nj] == COLOR_NONE:
                is_frontier = True
                break

    frontier_penalty = 15 if is_frontier else -10  # Creating frontier = bad

    # In reverse reversi: high position values bad, more flips bad, frontier bad
    return position_value * 2 - flip_count * 12 + frontier_penalty


@njit(int32(int8[:, :], int8, int32, int32, int32, boolean, int32[:, :]), cache=True)
def alpha_beta(chessboard, color, depth, alpha, beta, maximizing, weights):
    """Alpha-beta pruning for endgame"""
    size = chessboard.shape[0]

    # Terminal condition: no more depth or game over
    if is_terminal(chessboard, size):
        return (np.sum(chessboard == -color) - np.sum(chessboard == color)) * 10000
    if depth == 0:
        return evaluate(chessboard, color, weights)

    current_color = color if maximizing else -color
    moves = get_valid_moves(chessboard, current_color, size)

    # No valid moves - pass turn to opponent
    if len(moves) == 0:
        return alpha_beta(chessboard, color, depth, alpha, beta, not maximizing, weights)

    if maximizing:
        max_eval = -999999
        for i in range(len(moves)):
            x, y = moves[i, 0], moves[i, 1]
            new_board = apply_move(chessboard, x, y, current_color, size)
            eval_score = alpha_beta(new_board, color, depth - 1, alpha, beta, False, weights)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha: # beta cutoff
                break
        return max_eval
    else:
        min_eval = 999999
        for i in range(len(moves)):
            x, y = moves[i, 0], moves[i, 1]
            new_board = apply_move(chessboard, x, y, current_color, size)
            eval_score = alpha_beta(new_board, color, depth - 1, alpha, beta, True, weights)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha: # alpha cutoff
                break
        return min_eval


class MCT_Node:
    """Node in the Monte Carlo search tree with RAVE support."""
    __slots__ = ['parent', 'chessboard', 'color', 'move', 'U', 'N', 'children',
                 'untried_moves', 'prior_score', 'rave_U', 'rave_N']

    def __init__(self, parent=None, chessboard=None, color=None, move=None, U=0, N=0, prior_score=0):
        self.parent = parent
        self.chessboard = chessboard # store as reference and only copy if rly need it
        self.color = color
        self.move = move # the move that led to this state
        self.U = U # total utility
        self.N = N # visit count
        self.children = []
        self.untried_moves = None
        self.prior_score = prior_score # heuristic prior for progressive bias

        # RAVE (rapid action value estimation) -> tracks performance of moves across all simulations, not just as first move
        self.rave_U = 0
        self.rave_N = 0


def ucb_with_rave(node, C=2.0, prior_weight=2.0, rave_constant=3000):
    """
    UCB with RAVE and progressive bias.

    RAVE (rapid action value estimation)->updates all moves that appeared in the simulation which helps when tree is shallow (e.g. early game) by sharing information

    Formula: (1 - beta) * UCB + beta * RAVE + prior_bias
    - beta decreases as node.N increases (trust real visits more over time)
    - beta = sqrt(rave_constant / (3 * node.N + rave_constant))
    """
    if node.N == 0:
        return float('inf')

    # Standard UCB components
    exploitation = node.U / node.N
    exploration = C * math.sqrt(math.log(node.parent.N) / node.N)
    prior_bias = prior_weight * node.prior_score / (1 + node.N**1.5) # make decay faster

    # RAVE component
    if node.rave_N > 0:
        # beta controls how much we trust rave vs standard mcts
        # high beta early (trust RAVE) -> low beta later (trust actual visits)
        beta = math.sqrt(rave_constant / (3 * node.N + rave_constant))
        rave_value = node.rave_U / node.rave_N

        # weighted combination of standard and rave
        combined_value = (1 - beta) * exploitation + beta * rave_value
    else:
        combined_value = exploitation

    return combined_value + exploration + prior_bias


class AI(object):
    # chessboard_size, color, time_out passed from agent
    def __init__(self, chessboard_size, color, time_out):
        self.chessboard_size = chessboard_size
        self.color = color # You are white or black
        # the max time you should use, your algorithm's run. time must not exceed the time limit.
        self.time_out = time_out
        # You need to add your decision to your candidate_list.
        # The system will get the end of your candidate_list as your decision.
        self.candidate_list = []
        self.weights = WEIGHTS
        self.move_count = 0  # track move number for time management
    def count_empty_squares(self, board):
        """Count empty squares on the board."""
        return np.sum(board == COLOR_NONE)

    def endgame_solver(self, board, time_limit):
        """Endgame solver using alpha-beta pruning"""
        start_time = time.time()
        valid_moves = get_valid_moves(board, self.color, self.chessboard_size)

        if len(valid_moves) == 0:
            return None

        empty_squares = self.count_empty_squares(board)


        best_move = None

        # Iterative deepening: start shallow, go deeper
        for depth in range(1, min(empty_squares + 1, 9)):  # Cap at depth 8 for safety
            if time.time() - start_time > time_limit * 0.85:
                break

            best_score = -999999
            alpha = -999999
            beta = 999999
            current_best_move = None

            # Evaluate moves with current depth
            move_scores = []
            for i in range(len(valid_moves)):
                if time.time() - start_time > time_limit * 0.9:
                    break

                x, y = valid_moves[i, 0], valid_moves[i, 1]
                new_board = apply_move(board, x, y, self.color, self.chessboard_size)

                score = alpha_beta(new_board, self.color, depth - 1,
                                   alpha, beta, False, self.weights)

                move_scores.append((score, i, x, y))

                if score > best_score:
                    best_score = score
                    current_best_move = (int(x), int(y))
                    alpha = max(alpha, score)

            # Update best move if this depth completed
            if len(move_scores) != len(valid_moves):
                break
            if current_best_move is not None:
                best_move = current_best_move

            # Sort moves by score for next iteration (best move ordering)
            move_scores.sort(reverse=True, key=lambda x: x[0])
            valid_moves = np.array([[ms[2], ms[3]] for ms in move_scores], dtype=np.int32)

        return best_move

    def allocate_time(self, num_valid_moves, board):
        """Adaptive time management"""
        base_time = self.time_out - 0.2 # safety margin

        if num_valid_moves <= 2:
            # fewer options -> less time needed
            time_multiplier = 0.5
        elif num_valid_moves >= 10:
            # many options -> consider it for longer
            time_multiplier = 1.3
        else:
            time_multiplier = 1.0

        # Opening (lets say first 10 moves) -> slightly less time
        if self.move_count < 10:
            time_multiplier *= 0.7
        # Critical midgame -> more time
        elif 30 <= self.move_count < 50:
            time_multiplier *= 1.5
        # Endgame solver alr handles this
        else:
            time_multiplier *= 0.8

        allocated_time = base_time * time_multiplier
        return min(allocated_time, base_time) # dont pass base time limit

    def mcts_with_rave(self, chessboard, time_limit):
        """MCTS with RAVE, progressive bias, and early termination."""
        start_time = time.time()
        root = MCT_Node(chessboard=chessboard, color=self.color)
        root.untried_moves = get_valid_moves(chessboard, self.color, self.chessboard_size)

        # Early termination tracking
        iterations = 0
        check_interval = 100 # check for early termination every N iterations

        while time.time() - start_time < time_limit:
            node = root
            board = chessboard # start with a reference
            current_color = self.color
            path_copied = False # to track if we made copy

            # Track moves played in this simulation for RAVE updates
            simulation_moves = []

            # Selection -> pick best child with UCB + RAVE + progressive bias
            while (node.untried_moves is not None and len(node.untried_moves) == 0 and len(node.children) > 0):
                node = max(node.children, key=ucb_with_rave)  # Use RAVE UCB
                board = node.chessboard
                current_color = node.color
                path_copied = True
                if node.move is not None:
                    simulation_moves.append(node.move)

            # Expansion -> expand untried move with highest prior
            if node.untried_moves is not None and len(node.untried_moves) > 0:
                # Calculate priors for all untried moves n pick best one
                best_idx = 0
                best_score = 999999 # we want min evaluate_move score

                for i in range(len(node.untried_moves)):
                    x, y = node.untried_moves[i, 0], node.untried_moves[i, 1]
                    score = evaluate_move(board, x, y, current_color, self.chessboard_size, self.weights)
                    if score < best_score: # lower is better
                        best_score = score
                        best_idx = i

                move = node.untried_moves[best_idx]
                prior_score = max(0, (1000 - best_score) / 100.0) # normalize prior (lower evaluate_move = higher prior value)
                node.untried_moves = np.delete(node.untried_moves, best_idx, axis=0)

                # apply move and get the state that results from it (creates copy)
                x, y = move[0], move[1]
                board = apply_move(board, x, y, current_color, self.chessboard_size)
                next_color = -current_color

                # init child node with prior score
                child_node = MCT_Node(
                    parent=node,
                    chessboard=board,
                    color=next_color,
                    move=(int(x), int(y)),
                    prior_score=prior_score # store prior
                )
                child_node.untried_moves = get_valid_moves(board, next_color, self.chessboard_size)

                # move to child node
                node.children.append(child_node)
                node = child_node
                current_color = next_color
                path_copied = True
                simulation_moves.append((int(x), int(y)))

            # Simulation - fast rollout with WPC-guided playouts (70% greedy, 30% random)
            if not path_copied:
                sim_board = board.copy()
            else:
                sim_board = board

            sim_color = current_color
            depth = 0
            max_depth = 20 # we set this so no infinite loops

            while not is_terminal(sim_board, self.chessboard_size) and depth < max_depth:
                moves = get_valid_moves(sim_board, sim_color, self.chessboard_size)

                # Base case -> current player has no valid moves
                if len(moves) == 0:
                    sim_color = -sim_color # switch to opponent
                    moves = get_valid_moves(sim_board, sim_color, self.chessboard_size)
                    if len(moves) == 0: # both players have no moves -> game over
                        break

                # 70% -> pick best move according to WPC heuristic (dis greedy)
                # 30% -> pick random move to add exploration
                if random.random() < 0.7 and len(moves) > 1:
                    best_idx = 0
                    best_score = 999999 # find lowest evaluate_move score (best move)
                    # evaluate each move using wpc
                    for i in range(len(moves)):
                        x, y = moves[i, 0], moves[i, 1]
                        score = evaluate_move(sim_board, x, y, sim_color, self.chessboard_size, self.weights)
                        if score < best_score: # higher is worse
                            best_score = score
                            best_idx = i
                    move = moves[best_idx]
                else:
                    # random exploration
                    move = moves[random.randint(0, len(moves) - 1)]

                # Track move for RAVE
                move_tuple = (int(move[0]), int(move[1]))
                simulation_moves.append(move_tuple)

                # Apply selected move then switch colors
                x, y = move[0], move[1]
                sim_board = apply_move(sim_board, x, y, sim_color, self.chessboard_size)
                sim_color = -sim_color
                depth += 1

            # Evaluation - score the final simulated board state using WPC
            score = evaluate(sim_board, self.color, self.weights)

            # Backprop with rave updates
            # standard backprop -> update only nodes on path
            backup_node = node
            backup_score = score if node.color != self.color else -score
            while backup_node is not None:
                backup_node.N += 1
                backup_node.U += backup_score
                backup_score = -backup_score
                backup_node = backup_node.parent

            # rave backprop -> update all nodes whose moves appeared in simulation
            # we pretend every move was tried first
            # rave_node = root
            # rave_score = score
            for child in root.children:
                # If this childs move appeared anywhere in the simulation, update rave stats
                if child.move in simulation_moves:
                    child.rave_N += 1
                    child.rave_U += score
            iterations += 1

            # Early termination check: if one move is clearly dominant (say like more than 60% visits), we can stop early
            if iterations % check_interval == 0 and len(root.children) > 0:
                total_visits = sum(child.N for child in root.children)
                if total_visits > 200: # only check after reasonable sample size
                    best_child = max(root.children, key=lambda c: c.N)
                    visit_ratio = best_child.N / total_visits

                    # set early termination ratio to 60%
                    if visit_ratio > 0.60:
                        break

        # choose best move based on visit count (most robust)
        if len(root.children) == 0:
            return None

        best_child = max(root.children, key=lambda c: c.N)
        return best_child.move

    # The input is the current chessboard state. Chessboard is a numpy array.
    def go(self, chessboard):
        """Main function called by the platform."""
        # Clear candidate_list, must do this step
        self.candidate_list.clear()

        board = chessboard.astype(np.int8) # convert to int8 for numba compatibility

        # Get all valid moves
        valid_moves = get_valid_moves(board, self.color, self.chessboard_size)

        # Convert to list of tuples for candidate_list
        for i in range(len(valid_moves)):
            self.candidate_list.append((int(valid_moves[i, 0]),
                                       int(valid_moves[i, 1])))

        if len(valid_moves) == 0:
            return

        # Endgame solver (<= 16 empty squares)
        empty_squares = self.count_empty_squares(board)
        if empty_squares <= 16:
            # Use alpha-beta for endgame play
            time_limit = self.time_out - 0.2
            best_move = self.endgame_solver(board, time_limit)

            if best_move is not None:
                self.candidate_list.append(best_move)
            else:
                # Fallback if solver times out
                idx = random.randint(0, len(valid_moves) - 1)
                self.candidate_list.append((int(valid_moves[idx, 0]),
                                           int(valid_moves[idx, 1])))
            self.move_count += 1
            return

        # Midgame: Use MCTS with RAVE
        time_limit = self.allocate_time(len(valid_moves), board)
        best_move = self.mcts_with_rave(board, time_limit)

        # If MCTS returns valid move, append to the end of candidate_list
        if best_move is not None:
            self.candidate_list.append(best_move)
        else:
            # fallback to a random move so we won't auto lose
            idx = random.randint(0, len(valid_moves) - 1)
            self.candidate_list.append((int(valid_moves[idx, 0]),
                                       int(valid_moves[idx, 1])))

        # Increment the move counter for time management
        self.move_count += 1
