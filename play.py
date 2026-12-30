"""Run one game against a random opponent, or play as white."""
import argparse
import random

import numpy as np

from agent import AI, apply_move, get_valid_moves, is_terminal


def opening():
    board = np.zeros((8, 8), dtype=np.int8)
    board[3, 3] = board[4, 4] = 1
    board[3, 4] = board[4, 3] = -1
    return board


def show(board):
    print("  a b c d e f g h")
    for i, row in enumerate(board, 1):
        print(i, " ".join({-1: "B", 0: ".", 1: "W"}[x] for x in row))


def play(human=False):
    board = opening()
    bot = AI(8, -1, 0.3)
    side = -1
    while not is_terminal(board, 8):
        legal = {f"{chr(97+c)}{r+1}": (r, c) for r, c in get_valid_moves(board, side, 8)}
        if legal:
            if side == -1:
                bot.go(board)
                move = bot.candidate_list[-1]
                assert move in legal.values()
            elif human:
                show(board)
                choice = ""
                while choice not in legal:
                    choice = input("White [" + ", ".join(legal) + "] > ").strip().lower()
                move = legal[choice]
            else:
                move = random.choice(list(legal.values()))
            board = apply_move(board, *move, side, 8)
        side = -side
    show(board)
    black, white = (int(np.sum(board == x)) for x in (-1, 1))
    winner = "Draw" if black == white else "Black wins" if black < white else "White wins"
    print(f"Black {black} | White {white} | {winner}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", action="store_true", help="Play white interactively")
    play(parser.parse_args().human)
