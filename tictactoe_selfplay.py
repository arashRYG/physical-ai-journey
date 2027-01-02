"""A neural network that teaches itself tic-tac-toe by playing against itself.

Easiest:  double-click this file. It trains once, then lets you play.
Install:  python -m pip install numpy
Train:    python tictactoe_selfplay.py train
Play it:  python tictactoe_selfplay.py play

Board: 9 numbers. 1 = X, -1 = O, 0 = empty. X moves first.
The network is given only the rules. It sees no example games and no strategy.
"""
import os
import sys

try:
    import numpy as np
except ImportError:
    print("NumPy is missing. Open PowerShell or Terminal and run this command:\n")
    print(f'  & "{sys.executable}" -m pip install numpy' if os.name == "nt" else f'  "{sys.executable}" -m pip install numpy')
    input("\nPress Enter to close.")
    sys.exit(1)

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tictactoe_model.npz")
rng = np.random.default_rng(0)


# ---------- 1. The rules ----------
def won(board, player):
    return any(board[a] == board[b] == board[c] == player for a, b, c in LINES)


def legal_moves(board):
    return [i for i in range(9) if board[i] == 0]


def after(board, move, player):
    new = board.copy()
    new[move] = player
    return new


# ---------- 2. The neural network ----------
class Net:
    """Input: a board, seen by the player who just moved (own = 1, rival = -1).
    Output: one score from -1 (I will lose) to +1 (I will win)."""

    def __init__(self, hidden=128):
        sizes = [18, hidden, hidden, 1]     #1 input-> two layers of neurons and then 1 output
        self.p = []
        for a, b in zip(sizes, sizes[1:]):
            self.p += [rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]
        self.p[4] *= 0.1
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]
        self.t = 0

    def forward(self, boards):
        boards = np.asarray(boards)
        x = np.concatenate([boards == 1, boards == -1], axis=1).astype(float)
        W1, b1, W2, b2, W3, b3 = self.p
        h1 = np.maximum(0, x @ W1 + b1)
        h2 = np.maximum(0, h1 @ W2 + b2)
        return x, h1, h2, np.tanh(h2 @ W3 + b3)

    def score(self, boards):
        return self.forward(boards)[3][:, 0]

    def learn(self, boards, targets, lr):
        """One training step: move the scores closer to the targets."""
        x, h1, h2, y = self.forward(boards)
        error = y - np.asarray(targets)[:, None]
        d3 = 2 * error * (1 - y ** 2) / len(x)
        d2 = (d3 @ self.p[4].T) * (h2 > 0)
        d1 = (d2 @ self.p[2].T) * (h1 > 0)
        grads = [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
        self.t += 1
        for i, g in enumerate(grads):  # Adam optimizer
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m = self.m[i] / (1 - 0.9 ** self.t)
            v = self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= lr * m / (np.sqrt(v) + 1e-8)
        return float((error ** 2).mean())


def best_move(net, board, player):
    """Try every legal move and pick the one the network scores highest."""
    moves = legal_moves(board)
    scores = net.score([after(board, m, player) * player for m in moves])
    i = int(scores.argmax())
    return moves[i], float(scores[i])


# ---------- 3. Self-play ----------
def self_play_game(net, explore):
    """Play one game against itself. Return (board, target score) pairs."""
    board, player, examples = np.zeros(9, int), 1, []
    while True:
        move, _ = best_move(net, board, player)
        if rng.random() < explore:  # sometimes try something new
            move = rng.choice(legal_moves(board))
        board = after(board, move, player)
        if won(board, player):
            examples.append((board * player, 1.0))  # a win
            return examples
        if not legal_moves(board):
            examples.append((board * player, 0.0))  # a draw
            return examples
        # Game still on: my position is as good as the rival's best reply is bad.
        examples.append((board * player, -best_reply_score(net, board, -player)))
        player = -player


def best_reply_score(net, board, player):
    options = [after(board, m, player) for m in legal_moves(board)]
    if any(won(o, player) for o in options):
        return 1.0
    if len(options) == 1:
        return 0.0
    return float(net.score([o * player for o in options]).max())


# ---------- 4. Exam: play against every possible opponent ----------
def exam(net, ai):
    """Count results over every sequence of moves an opponent could make."""
    result = {"win": 0, "draw": 0, "loss": 0}

    def walk(board, player):
        moves = [best_move(net, board, player)[0]] if player == ai else legal_moves(board)
        for m in moves:
            b = after(board, m, player)
            if won(b, player):
                result["win" if player == ai else "loss"] += 1
            elif not legal_moves(b):
                result["draw"] += 1
            else:
                walk(b, -player)

    walk(np.zeros(9, int), 1)
    return result


# ---------- 5. Training loop ----------
def train(rounds=300, games_per_round=50):
    net, memory = Net(), []
    print("Before training  as X:", exam(net, 1), " as O:", exam(net, -1))
    for r in range(1, rounds + 1):
        explore = max(0.3, 1 - r / (rounds * 0.5))  # curious first, serious later
        lr = 0.001 if r < rounds * 0.6 else 0.0001
        for _ in range(games_per_round):
            memory += self_play_game(net, explore)
        memory = memory[-20000:]
        for _ in range(200):
            batch = [memory[i] for i in rng.integers(len(memory), size=128)]
            loss = net.learn([b for b, _ in batch], [t for _, t in batch], lr)
        if r % 30 == 0:
            print(f"{r * games_per_round:6d} games  loss {loss:.4f}  as X: {exam(net, 1)}  as O: {exam(net, -1)}")
    np.savez(MODEL_FILE, *net.p)
    print("Saved", MODEL_FILE)


# ---------- 6. Play against it ----------
def show(board):
    cells = [{1: "X", -1: "O", 0: str(i + 1)}[int(v)] for i, v in enumerate(board)]
    print("\n" + "\n---------\n".join(" | ".join(cells[i:i + 3]) for i in (0, 3, 6)) + "\n")


def play():
    net = Net()
    try:
        data = np.load(MODEL_FILE)
    except FileNotFoundError:
        sys.exit("No model yet. Run: python tictactoe_selfplay.py train")
    net.p = [data[k] for k in data.files]
    you = 1 if input("Do you want to go first? (y/n) ").lower().startswith("y") else -1
    board, player = np.zeros(9, int), 1
    while True:
        if player == you:
            show(board)
            text = input("Your move (1-9): ").strip()
            if text not in [str(m + 1) for m in legal_moves(board)]:
                print("That square is not available.")
                continue
            move = int(text) - 1
        else:
            move, score = best_move(net, board, player)
            print(f"AI plays {move + 1} (it scores its position {score:+.2f})")
        board = after(board, move, player)
        if won(board, player) or not legal_moves(board):
            show(board)
            print("Draw." if not won(board, player) else "You win!" if player == you else "AI wins!")
            return
        player = -player


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "train":
        train()
    elif command == "play":
        play()
    elif command:
        print(__doc__)
    else:  # double-clicked: train if needed, then play until you stop
        try:
            if not os.path.exists(MODEL_FILE):
                print("Training first. This takes about a minute...\n")
                train()
            while True:
                play()
                if not input("Play again? (y/n) ").lower().startswith("y"):
                    break
        except Exception:
            import traceback
            traceback.print_exc()
            input("\nSomething went wrong. Press Enter to close.")
