import random, math, copy, numpy as np, os
import settings
from multiprocessing import Pool
from numpy.lib.stride_tricks import sliding_window_view


def score_column(args):
    #each worker gets a separate board copy and evaluates one possible first move
    board, piece, col, depth, ai_type = args
    ai = ai_type(board)
    pos = ai.gb.drop_piece(col, piece)
    score = ai.evaluate(piece, depth, -math.inf, math.inf)
    ai.gb.undo(pos)
    return col, score


class AI:
    def __init__(self, board):
        self.gb = board
        self.depth = 3 #how many future moves the search considers

    def get_check_pos(self, col):
        c = 0
        while not self.gb.can_drop(c, col):
            c += 1 #goes up the column until an empty spot is found
            if c >= self.gb.height: #the column is full, so the move is invalid
                return False
        return (c, col)

    def get_ordered_moves(self, piece):
        moves = self.gb.get_valid_moves()
        center = settings.CENTER_COL
        moves.sort(key=lambda col: abs(center-col))
        #center moves are often useful and evaluating them first can improve alpha-beta pruning
        return moves

    def get_move(self, piece):
        valid_moves = self.get_ordered_moves(piece)
        #score each possible first move in parallel, using a separate board copy for each worker
        args = [
            (copy.deepcopy(self.gb), piece, col, self.depth, type(self))
            for col in valid_moves
        ]
        with Pool(processes=min(len(valid_moves), os.cpu_count())) as pool:
            results = pool.map(score_column, args)
        #randomly break ties so the ai does not always choose the same equally scored move
        best_col, best_score = max(results, key=lambda x: (x[1], random.randint(0,7)))
        return best_col

    def evaluate(self, piece, depth, alpha, beta):
        #score the current board from this player's perspective
        player_score = self.score_position(piece)
        if depth == 0 or self.gb.return_game_over():
            return player_score #stop searching at the depth limit or when the game is over

        opp_piece = 1 - piece
        best_opp_score = -math.inf
        valid_moves = self.get_ordered_moves(piece)
        for col in valid_moves:
            #try each opponent response and keep the best score they could achieve
            pos = self.gb.drop_piece(col, opp_piece)
            score = self.evaluate(opp_piece, depth - 1, -beta, -alpha)
            if score > best_opp_score:
                best_opp_score = score
            self.gb.undo(pos)
            #update alpha and stop searching once this branch cannot improve the result
            alpha = max(alpha, best_opp_score)
            if beta <= alpha:
                break
        #subtract the opponent's best response so risky moves score lower
        return player_score - best_opp_score

    def get_windows(self):
        #collect every group of four horizontally, vertically, and along both diagonals
        horizontal_windows = sliding_window_view(self.gb.board, (1, 4)).reshape(-1, 4)
        vertical_windows = sliding_window_view(self.gb.board, (4, 1)).reshape(-1, 4)
        pos_diag = sliding_window_view(self.gb.board, (4, 4))
        pos_diag = np.array(
            [pos_diag[i, j].diagonal() for i in range(pos_diag.shape[0]) for j in range(pos_diag.shape[1])]
        )
        flipped = np.fliplr(self.gb.board)
        neg_diag = sliding_window_view(flipped, (4, 4))
        neg_diag = np.array(
            [neg_diag[i, j].diagonal() for i in range(neg_diag.shape[0]) for j in range(neg_diag.shape[1])]
        )
        return np.concatenate([horizontal_windows, vertical_windows, pos_diag, neg_diag])

    def count_open_windows(self, piece, piece_count):
        #only count windows with no opponent pieces and enough empty spaces for this pattern
        #board pieces are stored as piece + 1, while empty spaces are stored as 0
        windows = self.get_windows()
        own_count = (windows == piece + 1).sum(axis=1)
        opponent_count = (windows == (1 - piece) + 1).sum(axis=1)
        empty_count = (windows == 0).sum(axis=1)
        return int(
            ((own_count == piece_count)
             & (opponent_count == 0)
             & (empty_count == 4 - piece_count)).sum()
        )

    def count_winning_moves(self, piece):
        winning_moves = 0
        for col in range(self.gb.width):
            #temporarily play in each legal column and check if it wins immediately
            position = self.gb.drop_piece(col, piece)
            if position:
                if self.gb.check_win(piece + 1, position):
                    winning_moves += 1
                self.gb.undo(position)
        return winning_moves

    def score_position(self, piece):
        #each strategy subclass defines which board features matter to its evaluation
        raise NotImplementedError("AI subclasses must provide a board evaluation.")


class AggressiveAI(AI):
    def score_position(self, piece):
        #favor center control and building the ai's own open patterns
        center = self.gb.board[:, settings.CENTER_COL]
        center_control = int((center == piece + 1).sum())
        own_threes = self.count_open_windows(piece, 3)
        own_twos = self.count_open_windows(piece, 2)
        #still account for opponent threats, but prioritize creating attacks
        opponent_threes = self.count_open_windows(1 - piece, 3)
        winning_moves = self.count_winning_moves(piece)
        opponent_winning_moves = self.count_winning_moves(1 - piece)

        #immediate wins are valuable; opponent winning moves remain costly
        return (
            center_control * 4 #control of the center helps create future lines
            + own_threes * 100 #reward open lines of three
            + own_twos * 8 #also reward early offensive setup
            + opponent_threes * -40 #discourage threats without over-prioritizing blocks
            + winning_moves * 2000 #take an immediate win when available
            + opponent_winning_moves * -1500 #avoid leaving an immediate reply
        )


class DefensiveAI(AI):
    def score_position(self, piece):
        #focus on the opponent's open threats instead of center control or own pairs
        own_threats = self.count_open_windows(piece, 3)
        opponent_threats = self.count_open_windows(1 - piece, 3)
        opponent_pairs = self.count_open_windows(1 - piece, 2)
        winning_moves = self.count_winning_moves(piece)
        opponent_winning_moves = self.count_winning_moves(1 - piece)

        #penalize immediate opponent wins most heavily so blocking them takes priority
        return (
            own_threats * 35 #retain some incentive to build a winning line
            + opponent_threats * -150 #strongly discourage open opponent threes
            + opponent_pairs * -12 #notice opponent setups before they become threes
            + winning_moves * 2000 #never overlook an immediate win
            + opponent_winning_moves * -2500 #prioritize stopping an immediate loss
        )
