import sys, time, math, random, csv
from multiprocessing import Pool, freeze_support
from board import Board
from ai import BOTS, AggressiveAI, WIN_SCORE

#each set position is (name, moves, columns that count as correct), columns count from 0 on the left
#the moves are played alternately starting with piece 0, then piece 0 is to move
TESTS = [
    ("Win in 1", [0, 1, 0, 1, 0, 2], {0}), #piece 0 has three stacked in column 0, so column 0 wins
    ("Block in 1", [0, 3, 1, 3, 6, 3], {3}), #piece 1 has three stacked in column 3, so piece 0 must block there
    ("Stop open two (trap)", [0, 3, 0, 4], {2, 5}), #piece 1 has columns 3 and 4 on the bottom row, play either end
]

def choose_move(ai, piece):
    #same idea as AI.get_move but in one process, so hundreds of games can run quickly
    best_score = -math.inf
    best_cols = []
    for col in ai.get_ordered_moves(piece):
        pos = ai.gb.drop_piece(col, piece)
        if ai.gb.check_win(piece + 1, pos):
            score = WIN_SCORE + ai.depth #immediate win
        else:
            score = -ai.negamax(1 - piece, max(ai.depth, 1) - 1, -math.inf, math.inf)
        ai.gb.undo(pos)
        if score > best_score:
            best_score = score
            best_cols = [col]
        elif score == best_score:
            best_cols.append(col)
    return random.choice(best_cols) #ties are broken at random like the real game

def play_game(args):
    #plays one full game, bot a is piece 0 and bot b is piece 1
    a, b, depth, start = args
    gb = Board()
    gb.turn = start #who moves first
    names = {0: a, 1: b}
    bots = {}
    for side in (0, 1):
        bots[side] = BOTS[names[side]](gb)
        bots[side].depth = depth
    times = {0: [], 1: []}
    while not gb.game_over:
        side = gb.turn
        t = time.time()
        if names[side] == "Random":
            col = bots[side].get_move(side) #the random bot just picks any legal column
        else:
            col = choose_move(bots[side], side)
        times[side].append(time.time() - t)
        gb.advance_turn(col)
    #winner, then the average and longest move time for each side
    return (gb.winner, sum(times[0]) / len(times[0]), sum(times[1]) / len(times[1]),
            max(times[0]), max(times[1]))

def run_matchup(pool, a, b, depth, games):
    #the start alternates every game so neither bot always goes first
    jobs = [(a, b, depth, i % 2) for i in range(games)]
    results = pool.map(play_game, jobs) #games run in parallel, one per cpu core
    a_wins = sum(1 for r in results if r[0] == 0)
    b_wins = sum(1 for r in results if r[0] == 1)
    starter_wins = sum(1 for r, job in zip(results, jobs) if r[0] == job[3])
    avg_a = sum(r[1] for r in results) / games
    avg_b = sum(r[2] for r in results) / games
    longest_a = max(r[3] for r in results)
    longest_b = max(r[4] for r in results)
    return [a, b, depth, games, a_wins, b_wins, games - a_wins - b_wins, starter_wins,
            round(avg_a, 3), round(avg_b, 3), round(longest_a, 3), round(longest_b, 3)]

def run_tests(depths, reps=10):
    #each test is repeated because ties are broken at random
    rows = []
    for bot in ("Aggressive", "Defensive"):
        for depth in depths:
            for name, moves, correct in TESTS:
                passed = 0
                for r in range(reps):
                    gb = Board()
                    for i, col in enumerate(moves):
                        gb.drop_piece(col, i % 2) #sets up the position
                    ai = BOTS[bot](gb)
                    ai.depth = depth
                    if choose_move(ai, 0) in correct:
                        passed += 1
                rows.append([bot, depth, name, f"{passed}/{reps}"])
    return rows

def run_pruning(depths):
    #searches the empty board with and without pruning and compares the nodes and time
    rows = []
    for depth in depths:
        results = {}
        for prune in (True, False):
            ai = AggressiveAI(Board())
            ai.prune = prune
            ai.nodes = 0
            start = time.time()
            score = ai.negamax(0, depth, -math.inf, math.inf)
            results[prune] = (score, ai.nodes, round(time.time() - start, 2))
        saved = 100 * (1 - results[True][1] / results[False][1])
        rows.append([depth, results[True][0] == results[False][0], results[True][1], results[False][1],
                     results[True][2], results[False][2], f"{saved:.0f}%"])
    return rows

def print_table(title, header, rows):
    #prints a markdown table that can be pasted into the report
    print(f"\n{title}")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")

if __name__ == '__main__':
    freeze_support() #same reason as game.py, the pool starts new processes
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    depths = [int(d) for d in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 4]
    matchups = [("Aggressive", "Defensive"), ("Aggressive", "Random"), ("Defensive", "Random")]

    #keep the pruning depths at 4 or below, no pruning gets very slow after that
    prune_head = ["depth", "same score", "nodes (prune)", "nodes (no prune)", "sec (prune)", "sec (no prune)", "nodes saved"]
    prune_rows = run_pruning([2, 3, 4])
    print_table("Pruning vs no pruning", prune_head, prune_rows)

    test_head = ["bot", "depth", "test", "passed"]
    test_rows = run_tests(depths)
    print_table("Set position tests", test_head, test_rows)

    match_head = ["bot A (piece 0)", "bot B (piece 1)", "depth", "games", "A wins", "B wins", "draws",
                  "starter wins", "A avg sec", "B avg sec", "A longest sec", "B longest sec"]
    match_rows = []
    with Pool() as pool:
        for depth in depths:
            for a, b in matchups:
                print(f"running {a} vs {b} at depth {depth}")
                match_rows.append(run_matchup(pool, a, b, depth, games))
    print_table("AI vs AI", match_head, match_rows)

    #the matchups laid out like the table in the report, wins and losses are for the first bot named
    report_head = ["Match", "Depth", "Games", "Wins", "Losses", "Draws", "Win Rate",
                   "Average Time Per Move", "Longest Time Per Move", "Winner"]
    report_rows = []
    for a, b, depth, played, a_wins, b_wins, draws, starter_wins, avg_a, avg_b, longest_a, longest_b in match_rows:
        if a_wins > b_wins:
            winner = a
        elif b_wins > a_wins:
            winner = b
        else:
            winner = "Tie"
        win_rate = f"{100 * a_wins / played:.0f}%"
        report_rows.append([f"{a} vs {b}", depth, played, a_wins, b_wins, draws, win_rate, avg_a, longest_a, winner])

    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        for title, header, rows in (("PRUNING", prune_head, prune_rows), ("TESTS", test_head, test_rows),
                                    ("MATCHUPS", report_head, report_rows)):
            writer.writerow([title])
            writer.writerow(header)
            writer.writerows(rows)
            writer.writerow([])
    print("saved results.csv")