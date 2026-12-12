# 4-sight
Final project for COMP3220 that implements two game playing agents for Connect 4.

# How to run
```python
pip install -r requirements.txt     #install packages
python src/game.py                  #run game
```

# AI strategy
In `src/game.py`, set `AI_TYPE` to `AggressiveAI` or `DefensiveAI` before running the game. Both inherit the same search from `AI`, but each evaluates different board features.
