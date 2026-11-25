def turn_intervals(x, s, hi=0.5):
    state = 1 if s[0] > 0 else -1
    last_x = x[0]                   # last sample confidently in the current state
    turns = []
    for k in range(1, len(s)):
        if s[k] * state > hi:       # confidently still in the current state
            last_x = x[k]
        elif s[k] * state < -hi:    # confidently in the other state -> a turn happened
            turns.append((last_x, x[k]))
            state = -state
            last_x = x[k]
    return turns
