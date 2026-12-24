import numpy as np

def frozen_z(log_x, log_y, alpha, beta, mean, std):
    #Z-score of the spread, using the values frozen at entry
    spread = (log_x - alpha - beta * log_y) / (1 + abs(beta))
    return (spread - mean) / std


def should_exit(entry_signal, z, z_exit):
    #entry_signal is 1 when we entered above zero, -1 when below
    if entry_signal == 1:
        return z < z_exit
    return z > -z_exit


def entry_signal(z, threshold):
    #1 = short x and long y, -1 = long x and short y, 0 = no trade
    if z > threshold:
        return 1
    if z < -threshold:
        return -1
    return 0

class EntryGate:
    #A pair can enter only after its z-score has crossed zero
    def __init__(self, n_pairs, threshold, initial_z=None):
        if initial_z is None:
            self.ready = np.zeros(n_pairs, dtype=bool)
        else:
            self.ready = np.isfinite(initial_z) & (np.abs(initial_z) <= threshold)
        self.threshold = threshold

    def update(self, z_now, z_before):
        self.ready |= z_now * z_before <= 0
        can_enter = self.ready.copy()
        self.ready &= ~(np.abs(z_now) > self.threshold)
        return can_enter

    def reset(self, cols):
        for col in cols:
            self.ready[col] = False
