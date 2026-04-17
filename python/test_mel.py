import numpy as np
from features.feature_extraction import get_default_filterbank

fb = get_default_filterbank()
def get_idx(hz):
    bins = np.zeros(fb.n_bins)
    idx = int(hz / (16000/1024))
    bins[idx] = 1.0
    energies = fb.filters @ bins
    return np.argmax(energies)

print("Low E (82Hz) bin:", get_idx(82.4))
print("High E (330Hz) bin:", get_idx(329.6))
