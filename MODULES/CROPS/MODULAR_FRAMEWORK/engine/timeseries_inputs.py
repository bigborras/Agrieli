import numpy as np


class TimeSeriesInputs:
    def __init__(self, data: dict[str, np.ndarray], dates: np.ndarray):
        self.data = data  # dict of variable name -> [time, ...]
        self.dates = dates

    def get(self, var: str, time: np.datetime64):
        idx = np.where(self.dates == time)[0]
        if len(idx) == 0:
            raise KeyError(f"No data for time {time}")
        return self.data[var][idx[0]]