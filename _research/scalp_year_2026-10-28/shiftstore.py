import numpy as np
from backend.vivaly.bars import BarStore, C


class ShiftStore(BarStore):
    """Derivative snapshots (OI, long/short ratios) known only `lag` minutes later than stamped."""
    lag = 0

    def load(self, symbol, *a, **k):
        t, raw = super().load(symbol, *a, **k)
        if self.lag and len(raw):
            raw = raw.copy()
            for name in ('oi_value', 'top_pos_ratio', 'global_acc_ratio'):
                col = raw[:, C[name]].copy()
                raw[:, C[name]] = np.nan
                if self.lag > 0:
                    raw[self.lag:, C[name]] = col[:-self.lag]
                else:                                   # earlier: as the live REST feed sees it (archive is ~4 min late)
                    raw[:self.lag, C[name]] = col[-self.lag:]
        return t, raw

    def __getstate__(self):
        return {'root': self.root, 'lag': self.lag}

    def __setstate__(self, state):
        self.__init__(state['root'])
        self.lag = state['lag']
