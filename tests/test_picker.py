import argparse
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from obspy import Trace, UTCDateTime


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
SPEC = importlib.util.spec_from_file_location(
    "phase_picker", PROJECT_ROOT / "03_picking_fase.py",
)
PICKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PICKER)


class HorizontalSPickerTests(unittest.TestCase):
    def test_horizontal_picker_returns_utc_time_for_valid_sta_lta_trigger(self):
        start = UTCDateTime(10)
        traces = []
        for channel in ("HHN", "HHE"):
            trace = Trace(data=np.sin(np.arange(2000) / 10).astype(np.float32))
            trace.stats.network = "XX"
            trace.stats.station = "ST01"
            trace.stats.channel = channel
            trace.stats.sampling_rate = 20
            trace.stats.starttime = start
            traces.append(trace)

        def fake_sta_lta(envelope, nsta, nlta):
            cft = np.zeros(len(envelope))
            cft[900] = 5.0
            return cft

        args = argparse.Namespace(
            s_min_after=1.0, s_max_after=60.0, s_thresh=3.0,
        )
        with patch.object(PICKER, "classic_sta_lta", side_effect=fake_sta_lta):
            result = PICKER.pick_s_horizontal(traces, UTCDateTime(40), args)

        self.assertIsNotNone(result)
        self.assertIsInstance(result[0], UTCDateTime)
        self.assertAlmostEqual(result[0].timestamp, 55.0, places=6)


if __name__ == "__main__":
    unittest.main()
