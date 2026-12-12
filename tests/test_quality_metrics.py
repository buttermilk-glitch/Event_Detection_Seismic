import unittest

from common import (
    KM_PER_DEG,
    TTTable,
    has_full_coverage,
    inside_station_hull,
)


class EventQualityMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.travel_times = TTTable(
            dist_max_deg=1.0, ddist=0.05, depths=(5.0, 10.0, 20.0)
        )

    def test_s_p_distance_uses_travel_time_table(self):
        expected_km = 42.0
        distance_deg = expected_km / KM_PER_DEG
        sp_s = float(
            self.travel_times.ts(distance_deg, 10.0)[0]
            - self.travel_times.tp(distance_deg, 10.0)[0]
        )

        measured_km = self.travel_times.distance_from_sp(
            sp_s, 10.0, max_dist_deg=80.0 / KM_PER_DEG
        )

        self.assertAlmostEqual(measured_km, expected_km, delta=2.0)

    def test_convex_hull_membership(self):
        stations = [
            {"lat": 0.0, "lon": 0.0},
            {"lat": 0.0, "lon": 1.0},
            {"lat": 1.0, "lon": 0.0},
            {"lat": 1.0, "lon": 1.0},
        ]

        self.assertTrue(inside_station_hull(0.5, 0.5, stations))
        self.assertFalse(inside_station_hull(2.0, 2.0, stations))

    def test_event_coverage_requires_contiguous_samples(self):
        self.assertTrue(has_full_coverage([(0.0, 10.0, 1.0), (11.0, 20.0, 1.0)], 0.0, 20.0))
        self.assertFalse(has_full_coverage([(0.0, 10.0, 1.0), (12.0, 20.0, 1.0)], 0.0, 20.0))


if __name__ == "__main__":
    unittest.main()
