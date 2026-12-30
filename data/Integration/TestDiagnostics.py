# SPDX-License-Identifier: Apache-2.0
"""Check the interpretation of incomplete diagnostics using in-memory events."""
from contextlib import closing
from pathlib import Path
import runpy
import sqlite3
import unittest

HERE = Path(__file__).resolve().parent
queue = runpy.run_path(str(HERE/'QueueTrace.py'))
marks = runpy.run_path(str(HERE/'FrameMarks.py'))
mixed = runpy.run_path(str(HERE/'MixedStudy.py'))


class Diagnostics(unittest.TestCase):
    def test_ball_height(self):
        compare = mixed['height_difference']
        a = [[1, 0], [0, 0.5], [0, 0.2], [0, 0.2]]
        b = [[2, 0], [0, 0.499], [0, 0.3], [0, 0.2]]
        result = compare(a, b)
        self.assertEqual((result['first'], result['first_001'], result['peak_frame']), (1, 2, 2))
        self.assertAlmostEqual(result['peak'], 0.1)
        self.assertEqual(result['end'], 0)
        self.assertIsNone(compare(a, a)['first'])
        self.assertRaises(ValueError, compare, a, b[1:])

    def test_pre_frame_creation(self):
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript("""
                CREATE TABLE NVTX_EVENTS(start,end,text,textId);
                INSERT INTO NVTX_EVENTS VALUES (100,200,'physx.frame.0',NULL);
                CREATE TABLE StringIds(id,value);
                INSERT INTO StringIds VALUES (1,'vkCreateComputePipelines');
                CREATE TABLE VULKAN_API(start,end,nameId);
                INSERT INTO VULKAN_API VALUES (70,85,1),(78,100,1),(95,105,1),(115,150,1);
            """)
            result = marks['setup_pipelines'](db)
            self.assertEqual(result, dict(total_calls=4, total_duration_ns=82, crossing=1,
                                          setup_ns=[[-30,-15],[-22,0]], setup_union_ns=30))
            db.execute("DELETE FROM NVTX_EVENTS")
            with self.assertRaises(ValueError):
                marks['setup_pipelines'](db)

    def setup_queue(self, db):
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES(1,'vkQueueSubmit'),(2,'vkQueueSubmit2'),(3,'vkWaitForFences');
            CREATE TABLE VULKAN_API(start,end,nameId,contextId,correlationId,endCorrelationId,globalTid);
            INSERT INTO VULKAN_API VALUES
            (0,10,1,6,2,2,100),(20,85,3,6,4,4,100),
            (90,100,2,6,7,7,100),(110,120,1,6,20,20,101),(180,190,2,6,21,21,101);
        """)

    def test_missing_and_ambiguous_work(self):
        with closing(sqlite3.connect(':memory:')) as db:
            self.setup_queue(db)
            result = queue['analyze'](db)
            self.assertEqual((result['submits'], result['matched']), (4, 0))
            self.assertEqual(result['consecutive_workloads']['n'], 0)
            self.assertEqual(result['wait_return_to_submit']['n'], 1)
            db.executescript("""
                CREATE TABLE VULKAN_WORKLOAD(start,end,nameId,contextId,correlationId,endCorrelationId,gpu,globalTid);
                INSERT INTO VULKAN_WORKLOAD(start,end,nameId,contextId,correlationId,endCorrelationId) VALUES
                (15,78,1,6,2,2),(105,107,2,6,6,6),(109,112,2,6,7,7),(109,112,2,6,7,7),
                (125,185,1,6,20,20),(191,198,2,6,21,21);
            """)
            result = queue['analyze'](db)
            self.assertEqual(result['matched'], 3)
            self.assertEqual(result['consecutive_workloads']['n'], 1)
            self.assertEqual(result['before_cpu_submit']['n'], 0)
            self.assertEqual(result['cpu_submit_started_before_completion']['median_us'], 0.005)
            db.execute("INSERT INTO VULKAN_WORKLOAD VALUES(187,189,1,6,26,26,NULL,NULL)")
            self.assertEqual(queue['analyze'](db)['consecutive_workloads']['n'], 0)
            db.execute("UPDATE VULKAN_WORKLOAD SET gpu=2 WHERE start=187")
            self.assertRaises(ValueError, queue['analyze'], db)

    def test_earlier_work_spanning_a_gap(self):
        with closing(sqlite3.connect(':memory:')) as db:
            self.setup_queue(db)
            db.executescript("""
                CREATE TABLE VULKAN_WORKLOAD(start,end,nameId,contextId,correlationId,endCorrelationId,gpu,globalTid);
                INSERT INTO VULKAN_WORKLOAD(start,end,nameId,contextId,correlationId,endCorrelationId) VALUES
                (1,200,1,6,1,1),(125,175,1,6,20,20),(187,196,2,6,21,21);
            """)
            result = queue['analyze'](db)
            self.assertEqual(result['overlapping_records'], 3)
            self.assertEqual(result['matched'], 0)
            self.assertEqual(result['consecutive_workloads']['n'], 0)

    def test_frame_intersections(self):
        with closing(sqlite3.connect(':memory:')) as db:
            self.setup_queue(db)
            db.executescript("""
                CREATE TABLE NVTX_EVENTS(start,end,text,textId);
                INSERT INTO NVTX_EVENTS VALUES(40,140,'physx.frame.0',NULL),(160,210,'physx.frame.1',NULL);
                INSERT INTO VULKAN_API VALUES(70,121,1,6,22,22,102);
                CREATE TABLE VULKAN_WORKLOAD(start,end,gpu,contextId,globalTid);
                INSERT INTO VULKAN_WORKLOAD(start,end) VALUES(33,50),(42,55);
            """)
            a, b = marks['read_frames'](db)
            self.assertEqual(a['wall_ns'], 100)
            self.assertEqual(a['api_union_ns'], 81)
            self.assertEqual(a['observed_work_ns'], 15)
            self.assertEqual(a['observed_sum_ns'], 23)
            self.assertEqual(b['api_union_ns'], 10)
            self.assertIsNone(b['observed_work_ns'])
            db.execute("INSERT INTO NVTX_EVENTS VALUES(240,300,'physx.frame.3',NULL)")
            self.assertRaises(ValueError, marks['read_frames'], db)


if __name__ == '__main__':
    unittest.main()
