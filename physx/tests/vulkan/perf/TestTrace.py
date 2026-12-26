# SPDX-License-Identifier: Apache-2.0
"""Regression checks for chronological submit/wait trace statistics."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from Trace import api_dump, trace_sqlite


class TraceTiming(unittest.TestCase):
    def check_events(self, events, expected):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'trace.sqlite'
            db = sqlite3.connect(path)
            try:
                with db:
                    db.executescript("""
                        CREATE TABLE VULKAN_API(nameId INTEGER, start INTEGER, end INTEGER);
                        CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
                        INSERT INTO StringIds VALUES (0,'vkWaitForFences'), (1,'vkQueueSubmit'),
                            (2,'vkQueueSubmit2'), (3,'vkQueueSubmit2KHR'), (4,'vkResetFences');
                    """)
                    db.executemany('INSERT INTO VULKAN_API VALUES (?,?,?)', events)
            finally:
                db.close()
            result = trace_sqlite(path)['wait_return_to_next_submit']
            self.assertEqual(result, expected)

    def test_batched(self):
        # Two submits, two waits and another pair. Only the second wait precedes a submit.
        self.check_events([(1,0,100),(2,200,300),(0,400,800),(0,900,1000),(1,6000,6500),(0,6800,7000)],
                          dict(n=1, median_us=5, total_us=5))

    def test_unbalanced(self):
        self.check_events([(0,0,1000),(4,1500,1900),(3,3000,3100),(2,4000,5000)],
                          dict(n=1, median_us=2, total_us=2))

    def test_overlap(self):
        self.check_events([(1,0,100),(0,300,2000),(1,400,500),(0,2100,2400)], None)

    def test_no_events(self):
        self.check_events([], None)

    def test_submit2_khr_dump(self):
        buffer = dict(name='commandBuffer', value='0x10')
        groups = [dict(name='groupCount'+axis, value='2') for axis in 'XYZ']
        info = dict(name='pCommandBufferInfos', elements=[dict(members=[buffer])])
        submits = dict(name='pSubmits', elements=[dict(members=[info])])
        calls = [dict(name='vkBeginCommandBuffer', args=[buffer]),
                 dict(name='vkCmdDispatch', args=[buffer, *groups]),
                 dict(name='vkQueueSubmit2KHR', args=[submits])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'dump.json'
            path.write_text(json.dumps([dict(apiCalls=calls)]), encoding='utf8')
            self.assertEqual(api_dump(path)['batches'], [dict(vkCmdDispatch=1, groups=8)])


if __name__ == '__main__':
    unittest.main()
