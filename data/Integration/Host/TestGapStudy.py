# SPDX-License-Identifier: Apache-2.0
"""Exercise the gap classifier without a GPU, Nsight, or on-disk traces."""
import json
from pathlib import Path
import runpy
import sqlite3
import unittest

HERE = Path(__file__).resolve().parent
gap = runpy.run_path(str(HERE/'GapStudy.py'))
marks = runpy.run_path(str(HERE.parent/'FrameMarks.py'))
PID, MAIN, WORKER = 914325, 573893, 896472


def gid(tid):
    return (PID << 24) | tid


class Sampler:
    def __init__(self, shift=0, owner=MAIN):
        self.shift = shift
        self.owner = owner

    def read_bytes(self):
        lines = [
            ('INFO', 10**9, 9700, 13000, PID, self.owner, 1500, 60000, 7, 0, 4),
            ('MARK', 10000, MAIN, 1, 0), ('MARK', 10980, MAIN, 1, 1),
            ('MARK', 11100+self.shift, MAIN, 2, 0), ('MARK', 12080+self.shift, MAIN, 2, 1),
            ('IP', 1, '0xabcdef', 'PhysX_64', '0x42', 'physx::PxSyncImpl::wait', 0, 'private', 1, 0),
            ('IP', 2, '0xabcdef', 'PhysX_64', '0x42', 'physx::SceneDynamics::solve', 0, 'private', 1, 0),
            ('IP', 3, '0xabcdef', 'private', '0x42', 'secret', 0, 'private', 1, 0)]
        for i, (tid, begin, end, blocked, symbol) in enumerate([
            (MAIN, 201, 205, 0, 1),      # touches left after projection
            (MAIN, 250, 260, 0, 1),      # inside, different thread
            (WORKER, 450, 460, 1, 1),    # wait probe, not a cycle sample
            (WORKER, 550, 570, 0, 2),    # inside, subsequent submitter
            (WORKER, 575, 580, 0, 2),    # right bound reaches next submit
            (WORKER, 625, 640, 0, 3),    # outside
            (MAIN, 970, 990, 0, 1)]):    # crosses QPC marker
            lines.append(('SAMPLE', i, tid, 0, 10000+begin, 10000+end, 1, 12, blocked, symbol))
        return '\n'.join('\t'.join(map(str, r)) for r in lines).encode()


class Gaps(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript(f"""
            CREATE TABLE StringIds(id,value);
            INSERT INTO StringIds VALUES (1,'vkQueueSubmit'),(2,'vkQueueSubmit2'),
              (3,'vkWaitForFences'),(4,'vkCmdBindPipeline'),(5,'vkUpdateDescriptorSets'),(6,'vkMapMemory');
            CREATE TABLE VULKAN_API(start,end,nameId,contextId,correlationId,endCorrelationId,globalTid);
            INSERT INTO VULKAN_API VALUES
              (10,20,1,1,1,1,{gid(MAIN)}),(150,160,1,1,2,2,{gid(MAIN)}),
              (250,350,3,1,7,7,{gid(MAIN)}),(355,370,4,1,8,8,{gid(WORKER)}),
              (560,600,5,1,9,9,{gid(WORKER)}),(620,640,6,1,10,10,{gid(MAIN)}),
              (700,710,2,1,3,3,{gid(WORKER)}),(1300,1310,1,1,4,4,{gid(WORKER)}),
              (1800,1810,1,1,5,5,{gid(WORKER)});
            CREATE TABLE VULKAN_WORKLOAD(start,end,nameId,contextId,correlationId,endCorrelationId,gpu,globalTid);
            INSERT INTO VULKAN_WORKLOAD VALUES
              (25,75,1,1,1,1,0,42),(175,300,1,1,2,2,0,42),(750,870,2,1,3,3,0,42),
              (1320,1520,1,1,4,4,0,42),(1850,1980,1,1,5,5,0,42);
            CREATE TABLE NVTX_EVENTS(start,end,text,textId,globalTid);
            INSERT INTO NVTX_EVENTS VALUES
              (0,90,'physx.frame.0',NULL,{gid(MAIN)}),(100,1100,'physx.frame.1',NULL,{gid(MAIN)}),
              (1200,2200,'physx.frame.2',NULL,{gid(MAIN)});
        """)

    def result(self, tsv=None):
        return gap['study'](*gap['capture'](self.db, 1, tsv), details=True)

    def test_complete_frame_only(self):
        out = self.result(Sampler())
        self.assertEqual((out['frames'], out['submits'], out['pairs'], out['gaps']), (2, 4, 2, 2))
        self.assertEqual((out['total_ns'], out['median_ns']), (680, 340))
        first = out['rows'][0]
        self.assertEqual((first['frame'], first['start_ns'], first['end_ns']), (1, 200, 600))
        self.assertEqual(first['api_ns'], dict(wait=50, record=55, other=20, overlap=0, uncovered=275))
        self.assertEqual((out['boundary'], out['outside']), (2, 1))
        self.assertEqual(out['samples'], {'PxSyncImpl::wait': 1, 'SceneDynamics::solve': 1, 'wait_probe': 1})
        self.assertEqual(out['next_submitter'], {'SceneDynamics::solve': 1, 'wait_probe': 1})

    def test_class_overlap_and_clipping(self):
        result = gap['coverage'](0, 100, [(-8, 20, 0), (10, 40, 0), (35, 50, 1),
                                         (48, 55, 2), (90, 90, 1), (115, 130, 2)])
        self.assertEqual(result, dict(wait=35, record=8, other=5, overlap=7, uncovered=45))

    def test_missing_and_pending(self):
        self.db.execute("DELETE FROM VULKAN_WORKLOAD WHERE correlationId=2")
        self.db.execute("UPDATE VULKAN_WORKLOAD SET end=1820 WHERE correlationId=4")
        out = self.result()
        self.assertEqual((out['unresolved'], out['already_started'], out['gaps']), (1, 1, 0))
        self.assertIsNone(out['median_ns'])
        self.assertIsNone(out['api_ns'])

    def test_do_not_bridge_an_intervening_event(self):
        self.db.execute("INSERT INTO VULKAN_WORKLOAD VALUES(500,510,1,1,88,88,0,42)")
        self.db.execute("UPDATE VULKAN_WORKLOAD SET end=2222 WHERE correlationId=5")
        out = self.result()
        self.assertEqual((out['unresolved'], out['crossing'], out['gaps']), (1, 1, 0))

    def test_unreliable_clocks_keep_api_only(self):
        class Incomplete:
            @staticmethod
            def read_bytes():
                return b'INFO\t1\t2\t3\n'

        for sampler, expected in [(None, 'no_cpu'), (Sampler(shift=100), 'clock_mismatch'),
                                  (Sampler(owner=WORKER), 'identity_mismatch'),
                                  (Incomplete(), 'invalid_sampler')]:
            out = self.result(sampler)
            self.assertEqual(out['clock'], expected)
            self.assertNotIn('samples', out)
            self.assertEqual(out['api_ns']['record'], 55)
        self.assertFalse(gap['clock_ok']([[0, 100]], [[0, 101]], 10**9))
        self.assertEqual(gap['envelope'](30000, 290, 10**7, 20, 280), (1899, 29101))

    def test_public_replay(self):
        events, payload = gap['capture'](self.db, 1, Sampler())
        payload.update(export='a'*64, source_log='b'*64)
        raw = json.dumps(dict(version=1, runs=dict(bench=payload)))
        for token in ('0xabcdef', 'private', 'secret', str(PID), str(MAIN), str(WORKER)):
            self.assertNotIn(token, raw)
        cpu = [dict(frame=1, nvtx_ns=1000, qpc_ns=980, blocked=1, threads={'0': 5},
                    physx={'PxSyncImpl::wait': 2, 'SceneDynamics::solve': 2}),
               dict(frame=2, nvtx_ns=1000, qpc_ns=980, blocked=0, threads={}, physx={})]
        ref = dict(export='a'*64, source_log='b'*64, params=['test', '10', '1', '2'],
                   host=dict(qpcHz=10**9, frames=cpu), frames=marks['read_frames'](self.db),
                   queue=dict(events=events))
        host = dict(runs=dict(bench=ref))
        bundle = json.loads(raw)
        bundle['summary'] = gap['replay'](bundle, host)
        self.assertEqual(gap['replay'](bundle, host, True)['bench']['gaps'], 2)
        bundle['summary']['bench']['gaps'] += 1
        self.assertRaises(ValueError, gap['replay'], bundle, host)
        del bundle['summary']
        bundle['runs']['bench']['calls'][0].pop()
        self.assertRaises(ValueError, gap['replay'], bundle, host)
        ref['export'] = 'c'*64
        self.assertRaises(ValueError, gap['replay'], json.loads(raw), host)


if __name__ == '__main__':
    unittest.main()
