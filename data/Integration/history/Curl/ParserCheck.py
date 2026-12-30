# SPDX-License-Identifier: Apache-2.0
"""Offline parser self-test. This never opens Vulkan."""
import struct, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from Run import CLIENTS,MODE_COUNT,inspect,diff
for c in CLIENTS:
    vals=[]; at=0; buff=bytearray()
    for z in (0,1):
        for i in range(MODE_COUNT[c]):
            mode=i if i<6 else i+16
            if c=='Callback': b=bytearray(7*75*16)
            elif c=='Diffuse':
                b=bytearray()
                for f in range(1,15):
                    n=min(f*32,96)
                    b+=struct.pack('<I',n)+bytearray((n+32)*32)
            else:
                b=bytearray(8*3*16*(9 if c=='Phase' else 21)*(2 if mode&16 else 1))
            struct.pack_into('f',b,12,float(z))
            buff.extend(b)
            vals.append(f"RECORD mode={mode} zero={z} begin={at} end={len(buff)} ok=1")
            at=len(buff)
    x,m=inspect(bytes(buff),c,'\n'.join(vals))
    assert all(m.values()) and not diff(x,x)['changedWords']
    struct.pack_into('f',buff,16,-1.0)
    y,_=inspect(bytes(buff),c,'\n'.join(vals))
    assert diff(x,y)['changedWords']==1 and diff(x,y)['first']['frameWord']==4
    try:
        inspect(bytes(buff[:-4]),c,'\n'.join(vals))
    except ValueError:
        pass
    else:raise RuntimeError('Truncated trace accepted')
    struct.pack_into('f',buff,16,float('nan'))
    try:
        inspect(bytes(buff),c,'\n'.join(vals))
    except ValueError:
        pass
    else:raise RuntimeError('Nonfinite accepted')
    print(c,'synthetic parser passed')
