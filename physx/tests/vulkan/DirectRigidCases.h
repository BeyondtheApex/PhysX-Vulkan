// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../source/vulkan/TgsFrameData.h"

namespace regression {
struct DirectCase
{
    static constexpr unsigned capacity=1021, count=513;
    using Body=physx::vk::TgsBodySim;
    using V=physx::vk::TgsVector;
    struct Pair { V linear,angular; };
    struct Data { float pose[count][7],vectors[4][count][3]; };
    static_assert(sizeof(Data)==count*19*4,"packed PxTransform and PxVec3");
    Body bodies[capacity]{};
    Pair previous[capacity]{},acceleration[capacity]{};
    unsigned ids[count]{};
    Data writes{},before{},after{};

    DirectCase()
    {
        for(unsigned i=0;i<capacity;++i)
        {
            float x=float(int(i%29)-13)*0.125f,y=float(int(i%47)-21)*0.25f;
            Body& b=bodies[i];
            b.linearMass={x,y,4,i%5 ? 2.f : 0.f};
            b.angularClamp={y,-x,-3,-20};
            b.inverseInertiaThreshold={i%7 ? 0.25f : 0.f,1,2.5f,400};
            b.rotation={0.36f,-0.48f,0.48f,0.64f};
            b.position={x,-y,x+y,0};
            b.actorRotation=i%3 ? V{0,0.6f,0,0.8f} : V{0,0,0,1};
            b.actorPositionImpulse={0.125f,x,-0.375f,999};
            b.externalLinear={5,6,7,0};
            b.externalAngular={1,2,3,0};
            b.locks=uint16_t(i%64);
            previous[i]={{-x,y,7,8},{y,x,9,10}};
            acceleration[i]={{-3,x,2,0},{1,-2,y,0}};
        }
        for(unsigned i=0;i<count;++i)
        {
            ids[i]=(i*311+capacity-1)%capacity;
            float* pose=writes.pose[i];
            pose[0]=i%2 ? -0.48f : 0.48f;
            pose[1]=0.64f; pose[2]=-0.36f; pose[3]=0.48f;
            pose[4]=float(i)*0.03125f; pose[5]=1.25f; pose[6]=-2.f;
            for(unsigned j=0;j<4;++j)
                for(unsigned k=0;k<3;++k)
                    writes.vectors[j][i][k]=float(int((i*19+j*53+k*11)%67)-32)*0.125f;
        }
    }
};
}
