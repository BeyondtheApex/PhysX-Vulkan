// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../source/vulkan/RigidShapeData.h"
#include "DirectRigidCases.h"

namespace regression {
struct ShapeCase
{
    using Shape=physx::vk::RigidShape;
    using Result=physx::vk::RigidShapeResult;
    using V=physx::vk::TgsVector;
    static constexpr unsigned count=2221,vertices=9;
    Shape shapes[count]{};
    V points[vertices]={{0,0,0,0},{-1,0,0,0},{1,0,0,0},{0,1,0,0},{0,0,1,0},
                        {-0.25f,-1,-0.25f,0},{0.5f,0.125f,-1.5f,0},{-1,1,-1,0},{0.75f,1,1,0}};
    ShapeCase()
    {
        for(unsigned i=0;i<count;++i)
        {
            auto& s=shapes[i];
            // Interleaved owners, holes, untouched bodies and a large compound.
            s.node=i%17==0 ? ~0u : i<157 ? DirectCase::capacity-1 : i*43%DirectCase::capacity;
            s.rotation=i%3 ? V{0.5f,0.5f,-0.5f,0.5f} : V{0,-0.6f,0,0.8f};
            s.position[0]=float(int(i%13)-7)*0.25f;
            s.position[1]=float(i%5)*0.125f;
            s.position[2]=-0.375f;
            constexpr unsigned types[]={0,2,3,5,5,5,8,9};
            s.type=types[i%8];
            s.maximum[0]=s.type==0 ? 0.25f : 0.75f;
            s.maximum[1]=0.25f;
            s.maximum[2]=s.type==3 ? 0.375f : 0.25f;
            for(unsigned j=0;j<3;++j) s.minimum[j]=-s.maximum[j];
            if(s.type>=5)
            {
                s.minimum[0]=-1.25f;
                s.minimum[2]=-1.5f;
                s.maximum[1]=1.25f;
            }
            if(i%8==3 || i%8==4)
            {
                s.vertices=vertices-1;
                s.first=1;
                s.scale[0]=i%8==3 ? 1.125f : 1;
                s.scale[1]=i%8==3 ? 0.5f : 1;
                s.scale[2]=i%8==3 ? 2.f : 1.f;
                s.scaleRotation={0.6f,0,0,0.8f};
            }
        }
    }
};
}
