// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceTopology.h"
#include "GuTriangleMesh.h"
#include "SurfacePlan.h"
#include <vector>
#include <cmath>
static bool surfaceTopology(PxPhysics& physics,vk::Context& ctx)
{
    vk::ComputePass pass(ctx);
    if(!pass.createCommands()) return false;
    PxU32 tests=0,units=0,copies=0;
    for(PxU32 mode=0;mode<6;++mode)
    {
        const PxU32 n=mode==0?3:mode==1?17:mode==2?65:mode==3?257:mode==4?1025:33;
        std::vector<PxVec3> points(n+2);
        std::vector<PxU32> indices;
        std::vector<PxU16> faceMaterials;
        points[0]=PxVec3(0);
        points[1]=PxVec3(0,0,1);
        const bool book=mode==5;
        for(PxU32 i=0;i<n;++i)
        {
            const float a=float(i)*(PxTwoPi/float(n));
            points[i+2]=PxVec3(PxCos(a),PxSin(a),.05f*PxSin(7*a));
            indices.insert(indices.end(),{0,book?1:i+2,book?i+2:(i+1)%n+2});
            faceMaterials.push_back(PxU16(i&1));
        }
        PxTriangleMeshDesc d;
        d.points.data=points.data();
        d.points.count=PxU32(points.size());
        d.points.stride=sizeof(PxVec3);
        d.triangles.data=indices.data();
        d.triangles.count=n;
        d.triangles.stride=3*sizeof(PxU32);
        d.materialIndices.data=faceMaterials.data();
        d.materialIndices.stride=sizeof(PxU16);
        PxCookingParams config(physics.getTolerancesScale());
        config.buildGPUData=true;
        config.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
        if(mode&1) config.meshPreprocessParams|=PxMeshPreprocessingFlag::eFORCE_32BIT_INDICES;
        auto* mesh=PxCreateTriangleMesh(config,d,physics.getPhysicsInsertionCallback());
        if(!mesh) return false;
        vk::SurfaceTopology model;
        const vk::SurfaceMaterial mat[]={{{1024,.3f,.01f,.1f},1,.05f},{{2048,.25f,.04f,.2f},2,.125f}};
        const auto& source=static_cast<const Gu::TriangleMesh&>(*mesh);
        const PxU32 vertices=mesh->getNbVertices();
        bool ok=model.cook(source,mat,2,mode==3);
        for(PxU32 t=0;ok && t<n;++t)
        {
            float damping;
            std::memcpy(&damping,model.damping.begin()+4*(model.triangles+model.pairs+t),4);
            ok=damping==mat[source.getMaterials()[source.mGRB_faceRemap[t]]].membrane.w;
        }
        PX_RELEASE(mesh);
        if(!ok || model.triangles!=n || model.pairs!=(book?n*(n-1)/2:n) ||
           model.membrane.count()+2*model.shared.count()!=n ||
           model.shared.count()+model.bending.count()!=model.pairs || !pass.begin()) return false;
        auto build=[&](vk::SurfacePlan& plan,const vk::SurfaceBatch& b){
            copies+=b.copies;
            units+=b.count();
            return !b.count() || plan.build(pass.cmd,vertices,b.count(),b.copies,b.words.begin(),
                                            4ull*b.words.size(),b.ends.begin(),b.ends.size());
        };
        vk::SurfacePlan single(ctx),combined(ctx),extra(ctx);
        if(!build(single,model.membrane) || !build(combined,model.shared) ||
           !build(extra,model.bending) || !pass.finish()) return false;
        ++tests;
    }
    std::printf("Surface topology: %u meshes, %u constraints, %u terminal copies\n",tests,units,copies);
    return true;
}
