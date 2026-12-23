// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxgShapeSim.h"
#include "PxsCachedTransform.h"
#include "PxgConvexConvexShape.h"
#include "RigidShapeCases.h"

static bool writeRigidShapes(FILE* file)
{
    using C=regression::ShapeCase;
    using B=regression::DirectCase;
    const C c;
    auto asVec=[](const float* v){ return PxVec3(v[0],v[1],v[2]); };
    const B input;
    static_assert(sizeof(PxsCachedTransform)==32 && sizeof(PxBounds3)==24,"shape cache ABI");
    std::vector<PxNodeIndex> nodes;
    std::vector<unsigned> handles;
    std::vector<PxgShapeSim> shapes(C::count);
    std::vector<PxsCachedTransform> cache(C::count);
    std::vector<PxBounds3> bounds(C::count);
    std::vector<unsigned> dirty(C::count);
    std::memset(cache.data(),0xcd,cache.size()*sizeof(cache[0]));
    std::memset(bounds.data(),0xcd,bounds.size()*sizeof(bounds[0]));
    // updateCacheAndBound reads the packed hull's vertex count at byte 17
    // and tightly packed float4 vertices starting at byte 48.
    std::vector<B::V> hull(3+C::vertices-1);
    reinterpret_cast<unsigned char*>(hull.data())[17]=C::vertices-1;
    std::memcpy(hull.data()+3,c.points+1,(C::vertices-1)*sizeof(B::V));
    auto* vertices=upload(hull.data(),hull.size());
    PxgShape convex[2]{};
    for(unsigned i=0;i<C::count;++i)
    {
        const auto& src=c.shapes[i];
        auto& s=shapes[i];
        std::memcpy(&s.mTransform,&src,sizeof(s.mTransform));
        s.mLocalBounds=PxBounds3(asVec(src.minimum),asVec(src.maximum));
        s.mShapeType=PxU16(src.type);
        s.mHullDataIndex=~0u;
        if(src.node!=~0u) s.mBodySimIndex=PxNodeIndex(src.node);
        if(src.vertices)
        {
            s.mHullDataIndex=src.scale[0]==1 ? 0 : 1;
            auto& shape=convex[s.mHullDataIndex];
            shape.hullOrMeshPtr=reinterpret_cast<size_t>(vertices);
            shape.scale.scale=asVec(src.scale);
            std::memcpy(&shape.scale.rotation,&src.scaleRotation,16);
        }
    }
    for(unsigned node=0;node<B::capacity;++node)
        for(unsigned i=0;i<C::count;++i)
            if(c.shapes[i].node==node)
            {
                nodes.emplace_back(node);
                handles.push_back(i);
            }

    PxgUpdateActorDataDesc desc{};
    desc.mBodySimBufferDeviceData=reinterpret_cast<PxgBodySim*>(upload(input.bodies,B::capacity));
    desc.mShapes=upload(convex,2);
    desc.mShapeSimsBufferDeviceData=upload(shapes.data(),C::count);
    desc.mRigidNodeIndices=upload(nodes.data(),nodes.size());
    desc.mShapeIndices=upload(handles.data(),handles.size());
    desc.mTransformCache=upload(cache.data(),C::count);
    desc.mBounds=upload(bounds.data(),C::count);
    desc.mUpdated=upload(dirty.data(),C::count);
    auto* d=upload(&desc);
    auto* ids=upload(input.ids,B::count);
    auto* data=upload(input.writes.pose,B::count);
    setRigidDynamicGlobalPose<<<(B::count+127)/128,128>>>(reinterpret_cast<PxTransform*>(data),ids,d,B::count,unsigned(nodes.size()));
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(cache.data(),desc.mTransformCache,C::count*sizeof(cache[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(bounds.data(),desc.mBounds,C::count*sizeof(bounds[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(dirty.data(),desc.mUpdated,C::count*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(ids)); CUDA_CALL(cudaFree(data)); CUDA_CALL(cudaFree(d)); CUDA_CALL(cudaFree(vertices));
    CUDA_CALL(cudaFree(desc.mUpdated)); CUDA_CALL(cudaFree(desc.mTransformCache)); CUDA_CALL(cudaFree(desc.mBounds));
    CUDA_CALL(cudaFree(desc.mBodySimBufferDeviceData)); CUDA_CALL(cudaFree(desc.mShapes));
    CUDA_CALL(cudaFree(desc.mRigidNodeIndices)); CUDA_CALL(cudaFree(desc.mShapeIndices));
    CUDA_CALL(cudaFree(const_cast<PxgShapeSim*>(desc.mShapeSimsBufferDeviceData)));
    std::vector<C::Result> out(C::count);
    for(unsigned i=0;i<C::count;++i)
    {
        std::memcpy(&out[i],&cache[i],32);
        std::memcpy(out[i].minimum,&bounds[i],24);
        out[i].updated=out[i].pendingBroadPhase=dirty[i];
    }
    return std::fwrite(out.data(),sizeof(out[0]),C::count,file)==C::count;
}
