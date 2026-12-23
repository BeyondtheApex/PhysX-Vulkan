// SPDX-License-Identifier: Apache-2.0
#pragma once

// A different device snapshot makes accidental use of the SDK input
// observable even when it yields a valid query. Inspect every output word,
// including the prior mesh offset that drives persistent manifold refresh.
static bool testSceneMeshQueries(vk::Context& ctx)
{
    constexpr unsigned pairs=257;
    vk::SceneShapeCache cache;
    struct Cleanup {
        vk::SceneShapeCache& cache; VkDevice device;
        ~Cleanup() { cache.destroy(device); }
    } cleanup{cache,ctx.device};
    vk::SceneMeshQueries queries(ctx);
    vk::DirectRigid submit(ctx);
    Inputs inspect(ctx);
    vk::RigidShapeResult device[2]={};
    const PxBounds3 box(PxVec3(-1,-2,-3),PxVec3(1,2,3));
    if(!submit.init() || !cache.host.create(ctx,sizeof(device),true) ||
       !cache.gpu.create(ctx,sizeof(device),false) || !cache.indices.resize(4098,~0u) ||
       !inspect.v.create(ctx,sizeof(vk::MeshQuery)*pairs,true)) return false;
    for(unsigned i=0;i<2;++i)
    {
        unsigned id=i ? 4097 : 17;
        cache.active.pushBack(id);
        cache.indices[id]=i;
        auto& sdk=static_cast<vk::RigidShapeResult*>(cache.host.mapped)[i];
        sdk={};
        sdk.rotation.w=1;
        std::memcpy(sdk.minimum,&box,sizeof(box));
        device[i]=sdk;
        device[i].position[0]=float(i+3);
        device[i].minimum[0]+=float(i+3);
        device[i].maximum[0]+=float(i+3);
    }
    cache.published=true;
    if(!submit.begin()) return false;
    vkCmdUpdateBuffer(submit.cmd,cache.gpu.handle,0,sizeof(device),device);
    if(!submit.finish()) return false;

    const PxTransform identity(PxIdentity),spin(PxQuat(0,1,0,0));
    vk::MeshInstance a={},b={};
    a.id=17; a.base=a.prior=12; a.material=9; a.distance=0.25f;
    a.scale={1,2,3,0}; a.rotation={0,0,1,0};
    a.extentHeight={0.125f,2,1,0}; a.centerRadius={1,2,3,0};
    b.id=4097; b.base=b.prior=42; b.material=7; b.distance=0.125f;
    b.scale={2,1,0.5f,1}; b.rotation.w=1;
    auto add=[&](const PxTransform& pose,const PxBounds3& bounds) {
        return queries.add(a,cache,pose,&bounds) && queries.add(b,cache,identity,nullptr) &&
               queries.find(a.id)==0 && queries.find(b.id)==1;
    };
    for(unsigned frame=0;frame<9;++frame)
    {
        if(frame==3) { a.base=24; b.base=84; } // compact the geometry pack
        if(frame==4) { a.prior=24; b.prior=PX_MAX_U32; } // edited field
        if(frame==5) { b.prior=84; a.scale.y=4; }
        if(frame==6)
        {
            // Reject an invalid history reference after staging an edit.
            // The rejected batch must not replace the last published queries.
            b.material=13;
            if(!queries.begin(1) || !add(identity,box) || queries.pair({0,1,1,pairs+1,0,0,{}}) ||
               queries.publish()) return false;
        }
        if(frame==7) { a.prior=0; a.base=48; } // new hull
        if(frame==8) { a.prior=48; if(!queries.begin(0)) return false; }
        const bool rotated=frame==2,edited=frame==6;
        PxBounds3 current=box;
        if(edited) current.maximum.z=7;
        if(!queries.begin(pairs) || !add(rotated ? spin : identity,current) ||
           queries.residentCount()!=(rotated || edited ? 1u : 2u) || queries.add(a,cache,identity,&box))
            return false;
        for(unsigned i=0;i<pairs;++i)
        {
            const unsigned j=frame%2 ? pairs-1-i : i;
            const unsigned prior=frame && frame!=8 ? pairs-i : 0;
            if(!queries.pair({0,1,j,prior,j*16,j&1,{}})) return false;
        }
        if(!submit.begin() || !queries.record(submit.cmd,cache,1.f) || queries.queries().mapped ||
           (frame==1 && queries.uploadBytes()!=sizeof(vk::MeshJob)*pairs)) return false;
        const VkBufferCopy copy={0,0,inspect.v.size};
        vkCmdCopyBuffer(submit.cmd,queries.queries().handle,inspect.v.handle,1,&copy);
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(submit.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        if(!submit.finish()) return false;
        for(unsigned i=0;i<pairs;++i)
        {
            const unsigned j=frame%2 ? pairs-1-i : i;
            const auto& q=static_cast<const vk::MeshQuery*>(inspect.v.mapped)[i];
            vk::MeshQuery wanted={};
            const float x=rotated || edited ? 0.f : 3.f;
            wanted.minimum={x-1,-2,-3,a.distance};
            wanted.maximum={x+1,2,current.maximum.z,b.distance};
            wanted.shapePos={x,0,0,0.03125f};
            wanted.shapeRotation=rotated ? vk::TgsVector{0,1,0,0} : vk::TgsVector{0,0,0,1};
            wanted.localCenter[0]=1; wanted.localCenter[1]=a.scale.y*2; wanted.localCenter[2]=9;
            wanted.meshPos.x=4; wanted.meshRotation.w=1;
            wanted.scale=b.scale; wanted.scaleRotation=b.rotation;
            wanted.sphereMaterial=a.material; wanted.meshMaterial=b.material;
            wanted.flip=j&1; wanted.initialState=j*16;
            wanted.meshBase=b.base; wanted.manager=j; wanted.meshShape=b.id;
            if(frame==1 || frame==2 || frame==3 || frame==6) wanted.cacheSlot=pairs-i;
            if(frame==3) wanted.previousBasePlusOne=43;
            std::memcpy(wanted.polyScale,&a.scale,12);
            wanted.polyRotation=a.rotation; wanted.hull=a.base;
            if(std::memcmp(&wanted,&q,sizeof(q)))
            {
                unsigned actual[52],expected[52];
                std::memcpy(actual,&q,sizeof(q)); std::memcpy(expected,&wanted,sizeof(wanted));
                for(unsigned k=0;k<52;++k)
                    if(actual[k]!=expected[k]) std::fprintf(stderr,"Mesh query %u/%u word %u got %08x expected %08x\n",
                                                           frame,i,k,actual[k],expected[k]);
                return false;
            }
        }
        if(!queries.publish() || queries.publish()) return false;
    }
    std::puts("Scene mesh queries: 2313 records, resident bounds, edits, relocation, history and rejection recovery passed");
    return true;
}
