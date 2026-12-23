// SPDX-License-Identifier: Apache-2.0
#pragma once

// The sphere narrow phase and the solver share a command buffer. SDF
// contacts stay in the CUDA-checked device stream. The two mesh headers
// exercise non-contiguous manager ordinals. A callback-owned entry must
// survive both gather stages. Compare all fields, including unused slots.
static bool testLinkReports(SdfSolve& world,bool mesh,bool useSdf)
{
    using namespace regression::articulation;
    using namespace physx::vk;
    auto fail=[](unsigned line) { std::fprintf(stderr,"Link reports failed at %u\n",line); return false; };
    Context& ctx=world.pass.ctx;
    ArticulationInertia pass(ctx);
    PrimitiveNphase spheres(ctx);
    DeviceBatch gpu(pass),ext(pass),raw(pass);
    Batch b(mesh?11:10);
    if(!pass.init() || !gpu.init(b) || !spheres.init()) return fail(__LINE__);
    constexpr PxU32 pairs=3,step=6,force=8,sdfBase=50;
    const PxU32 nt=PxU32(b.trees.size()),nl=PxU32(b.links.size()),nd=PxU32(b.dofs.size());
    const PxU32 np=PxU32(b.requests.size()),nb=3;
    const PxU32 nc=4+(mesh?2:0)+(useSdf?world.patches:0),points=step*nc;
    const PxU64 prefix=ContactChanges::reportBytes(pairs,step);
    if(!raw.ranges.create(ctx,pairs*sizeof(PrimitivePair)+sizeof(PrimitiveShape)+sizeof(PrimitiveMaterial),true) ||
       !raw.links.create(ctx,2*pairs*sizeof(PrimitiveTransform),true) ||
       !raw.joints.create(ctx,primitiveContactBytes(pairs,step),true) ||
       !raw.queries.create(ctx,ContactChanges::bytes(pairs),true) || !raw.scratch.create(ctx,4,true) ||
       !raw.banks.create(ctx,prefix+sizeof(PaddedMeshReport),true)) return fail(__LINE__);
    auto* pair=static_cast<PrimitivePair*>(raw.ranges.mapped);
    auto* pose=static_cast<PrimitiveTransform*>(raw.links.mapped);
    for(PxU32 i=0;i<pairs;++i)
    {
        pair[i]={0,0,2*i,2*i+1};
        pose[2*i]={{0,0,0,1},{1,float(i),0,.01f}};
        pose[2*i+1]={{0,0,0,1},{0,float(i),0,.01f}};
    }
    auto* shape=reinterpret_cast<PrimitiveShape*>(pair+pairs);
    *shape={.625f,0,0,0,0,{}};
    *reinterpret_cast<PrimitiveMaterial*>(shape+1)={.5f,.75f,0,0,0,0,0,0};
    std::memset(raw.joints.mapped,0,size_t(raw.joints.size));
    std::memset(raw.banks.mapped,0,size_t(raw.banks.size));
    auto* triangle=reinterpret_cast<PaddedMeshReport*>(static_cast<PxU8*>(raw.banks.mapped)+prefix);
    auto* headers=reinterpret_cast<PxContactPatch*>(triangle->patches);
    for(PxU32 i=0;i<2;++i)
    {
        headers[i].internalFlags=1;
        headers[i].normal=PxVec3(0,i?1.f:-1.f,0);
        headers[i].startContactIndex=PxU16(i);
        headers[i].nbContacts=PxU8(i+1);
        headers[i].staticFriction=.875f;
        headers[i].dynamicFriction=.625f;
    }
    for(unsigned i=0;i<3;++i) triangle->points[i]={-1,float(i),2,-.125f};
    PrimitiveStream stream={raw.ranges,raw.links,raw.joints,raw.scratch,pairs,1,1,2*pairs,0,
                            &raw.queries,&raw.banks,false,0,step};
    PrimitiveRange pr={mesh?raw.banks:raw.joints,raw.queries,mesh?pairs+4:pairs,0,mesh?pairs+2:pairs,0,
                       true,force,step,mesh?1u:0u,true};
    SdfSolverRange sr={world.world.pass,world.patches,world.points,0,world.patches,0,sdfBase};
    LinkContactReports reports={&pr,useSdf?&sr:nullptr,sdfBase+world.points};
    const auto head=pass.bytes(nt,nl,nd,b.local,np,b.pathCells,true,true);
    const auto tail=pass.contactBytes(nc,points,nl);
    const auto bytes=pass.contactInputBytes(nl,nb,nc,points);
    if(!ext.joints.create(ctx,bytes+nc*sizeof(LinkContactOrigin),true) ||
       !ext.scratch.create(ctx,head+tail+reports.claimBytes(),true)) return fail(__LINE__);
    ContactCases cases(b,true);
    auto* bodies=static_cast<TgsPrepBody*>(ext.joints.mapped);
    auto* props=reinterpret_cast<LinkContact*>(bodies+nb);
    auto* src=reinterpret_cast<TgsManifold*>(props+nl);
    auto* pts=reinterpret_cast<TgsPoint*>(src+nc);
    auto* anchors=reinterpret_cast<TgsFrictionCache*>(pts+points);
    auto* origin=reinterpret_cast<LinkContactOrigin*>(anchors+nc);
    std::copy_n(cases.bodies.begin(),nb,bodies);
    std::copy_n(cases.properties.begin(),nl,props);
    std::memset(src,0,nc*sizeof(*src));
    std::memset(anchors,0,nc*sizeof(*anchors));
    std::memset(pts,0xff,points*sizeof(*pts));
    std::vector<TgsManifold> expected(nc);
    std::vector<TgsPoint> expectedPoints(points);
    std::memset(expectedPoints.data(),0xff,points*sizeof(*pts));
    PxU32 slot=0,local=0,fromSdf=0,sphere=0,fromMesh=0,provided=0;
    for(PxU32 i=0;i<nc;++i)
    {
        auto& m=src[i];
        m.bodyA=nb+b.trees[5].first+1+i*20/nc;
        m.bodyB=i%2;
        m.flags=(i&1)|4;
        m.material.x=.0009765625f;
        m.scales={.5f,.25f,1,1};
        m.torsionRadius=.0625f;
        m.patchIndex=100+i;
        auto& e=expected[i];
        auto* out=expectedPoints.data()+i*step;
        if(i==2)
        {
            m.flags|=2;
            m.count=1; m.firstPoint=i*step; m.writeback=0;
            m.normalRestitution={0,0,1,0};
            pts[i*step]=out[0]={{.25f,0,0,-.1f},{1,0,0,2}};
            origin[i]={LinkContactOrigin::Provided,m};
            e=m;
            ++provided;
            continue;
        }
        if(useSdf && fromSdf<world.patches && (i%3==1 || sphere+fromMesh==pr.count))
        {
            while(slot<world.managers && local>=world.locations[slot].patches) { ++slot; local=0; }
            if(slot>=world.managers) return fail(__LINE__);
            const auto& loc=world.locations[slot];
            const PxU32 j=loc.patches-1-local++;
            SdfSolverRange::route(m,loc,slot,j);
            origin[i]={LinkContactOrigin::Sdf,m};
            e=m;
            const auto& patch=world.headers[loc.patch+j];
            const PxU32 begin=loc.firstPoint+patch.startContactIndex;
            e.flags|=(patch.materialFlags&1?8u:0u)|(patch.materialFlags&16u);
            e.count=patch.nbContacts;
            e.normalRestitution={patch.normal.x,patch.normal.y,patch.normal.z,patch.restitution};
            e.material={m.material.x,patch.staticFriction,patch.dynamicFriction,patch.damping};
            e.writeback=sdfBase+begin;
            for(PxU32 k=0;k<e.count;++k)
            {
                const auto& pt=world.contacts[begin+k];
                out[k]={{pt.contact.x,pt.contact.y,pt.contact.z,pt.separation},{0,0,0,PX_MAX_F32}};
            }
            ++fromSdf;
        }
        else if(mesh && fromMesh<2 && (sphere==1 || sphere==pairs))
        {
            const PxU32 j=1-fromMesh++;
            m.manager=pairs+j;
            m.count=2; m.firstPoint=3;
            origin[i]={LinkContactOrigin::Primitive,m};
            e=m;
            e.count=j+1;
            e.normalRestitution={0,j?1.f:-1.f,0,0};
            e.material={m.material.x,.875f,.625f,0};
            e.writeback=force+6*pairs+j;
            for(PxU32 k=0;k<e.count;++k) out[k]={triangle->points[j+k],{0,0,0,PX_MAX_F32}};
        }
        else
        {
            if(sphere>=pairs) return fail(__LINE__);
            m.manager=pairs-1-sphere++;
            origin[i]={LinkContactOrigin::Primitive,m};
            e=m;
            e.count=1;
            e.normalRestitution={1,0,0,0};
            e.material={m.material.x,.75f,.5f,0};
            e.writeback=force+m.manager;
            out[0]={{.625f,float(m.manager),0,-.25f},{0,0,0,PX_MAX_F32}};
        }
        e.firstPoint=i*step;
    }
    if(provided!=1 || sphere+fromMesh!=pr.count || fromSdf!=(useSdf?world.patches:0)) return fail(__LINE__);
    ArticulationInertia::ContactSetup contacts={ext.joints,nb,nc,points,cases.bounce,cases.bias};
    contacts.staticCount=nc;
    contacts.pointStride=step;
    contacts.reports=&reports;
    ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,true};
    setup.contacts=&contacts;
    auto prepare=[&]() {
        return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,
                            ext.scratch,&gpu.queries,np,b.pathCells,&setup);
    };
    --ext.scratch.size;
    if(prepare()) return fail(__LINE__);
    ++ext.scratch.size;
    --ext.joints.size;
    if(prepare()) return fail(__LINE__);
    ++ext.joints.size;
    if(!prepare()) return fail(__LINE__);
    auto run=[&](PxU32 status)
    {
        if(!pass.begin() || !spheres.record(pass.cmd,stream)) return false;
        pass.record(pass.cmd);
        if(!status && !pass.recordIteration(pass.cmd,b.iterations.front())) return false;
        if(!pass.finish() || *static_cast<PxU32*>(ext.scratch.mapped)!=status) return false;
        return true;
    };
    auto fault=[&]()
    {
        const auto* start=static_cast<const PxU8*>(ext.joints.mapped);
        std::vector<PxU8> before(start,start+ext.joints.size);
        return run(BadReport) && !std::memcmp(start,before.data(),before.size());
    };
    const auto saved=origin[0];
    origin[0].kind=77;
    if(!fault()) return fail(__LINE__);
    origin[0].kind=LinkContactOrigin::Provided;
    if(!fault()) return fail(__LINE__);
    origin[0]=saved;
    src[0].manager=0;
    if(!fault()) return fail(__LINE__);
    src[0].manager=pairs-1;
    if(useSdf)
    {
        ++origin[1].firstPoint;
        if(!fault()) return fail(__LINE__);
        --origin[1].firstPoint;
    }
    if(mesh)
    {
        headers[1].startContactIndex=0;
        if(!fault()) return fail(__LINE__);
        headers[1].startContactIndex=1;
    }
    // Re-read previous output as input without restoring route metadata.
    for(unsigned it=0;it<2;++it)
    {
        if(!run(0)) return fail(__LINE__);
        if(std::memcmp(src,expected.data(),nc*sizeof(*src)) ||
           std::memcmp(pts,expectedPoints.data(),points*sizeof(*pts))) return fail(__LINE__);
    }
    std::printf("Link report gather: %u spheres, %u mesh patches, %u SDF, %u supplied, exact twice\n",
                sphere,fromMesh,fromSdf,provided);
    return true;
}
