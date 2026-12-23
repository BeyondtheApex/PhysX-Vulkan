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
    DeviceBatch hist(pass);
    ArticulationInertia::ContactHistory history={hist.banks,nc,0,nc,nc,reports.forceCount,100+nc,.04f,.025f};
    if(!hist.banks.create(ctx,history.bytes(nc),true) ||
       !hist.joints.create(ctx,ext.joints.size+history.indexBytes(),true) ||
       !hist.scratch.create(ctx,ext.scratch.size+history.claimBytes(),true)) return fail(__LINE__);
    std::memcpy(hist.joints.mapped,ext.joints.mapped,size_t(ext.joints.size));
    std::memset(hist.banks.mapped,0,size_t(hist.banks.size));
    auto* m=reinterpret_cast<TgsManifold*>(static_cast<PxU8*>(hist.joints.mapped)+
        (reinterpret_cast<PxU8*>(src)-static_cast<PxU8*>(ext.joints.mapped)));
    auto* index=reinterpret_cast<PxU32*>(static_cast<PxU8*>(hist.joints.mapped)+ext.joints.size);
    auto* old=static_cast<TgsFrictionCache*>(hist.banks.mapped);
    for(PxU32 i=0;i<nc;++i)
    {
        index[i]=i;
        m[i].firstPrevious=i;
        m[i].previousCount=1;
        if(i!=2) m[i].flags&=~4u;
    }
    ArticulationInertia::ContactSetup automatic={hist.joints,nb,nc,points,cases.bounce,cases.bias};
    automatic.staticCount=nc;
    automatic.pointStride=step;
    automatic.reports=&reports;
    automatic.history=&history;
    setup.contacts=&automatic;
    auto bind=[&]() {
        return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,
                            hist.scratch,&gpu.queries,np,b.pathCells,&setup);
    };
    history.currentBase=nc-1;
    if(bind()) return fail(__LINE__);
    history.currentBase=nc;
    --hist.scratch.size;
    if(bind()) return fail(__LINE__);
    ++hist.scratch.size;
    --hist.banks.size;
    if(bind()) return fail(__LINE__);
    ++hist.banks.size;
    if(!bind()) return fail(__LINE__);
    auto simulate=[&](bool reject)
    {
        if(!pass.begin()) return false;
        pass.record(pass.cmd);
        if(!pass.recordIteration(pass.cmd,b.iterations.front()) || !pass.recordContactReports(pass.cmd)) return false;
        if(useSdf && !world.world.capture(pass.cmd)) return false;
        if(!pass.finish()) return false;
        const PxU32 status=*static_cast<PxU32*>(hist.scratch.mapped);
        if(status!=(reject?PxU32(BadReport):0u)) { std::fprintf(stderr,"Link history status %u\n",status); return false; }
        return true;
    };
    auto reject=[&]()
    {
        const auto* begin=static_cast<const PxU8*>(hist.banks.mapped);
        std::vector<PxU8> before(begin,begin+hist.banks.size);
        return simulate(true) && !std::memcmp(begin,before.data(),before.size());
    };
    index[0]=nc;
    if(!reject()) return fail(__LINE__);
    index[0]=0;
    m[2].writeback=force;
    if(!reject()) return fail(__LINE__);
    m[2].writeback=0;
    m[1].patchIndex=m[0].patchIndex;
    if(!reject()) return fail(__LINE__);
    m[1].patchIndex=101;
    old[0].count=3;
    if(!reject()) return fail(__LINE__);
    old[0].count=0;
    auto* hs=reinterpret_cast<const ContactPatch*>(static_cast<PxU8*>(hist.scratch.mapped)+head);
    auto* rows=reinterpret_cast<const ContactRow*>(hs+nc);
    auto* forces=reinterpret_cast<const float*>(old+2*nc);
    unsigned nonzero=0,friction=0,reused=0;
    for(unsigned it=0;it<3;++it)
    {
        // The next bank is independent. Make the first sphere stick in
        // frame two, then explicitly break it before frame three.
        if(it)
        {
            std::swap(history.previousBase,history.currentBase);
            old[history.previousBase].broken=it==2;
            if(!bind()) return fail(__LINE__);
        }
        if(!simulate(false)) return fail(__LINE__);
        const auto* current=old+history.currentBase;
        if(!current[0].count || (current[0].id0==255)!=(it==1)) return fail(__LINE__);
        for(unsigned i=0;i<nc;++i)
        {
            const auto& h=hs[i].data;
            const auto& entry=current[i];
            if(h.normalCount!=expected[i].count || entry.broken!=h.broken || entry.count!=h.frictionCount/2 ||
               entry.patchIndex!=expected[i].patchIndex || entry.writeback!=expected[i].writeback) return fail(__LINE__);
            for(unsigned j=0;j<h.normalCount;++j)
            {
                const float f=forces[entry.writeback+j];
                if(!std::isfinite(f) || f!=rows[h.firstRow+j].data.impulse) return fail(__LINE__);
                nonzero+=unsigned(f!=0);
            }
            const auto* report=forces+history.forceCount+13*entry.patchIndex;
            unsigned n;
            std::memcpy(&n,report+12,4);
            if(n!=entry.count) return fail(__LINE__);
            reused+=unsigned(n && entry.id0==255);
            for(unsigned j=0;j<n;++j)
            {
                const unsigned r=h.firstRow+h.normalCount+2*j;
                float x=rows[r].data.impulse,y=rows[r+1].data.impulse;
                const auto& a=h.tangent0;
                const auto& z=h.tangent1;
                const float f[]={std::fma(a.x,x,z.x*y),std::fma(a.y,x,z.y*y),std::fma(a.z,x,z.z*y)};
                if(std::memcmp(&entry.world[j],report+3*j,12)) return fail(__LINE__);
                for(unsigned k=0;k<3;++k)
                    if(!std::isfinite(report[6+3*j+k]) || f[k]!=report[6+3*j+k]) return fail(__LINE__);
                friction+=unsigned(x!=0 || y!=0);
            }
        }
        if(useSdf && std::memcmp(static_cast<const PxU8*>(world.world.output.mapped)+world.world.pass.forceOffset(),
                                 forces+sdfBase,sizeof(float)*world.points)) return fail(__LINE__);
    }
    std::printf("Link history: %u patches, 3 frames, %u nonzero, %u friction, %u retained, exact reports\n",
                nc,nonzero,friction,reused);
    if(!nonzero || !friction || !reused) return fail(__LINE__);
    std::printf("Link report gather: %u spheres, %u mesh patches, %u SDF, %u supplied, exact twice\n",
                sphere,fromMesh,fromSdf,provided);
    return true;
}
