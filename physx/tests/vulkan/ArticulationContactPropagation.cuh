// SPDX-License-Identifier: Apache-2.0
#pragma once

// Isolate a copy of one native SDK block so other solver traces keep
// their original unconstrained state. Build dependency masks independently
// of the Vulkan reader table. The SDK kernels perform all propagation.
struct ContactPropagation
{
    const regression::articulation::Batch& batch;
    const ContactCases& contacts;
    const PxU32 n,nl,width,rounds,words,nb;
    Array<PxgArticulationCoreDesc> core;
    Array<PxgArticulationBlockData> trees;
    Array<PxgArticulationBlockLinkData> links;
    Array<PxgArticulationBlockDofData> dofs;
    Array<PxgArticulationBitFieldData> paths,temp,up;
    Array<PxU32> held;
    Array<float> scales;
    Array<uint4> masks;
    Array<uint2> dirty;
    Array<Cm::UnAlignedSpatialVector> impulses;
    Array<ImpulseRange> spans;
    Array<float4> velocities,output;

    static void sync()
    {
        checkCuda(cudaGetLastError());
        checkCuda(cudaDeviceSynchronize());
    }
    ContactPropagation(const regression::articulation::Batch& b,const ContactCases& cases,
                       const PxgArticulationCoreDesc& src,const Cm::UnAlignedSpatialVector* initial):
        batch(b),contacts(cases),n(src.nbArticulations),nl(src.mMaxLinksPerArticulation),width(cases.groups),
        rounds(PxU32(cases.ends.size())),words((nl+63)/64),nb(PxU32(cases.bodies.size())),
        links(nl),dofs(src.mMaxDofsPerArticulation),paths(nl*words),temp(3*words),up(rounds*words),
        held(n*rounds),scales(n*rounds),masks(n*rounds*width),dirty(n*width),impulses(n*nl*width),
        spans(n),velocities(width*192),output(4*nl*n)
    {
        PxgArticulationCoreDesc& c=core[0];
        c=src;
        std::memcpy(trees.p,src.mArticulationBlocks,sizeof(*trees.p));
        std::memcpy(links.p,src.mArticulationLinkBlocks,nl*sizeof(*links.p));
        std::memcpy(dofs.p,src.mArticulationDofBlocks,c.mMaxDofsPerArticulation*sizeof(*dofs.p));
        c.mArticulationBlocks=trees.p;
        c.mArticulationLinkBlocks=links.p;
        c.mArticulationDofBlocks=dofs.p;
        c.nbSlabs=width;
        c.slabHasChanges=dirty.p;
        c.impulses=impulses.p;
        c.slabDirtyMasks=masks.p;
        c.mTempPathToRootBitFieldBlocks=temp.p;
        c.mTempSharedBitFieldBlocks=temp.p+words;
        c.mTempRootBitFieldBlocks=temp.p+2*words;
        c.mPathToRootsPerPartition=up.p;
        c.mPathToRootBitFieldBlocks=paths.p;
        c.mImpulseHoldingLink=held.p;
        c.mPartitionAverageScale=scales.p;
        const auto zero=Cm::UnAlignedSpatialVector::Zero();
        for(PxU32 a=0;a<n;++a)
        {
            const auto t=b.trees[a];
            spans[a]=cases.ranges[a];
            trees[0].mStateDirty[a]=0;
            storeSpatialVector(trees[0].mRootDeferredZ,zero,a);
            for(PxU32 i=0;i<t.dofs;++i) dofs[i].mDeferredQstZ[a]=0;
            for(PxU32 i=0;i<t.count;++i)
            {
                for(PxU32 j=i;;j=b.links[t.first+j].parent-t.first)
                {
                    paths[i*words+j/64].bitField[a]|=PxU64(1)<<(j%64);
                    if(!j) break;
                }
                const auto& dm=b.frames[t.first+i].deltaMotion;
                auto& l=links[i];
                storeSpatialVector(l.mMotionVelocity,initial[t.first+i],a);
                storeSpatialVector(l.mDeltaMotion,{xyz(dm.top),xyz(dm.bottom)},a);
                storeSpatialVector(l.mScratchImpulse,zero,a);
                storeSpatialVector(l.mSolverSpatialImpulse,zero,a);
                storeSpatialVector(l.mSolverSpatialDeltaVel,zero,a);
                storeSpatialVector(l.mConstraintForces,zero,a);
            }
        }
        for(PxU32 i=0;i<n*width;++i) dirty[i]=make_uint2(PX_MAX_U32,PX_MAX_U32);
        for(PxU32 i=0;i<n*width*rounds;++i) masks[i]=make_uint4(PX_MAX_U32,0,PX_MAX_U32,0);
        for(PxU32 i=0;i<cases.patches.size();++i)
        {
            const auto& p=cases.patches[i];
            if(!p.count) continue;
            auto add=[&](PxU32 id,PxU32 side)
            {
                if(id<nb) return;
                const PxU32 a=b.links[id-nb].tree,local=id-nb-b.trees[a].first;
                auto& mask=masks[i*n+a];
                const PxU32 dst=(p.slab*2+side)*96+a;
                if(!side) { mask.x=local; mask.y=dst; }
                else { mask.z=local; mask.w=dst; }
            };
            add(p.bodyA,0);
            add(p.bodyB,1);
        }
        artiComputeDependencies<<<1,32>>>(core.p,rounds);
        sync();
    }
    // The SDK stores the paths of partition r at r+1, even if the
    // owner will not consume those impulses until r+k. Check the raw
    // table before the isolated replay. Only redirect the read following
    // a gap. Never edit the kernel, the impulses, the scale or the LCA.
    bool checkPaths(bool isolate)
    {
        PxU32 gaps=0,changed=0;
        for(PxU32 a=0;a<n;++a)
        {
            PxU32 previous=PX_MAX_U32;
            for(PxU32 r=0;r<rounds;++r)
            {
                if(scales[r*n+a]==0) continue;
                if(previous!=PX_MAX_U32)
                {
                    if(r!=previous+1) ++gaps;
                    for(PxU32 w=0;w<words;++w)
                    {
                        PxU64 expected=0;
                        for(PxU32 s=0;s<width;++s)
                        {
                            const auto mask=masks[(previous*width+s)*n+a];
                            if(mask.x!=PX_MAX_U32) expected|=paths[mask.x*words+w].bitField[a];
                            if(mask.z!=PX_MAX_U32) expected|=paths[mask.z*words+w].bitField[a];
                        }
                        const auto source=up[(previous+1)*words+w].bitField[a];
                        auto& next=up[r*words+w].bitField[a];
                        if(source!=expected || (r>previous+1 && next!=0)) return false;
                        if(next!=expected)
                        {
                            ++changed;
                            if(isolate) next=source;
                        }
                    }
                }
                previous=r;
            }
        }
        if(isolate)
        {
            // Independently let the SDK compute each tree's dependency
            // stream with empty partitions omitted. Only the ordering of
            // that tree's participating partitions can affect its LCA.
            Array<PxgArticulationCoreDesc> compact;
            Array<uint4> packed(n*rounds*width);
            Array<PxU32> common(n*rounds);
            Array<float> weight(n*rounds);
            Array<PxgArticulationBitFieldData> table(rounds*words);
            auto& d=compact[0];
            d=core[0];
            d.slabDirtyMasks=packed.p;
            d.mImpulseHoldingLink=common.p;
            d.mPartitionAverageScale=weight.p;
            d.mPathToRootsPerPartition=table.p;
            for(PxU32 i=0;i<n*rounds*width;++i) packed[i]=make_uint4(PX_MAX_U32,0,PX_MAX_U32,0);
            for(PxU32 a=0;a<n;++a)
            {
                PxU32 next=0;
                for(PxU32 r=0;r<rounds;++r)
                {
                    if(scales[r*n+a]==0) continue;
                    for(PxU32 s=0;s<width;++s) packed[(next*width+s)*n+a]=masks[(r*width+s)*n+a];
                    ++next;
                }
            }
            artiComputeDependencies<<<1,32>>>(compact.p,rounds);
            sync();
            for(PxU32 a=0;a<n;++a)
            {
                PxU32 next=0;
                for(PxU32 r=0;r<rounds;++r)
                {
                    if(scales[r*n+a]==0) continue;
                    if(common[next*n+a]!=held[r*n+a] || weight[next*n+a]!=scales[r*n+a]) return false;
                    for(PxU32 w=0;w<words;++w)
                        if(table[next*words+w].bitField[a]!=up[r*words+w].bitField[a]) return false;
                    ++next;
                }
            }
            std::printf("CUDA coupled contacts: %u sparse returns, %u path words redirected, compact SDK table matched\n",gaps,changed);
        }
        return true;
    }
    void begin(ContactBlock* data)
    {
        for(PxU32 a=0;a<n;++a)
        {
            trees[0].mLinkWithDeferredImpulse[a]=0;
            storeSpatialVector(trees[0].mCommonLinkDeltaVelocity,Cm::UnAlignedSpatialVector::Zero(),a);
        }
        for(PxU32 i=0;i<contacts.patches.size();++i)
        {
            const auto& p=contacts.patches[i];
            auto& d=data[i/32];
            auto read=[&](PxU32 id,Cm::UnAlignedSpatialVector& dst)
            {
                if(id<nb) return;
                const PxU32 a=batch.links[id-nb].tree;
                dst=loadSpatialVector(links[id-nb-batch.trees[a].first].mMotionVelocity,a);
            };
            read(p.bodyA,d.v0[i%32]);
            read(p.bodyB,d.v1[i%32]);
        }
    }
    bool advance(PxU32 round,ContactBlock* data,const ContactSample* samples,PxgSolverCoreDesc* solver,
                 const PxgSolverSharedDesc<IterativeSolveData>* pgs,const PxgSolverSharedDesc<IterativeSolveDataTGS>* tgs)
    {
        sync();
        for(PxU32 i=round*width;i<contacts.ends[round];++i)
        {
            const auto& p=contacts.patches[i];
            if(!p.count) continue;
            const auto& result=samples[i];
            auto emit=[&](PxU32 id,PxU32 side,Spatial impulse,PxU32 count)
            {
                if(id<nb) return true;
                const PxU32 a=batch.links[id-nb].tree,local=id-nb-batch.trees[a].first;
                auto& pair=dirty[p.slab*n+a];
                auto& slot=side?pair.y:pair.x;
                if(slot!=PX_MAX_U32) return false;
                slot=local;
                spans[a].references=count;
                impulses[(p.slab*nl+local)*n+a]=Cm::UnAlignedSpatialVector{xyz(impulse.top),xyz(impulse.bottom)};
                trees[0].mStateDirty[a]=PxgArtiStateDirtyFlag::eHAS_IMPULSES|PxgArtiStateDirtyFlag::eVEL_DIRTY;
                return true;
            };
            if(!emit(p.bodyA,0,result.result.impulse0,result.ref0) ||
               !emit(p.bodyB,1,result.result.impulse1,result.ref1)) return false;
        }
        if(++round==rounds)
        {
            reduceSlabs<<<1,32>>>(core.p,spans.p);
            sync();
            solver->outArtiVelocity=output.p;
            artiOutputVelocity<<<1,dim3(32,4)>>>(core.p,solver,batch.tgs);
            sync();
            for(PxU32 i=0;i<n*width;++i)
                if(dirty[i].x!=PX_MAX_U32 || dirty[i].y!=PX_MAX_U32) return false;
            return true;
        }
        if(batch.tgs) artiPropagateImpulses2TGS<<<1,32>>>(core.p,solver,tgs,round);
        else artiPropagateImpulses2PGS<<<1,32>>>(core.p,solver,pgs,round);
        checkCuda(cudaGetLastError());
        if(batch.tgs) artiPropagateVelocityTGS<<<dim3(1,width),32>>>(core.p,round,velocities.p);
        else artiPropagateVelocity<<<dim3(1,width),32>>>(core.p,round,velocities.p);
        sync();
        for(PxU32 i=round*width;i<contacts.ends[round];++i)
        {
            const auto& p=contacts.patches[i];
            if(!p.count) continue;
            auto& d=data[i/32];
            auto read=[&](PxU32 id,PxU32 side,Cm::UnAlignedSpatialVector& dst)
            {
                if(id<nb) return;
                const PxU32 a=batch.links[id-nb].tree,at=(p.slab*2+side)*96+a;
                const auto x=velocities[at],y=velocities[at+32];
                dst=Cm::UnAlignedSpatialVector(batch.tgs?PxVec3(x.w,y.x,y.y):PxVec3(y.x,y.y,y.z),PxVec3(x.x,x.y,x.z));
            };
            read(p.bodyA,0,d.v0[i%32]);
            read(p.bodyB,1,d.v1[i%32]);
        }
        return true;
    }
    bool write(FILE* file)
    {
        std::vector<Vec> planes;
        for(PxU32 k=0;k<(batch.tgs?4u:2u);++k)
            for(PxU32 a=0;a<n;++a)
                for(PxU32 i=0;i<batch.trees[a].count;++i)
                {
                    const auto v=output[(k*n+a)*nl+i];
                    planes.push_back({v.x,v.y,v.z,v.w});
                }
        return writeArray(file,planes);
    }
};
