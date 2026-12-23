// SPDX-License-Identifier: Apache-2.0
// Use the upstream stream writer, including its packed touch status update
// and contact counters, on the output of the pinned device patch reducers.
#pragma nv_diagnostic push
#pragma nv_diag_suppress 20054
__global__ __launch_bounds__(1024,1) void emitReference(const PatchReference* result,const unsigned* counts,
    const PxgShape* shapes,const PxsCachedTransform* transforms,const vk::SdfFrame* frames,
    PxsContactManagerOutput* outputs,const PxsMaterialData* materials,PxU8* points,PxU8* patches,
    PxU8* forces,PxgPatchAndContactCounters* counters,unsigned* flags)
{
    __shared__ Patch shared[MAX_MESH_MESH_PATCHES2];
    const unsigned i=blockIdx.x,n=gridDim.x,lane=threadIdx.x,k=counts[i];
    if(lane<k)
    {
        const auto& src=result[128*i+lane];
        auto& dst=shared[lane];
        dst.Normal=src.normal.getXYZ();
        dst.Deepest=src.normal.w;
        dst.PointCount=src.count;
        for(unsigned j=0;j<src.count;++j) dst.KeepPoints[j]=src.points[j];
    }
    __syncthreads();
    writePatchesAndContacts<32>(transforms[i],transforms[i],shapes[2*i],shapes[2*i+1],
        frames[i].flip!=0,i,outputs,materials,points,patches,counters,flags,flags+n,patches,points,forces,
        n*128*64,n*768*16,n*768*8,k,shared);
}
#pragma nv_diagnostic pop

static bool contactReference(FILE* file,const vk::SdfFrame* frames,unsigned n,
                             const PatchReference* deviceResult,const unsigned* deviceCounts)
{
    std::vector<PxsMaterialData> mats(materialSlots);
    for(unsigned i=0;i<materialSlots;++i)
    {
        const auto src=surfaceMaterial(i);
        auto& m=mats[i];
        m.dynamicFriction=src.dynamicFriction;
        m.staticFriction=src.staticFriction;
        m.restitution=src.restitution;
        m.damping=src.damping;
        m.flags=PxMaterialFlags(PxU16(src.flags));
        m.fricCombineMode=PxU8(src.frictionMode);
        m.restCombineMode=PxU8(src.restitutionMode);
        m.dampingCombineMode=PxU8(src.dampingMode);
    }
    std::vector<PxsContactManagerOutput> output(n);
    std::vector<PxgShape> shapes(2*n);
    std::vector<PxsCachedTransform> transforms(n);
    for(unsigned i=0;i<n;++i)
    {
        const auto& f=frames[i];
        shapes[i*2].materialIndex=PxU16(f.flip ? f.material1 : f.material0);
        shapes[i*2+1].materialIndex=PxU16(f.flip ? f.material0 : f.material1);
        transforms[i].transform=PxTransform(f.position,f.rotation);
        std::memcpy(&output[i].allflagsStart,&f.seed,4);
    }
    std::vector<PxU8> points(768*16*n),patches(128*64*n),forces(768*8*n);
    std::vector<unsigned> flags(2*n);
    PxgPatchAndContactCounters totals={};
    auto* counters=copy(&totals,1);
    auto* table=copy(mats.data(),materialSlots);
    auto* instances=copy(shapes.data(),2*n);
    auto* poses=copy(transforms.data(),n);
    auto* input=copy(frames,n);
    auto* status=copy(output.data(),n);
    auto* pts=copy(points.data(),unsigned(points.size()));
    auto* headers=copy(patches.data(),unsigned(patches.size()));
    auto* force=copy(forces.data(),unsigned(forces.size()));
    auto* changes=copy(flags.data(),2*n);
    emitReference<<<n,1024>>>(deviceResult,deviceCounts,instances,poses,input,status,table,pts,headers,
                              force,counters,changes);
    SDF_CUDA(cudaGetLastError());
    SDF_CUDA(cudaMemcpy(&totals,counters,sizeof(totals),cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaMemcpy(output.data(),status,n*sizeof(*status),cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaMemcpy(flags.data(),changes,n*8,cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaMemcpy(points.data(),pts,points.size(),cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaMemcpy(patches.data(),headers,patches.size(),cudaMemcpyDeviceToHost));
    bool ok=!totals.overflowError;
    unsigned pc=0,nc=0;
    for(unsigned i=0;ok && i<n;++i)
    {
        const auto& o=output[i];
        unsigned row[]={0,flags[i],flags[i+n],o.nbContacts};
        std::memcpy(row,&o.allflagsStart,4);
        ok=std::fwrite(row,sizeof(row),1,file)==1;
        if(!o.nbContacts) continue;
        const auto a=uintptr_t(o.contactPatches)-uintptr_t(headers);
        const auto b=uintptr_t(o.contactPoints)-uintptr_t(pts);
        const auto c=uintptr_t(o.contactForces)-uintptr_t(force);
        pc+=o.nbPatches;
        nc+=o.nbContacts;
        if(a>=totals.patchesBytes || a+64u*o.nbPatches>totals.patchesBytes ||
           b>=totals.contactsBytes || b+16u*o.nbContacts>totals.contactsBytes ||
           c>=totals.forceAndIndiceBytes || c+4u*o.nbContacts>totals.forceAndIndiceBytes) { ok=false; break; }
        // getContactMaterialProperties leaves materialIndex0/1 undefined
        // in this revision. Use the two original shape IDs for those fields.
        for(unsigned j=0;j<o.nbPatches;++j)
        {
            auto& patch=*reinterpret_cast<PxContactPatch*>(patches.data()+a+64*j);
            patch.materialIndex0=PxU16(frames[i].material0);
            patch.materialIndex1=PxU16(frames[i].material1);
        }
        ok=ok && std::fwrite(patches.data()+a,64,o.nbPatches,file)==o.nbPatches &&
                 std::fwrite(points.data()+b,16,o.nbContacts,file)==o.nbContacts;
    }
    SDF_CUDA(cudaFree(counters));
    SDF_CUDA(cudaFree(table));
    SDF_CUDA(cudaFree(instances));
    SDF_CUDA(cudaFree(poses));
    SDF_CUDA(cudaFree(input));
    SDF_CUDA(cudaFree(status));
    SDF_CUDA(cudaFree(pts));
    SDF_CUDA(cudaFree(headers));
    SDF_CUDA(cudaFree(force));
    SDF_CUDA(cudaFree(changes));
    std::printf("CUDA SDF reports: %u managers, %u patches, %u world points\n",n,pc,nc);
    return ok && 64*pc==totals.patchesBytes && 16*nc==totals.contactsBytes && 4*nc==totals.forceAndIndiceBytes;
}
