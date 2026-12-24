// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <PxIsosurfaceExtraction.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanIsosurface.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
namespace
{
#include "ParticleUtilityClient.h"
constexpr PxU32 maxVerts=4096,maxTris=8192;
constexpr float spacing=.125f;
#ifdef TEST_SPARSE
constexpr auto label="SparseIsosurface";
constexpr PxU32 standalone=9;
#else
constexpr auto label="Isosurface";
constexpr PxU32 standalone=8;
const PxBounds3 bounds(PxVec3(-2.f),PxVec3(2.f));
#endif

PxU32 topologyErrors=0;
struct Surface
{
#ifdef TEST_CUDA
    PxIsosurfaceExtractor* iso=nullptr;
    PxVec4* v=nullptr;
    PxVec4* n=nullptr;
    PxU32* ids=nullptr;
#else
    PxVulkanIsosurfaceExtractor* iso=nullptr;
#endif
    Context& ctx;
    explicit Surface(Context& context):ctx(context) {}
    ~Surface()
    {
        if(iso) iso->release();
#ifdef TEST_CUDA
        using C=Ext::PxCudaHelpersExt;
        if(v) C::freePinnedHostBuffer(ctx,v);
        if(n) C::freePinnedHostBuffer(ctx,n);
        if(ids) C::freePinnedHostBuffer(ctx,ids);
#endif
    }
    bool init(const PxIsosurfaceParams& params,[[maybe_unused]] bool fullGrid=false)
    {
#ifdef TEST_SPARSE
        PxSparseGridParams grid;
        if(!fullGrid)
        {
            grid.maxNumSubgrids=128;
            grid.subgridSizeX=grid.subgridSizeY=grid.subgridSizeZ=8;
        }
        grid.gridSpacing=spacing;
#ifdef TEST_CUDA
        iso=PxGetPhysicsGpu()->createSparseGridIsosurfaceExtractor(&ctx,grid,params,count+1,maxVerts,maxTris);
#else
        iso=PxCreateVulkanSparseGridIsosurfaceExtractor(ctx,grid,params,count+1,maxVerts,maxTris);
#endif
#else
#ifdef TEST_CUDA
        iso=PxGetPhysicsGpu()->createDenseGridIsosurfaceExtractor(&ctx,bounds,spacing,params,count+1,maxVerts,maxTris);
#else
        iso=PxCreateVulkanDenseGridIsosurfaceExtractor(ctx,bounds,spacing,params,count+1,maxVerts,maxTris);
#endif
#endif
#ifdef TEST_CUDA
        using C=Ext::PxCudaHelpersExt;
        v=C::allocPinnedHostBuffer<PxVec4>(ctx,maxVerts);
        n=C::allocPinnedHostBuffer<PxVec4>(ctx,maxVerts);
        ids=C::allocPinnedHostBuffer<PxU32>(ctx,3*maxTris);
        if(!iso || !v || !n || !ids) return false;
        iso->setResultBufferHost(v,ids,n);
#else
        if(!iso || !iso->setResultBufferHost()) return false;
#endif
        return iso->getMaxTriangles()==maxTris && iso->getMaxVertices()==maxVerts &&
               iso->getMaxParticles()==count+1 && iso->isEnabled();
    }
    bool compare(Trace& trace,PxU32 mode)
    {
#ifndef TEST_CUDA
        if(iso->getStatus()!=0) return false;
        const auto* v=iso->getVerticesHost();
        const auto* n=iso->getNormalsHost();
        const auto* ids=iso->getIndicesHost();
#endif
        const PxU32 nv=iso->getNumVertices(),nt=iso->getNumTriangles();
        const PxU32 header[]={mode,nv,nt};
        if(nv>maxVerts || nt>maxTris || (mode!=6 && (!nv || !nt))) return false;
        for(PxU32 i=0;i<3*nt;++i) if(ids[i]>=nv) return false;
#ifdef TEST_CUDA
        if(std::fwrite(header,sizeof(header),1,trace.file)!=1 || std::fwrite(ids,12,nt,trace.file)!=nt) return false;
#else
        PxU32 expected[3];
        if(std::fread(expected,sizeof(expected),1,trace.file)!=1 || expected[0]!=header[0] ||
           expected[1]>maxVerts || expected[2]>maxTris) return false;
        std::vector<PxU32> triangles(3*expected[2]);
        if(expected[2] && std::fread(triangles.data(),12,expected[2],trace.file)!=expected[2]) return false;
        if(nv!=expected[1] || nt!=expected[2])
        {
            std::printf("Mesh %u count mismatch CUDA %u vertices %u triangles Vulkan %u vertices %u triangles\n",
                        mode,expected[1],expected[2],nv,nt);
            ++topologyErrors;
            // Continue independent meshes after a failed comparison. The
            // process fails even if every subsequent comparison succeeds.
            std::vector<PxVec4> skipped(2*expected[1]);
            return skipped.empty() || std::fread(skipped.data(),16,skipped.size(),trace.file)==skipped.size();
        }
        for(PxU32 i=0;i<3*nt;++i)
            if(ids[i]!=triangles[i])
            {
                std::printf("Mesh %u corner %u CUDA %u Vulkan %u\n",mode,i,triangles[i],ids[i]);
                ++topologyErrors;
                break;
            }
#endif
        for(PxU32 i=0;i<nv;i+=count)
        {
            const PxU32 batch=PxMin(nv-i,count);
            if(!trace.compare(v+i,batch) || !trace.compare(n+i,batch)) return false;
        }
        std::printf("Mesh %u vertices %u triangles %u cumulative outliers %u peak %.9g\n",
                    mode,nv,nt,trace.errors,trace.peak);
        return true;
    }
};

#ifdef TEST_SPARSE_CAPACITY
// Exercise all 512 default 32^3 blocks. Each center is a block corner,
// requiring eight distinct neighbors. The middle frames shrink and grow
// the indirect dispatch through the 65535-workgroup boundary.
bool capacity(PxPhysics& physics,Context& ctx,Trace& trace)
{
    Surface surface(ctx);
    PxIsosurfaceParams params;
    params.particleCenterToIsosurfaceDistance=.5f*spacing;
    params.numMeshSmoothingPasses=params.numMeshNormalSmoothingPasses=0;
    if(!surface.init(params,true)) return false;
    auto* iso=surface.iso;
#ifdef TEST_CUDA
    auto* buffer=physics.createParticleBuffer(count+1,&ctx);
    PxScopedCudaLock lock(ctx);
#else
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
    Commands commands{PxGetVulkanDevice(ctx)};
#endif
    auto run=[&]() {
        if(!buffer) return false;
#ifndef TEST_CUDA
        if(!commands.init()) return false;
        PxVulkanIsosurfaceInput input;
        input.positions=buffer->getVulkanViews().positionInvMass;
#endif
        const PxU32 sizes[]={64,1,63,64};
        Particles data={};
        for(PxU32 frame=0;frame<4;++frame)
        {
            const PxU32 n=sizes[frame];
            for(PxU32 i=0;i<n;++i)
            {
                const int j=int(frame==3?n-i-1:i);
                data.position[i]=PxVec4(8.f*(j%4-2),8.f*((j/4)%4-2),8.f*(j/16-2),1);
            }
            if(!transfer(ctx,*buffer,data,true)) return false;
#ifdef TEST_CUDA
            iso->extractIsosurface(buffer->getPositionInvMasses(),n,nullptr);
            if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
#else
            if(!commands.begin() || !iso->extractIsosurface(input,n,commands.cmd) || !commands.finish(ctx) ||
               iso->getStatus() || iso->getNumSubgridsInUse()!=8*n) return false;
#endif
            if(!surface.compare(trace,frame) || iso->getNumVertices()!=6*n || iso->getNumTriangles()!=8*n)
                return false;
        }
        return true;
    };
    const bool ok=run();
    if(buffer) buffer->release();
    return ok;
}
#endif

#if !defined(TEST_SPARSE) && (!defined(TEST_CUDA) || defined(TEST_CLIPPED_SPHERES))
// A sphere one cell from any combination of faces intersects the box.
// Enumerate crossings on the finite lattice, including tangent edges on
// the high faces. Every unpaired mesh edge must lie on a clipping plane.
bool clippedSphere(const PxVec3& center,float radius,const PxVec4* v,const PxU32* ids,PxU32 nv,PxU32 nt)
{
    std::vector<PxVec3> expected;
    for(int z=-2;z<=2;++z) for(int y=-2;y<=2;++y) for(int x=-2;x<=2;++x)
    {
        const PxVec3 a=center+spacing*PxVec3(float(x),float(y),float(z));
        if(!bounds.contains(a)) continue;
        for(PxU32 axis=0;axis<3;++axis)
        {
            PxVec3 b=a;
            b[axis]+=spacing;
            if(!bounds.contains(b)) continue;
            const float p=(a-center).magnitude(),q=(b-center).magnitude();
            if((p<radius)!=(q<radius))
                expected.push_back(a+((radius-p)/(q-p))*(b-a));
        }
    }
    if(nv!=expected.size() || !nt || nt>maxTris) return false;
    for(PxU32 i=0;i<nv;++i)
        if(!v[i].isFinite() || v[i].w!=0 || (expected[i]-v[i].getXYZ()).magnitude()>1e-6f) return false;
    std::vector<PxU8> edges(nv*nv,0);
    for(PxU32 i=0;i<nt;++i)
    {
        const PxU32 a=ids[3*i],b=ids[3*i+1],c=ids[3*i+2];
        if(a>=nv || b>=nv || c>=nv || edges[a*nv+b]++ || edges[b*nv+c]++ || edges[c*nv+a]++) return false;
        const PxVec3 normal=(v[b]-v[a]).getXYZ().cross((v[c]-v[a]).getXYZ());
        if(!(normal.dot(v[a].getXYZ()-center)>0)) return false;
    }
    PxU32 unique=0;
    for(PxU32 i=0;i<nv;++i) for(PxU32 j=i+1;j<nv;++j)
    {
        const bool forward=edges[i*nv+j]!=0,back=edges[j*nv+i]!=0;
        if(forward || back) ++unique;
        if(forward==back) continue;
        bool clipped=false;
        for(PxU32 d=0;d<3;++d)
            if(v[i][d]==v[j][d] && (v[i][d]==bounds.minimum[d] || v[i][d]==bounds.maximum[d])) clipped=true;
        if(!clipped) return false;
    }
    // At a corner the center is sqrt(3) cells from the corner itself.
    // The 1.6-cell sphere cuts off a second, disconnected triangular cap.
    const PxU32 patches=(center.x && center.y && center.z)?2u:1u;
    return nv+nt==unique+patches;
}
#endif

[[maybe_unused]] bool cloud(PxPhysics& physics,Context& ctx,Trace& trace)
{
    Surface surface(ctx);
    PxIsosurfaceParams params;
    if(!surface.init(params)) return false;
    auto* iso=surface.iso;
#ifndef TEST_CUDA
    const VkBuffer info=iso->getResultInfoDevice();
    if(!info) return false;
#endif
    PxU32 indices[count];
    PxVec4 axes[3][count+1];
    for(PxU32 i=0;i<count;++i) indices[i]=(i*31+13)%count;
    for(PxU32 i=0;i<count+1;++i)
    {
        axes[0][i]=PxVec4(.8f,.6f,0,.75f);
        axes[1][i]=PxVec4(-.6f,.8f,0,1.25f);
        axes[2][i]=PxVec4(0,0,1,.9f);
    }
#ifdef TEST_CUDA
    auto* buffer=physics.createParticleBuffer(count+1,&ctx);
    PxScopedCudaLock lock(ctx);
    using C=Ext::PxCudaHelpersExt;
    auto* active=C::allocDeviceBuffer<PxU32>(ctx,count);
    auto* vectors=C::allocDeviceBuffer<PxVec4>(ctx,3*(count+1));
    if(active) C::copyHToD(ctx,active,indices,count);
    if(vectors) C::copyHToD(ctx,vectors,axes[0],3*(count+1));
#else
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
    Commands commands{PxGetVulkanDevice(ctx)};
    RegressionAllocation active,vectors[3];
#endif
    auto run=[&]() {
        if(!buffer) return false;
#ifdef TEST_CUDA
        if(!active || !vectors) return false;
#else
        if(!commands.init() || !active.init(commands.gpu,sizeof(indices),true)) return false;
        std::memcpy(active.mapped,indices,sizeof(indices));
        for(PxU32 i=0;i<3;++i)
        {
            if(!vectors[i].init(commands.gpu,sizeof(axes[i]),true)) return false;
            std::memcpy(vectors[i].mapped,axes[i],sizeof(axes[i]));
        }
        const auto views=buffer->getVulkanViews();
#endif
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(.17f*(int(i%16)-8),.17f*(int((i/16)%8)-4),.12f*(int(i/128)-4),1);
            data.phase[i]=i%3?PxParticlePhaseFlag::eParticlePhaseFluid:0;
            data.velocity[i]=PxVec4(PxZero);
        }
        data.position[0]=PxVec4(0,0,0,1);
        if(!transfer(ctx,*buffer,data,true)) return false;
#if defined(TEST_SPARSE) && !defined(TEST_CUDA)
        std::vector<PxVec4> indexedVertices,indexedNormals;
        std::vector<PxU32> indexedTriangles;
#endif
        for(PxU32 test=0;test<standalone;++test)
        {
            const PxU32 mode=test==8?14:test;
#if defined(TEST_SPARSE) && defined(TEST_UNUSED_PREFIX)
            // Preserve every active row and its ID. Duplicate the selected
            // rows outside [0,n) into vacant, unselected prefix locations.
            // The set of prefix particles then matches the selected cloud.
            if(mode==4)
            {
                Particles prefix=data;
                bool used[129]={};
                for(PxU32 i=0;i<129;++i) if(indices[i]<129) used[indices[i]]=true;
                PxU32 next=0,copied=0;
                for(PxU32 i=0;i<129;++i)
                {
                    if(indices[i]<129) continue;
                    while(next<129 && used[next]) ++next;
                    if(next>=129) return false;
                    prefix.position[next]=data.position[indices[i]];
                    prefix.phase[next]=data.phase[indices[i]];
                    ++next;
                    ++copied;
                }
                std::printf("Duplicated %u rows into inactive prefix slots\n",copied);
                if(!transfer(ctx,*buffer,prefix,true)) return false;
            }
            if(mode==5 && !transfer(ctx,*buffer,data,true)) return false;
#endif
            const bool axesEnabled=mode==4 || mode==14;
            if(mode==14)
            {
                // Same active cloud as mode 4, now packed. CUDA builds
                // the sparse directory before applying activeIndices.
                Particles packed=data;
                for(PxU32 i=0;i<129;++i)
                {
                    packed.position[i]=data.position[indices[i]];
                    packed.phase[i]=data.phase[indices[i]];
                }
                if(!transfer(ctx,*buffer,packed,true)) return false;
            }
            params=PxIsosurfaceParams();
            params.numMeshSmoothingPasses=mode==5?3u:(mode==7?4u:0u);
            params.numMeshNormalSmoothingPasses=mode==5?1u:(mode==7?4u:0u);
            if(mode==2) params.addGridFilteringPass(PxIsosurfaceGridFilteringType::eSMOOTH);
            if(mode==3)
            {
                params.addGridFilteringPass(PxIsosurfaceGridFilteringType::eGROW);
                params.addGridFilteringPass(PxIsosurfaceGridFilteringType::eSHRINK);
            }
            iso->setIsosurfaceParams(params);
            const PxU32 n=mode==0?1:(axesEnabled?129:count);
            const bool phase=mode==1 || axesEnabled || mode==6;
            const PxU32 mask=mode==6?0:PxU32(PxParticlePhaseFlag::eParticlePhaseFluid);
#ifdef TEST_CUDA
            iso->extractIsosurface(buffer->getPositionInvMasses(),n,nullptr,phase?buffer->getPhases():nullptr,
                mask,mode==4?active:nullptr,axesEnabled?vectors:nullptr,axesEnabled?vectors+count+1:nullptr,
                axesEnabled?vectors+2*(count+1):nullptr,1.125f);
            if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
#else
            PxVulkanIsosurfaceInput input;
            input.positions=views.positionInvMass;
            if(phase) input.phases=views.phase;
            input.validPhaseMask=mask;
            if(mode==4) input.activeIndices=active.buffer;
            if(axesEnabled)
                for(PxU32 j=0;j<3;++j) input.anisotropy[j]=vectors[j].buffer;
            input.anisotropyFactor=1.125f;
            if(!commands.begin() || !iso->extractIsosurface(input,n,commands.cmd) || !commands.finish(ctx)) return false;
#ifdef TEST_SPARSE
            if(axesEnabled)
            {
                if(iso->getStatus()) return false;
                const PxU32 nv=iso->getNumVertices(),nt=iso->getNumTriangles();
                if(!nv || !nt || nv>maxVerts || nt>maxTris) return false;
                if(mode==4)
                {
                    indexedVertices.assign(iso->getVerticesHost(),iso->getVerticesHost()+nv);
                    indexedNormals.assign(iso->getNormalsHost(),iso->getNormalsHost()+nv);
                    indexedTriangles.assign(iso->getIndicesHost(),iso->getIndicesHost()+3*nt);
                }
                else if(indexedVertices.size()!=nv || indexedTriangles.size()!=3*nt ||
                        std::memcmp(indexedVertices.data(),iso->getVerticesHost(),16*nv) ||
                        std::memcmp(indexedNormals.data(),iso->getNormalsHost(),16*nv) ||
                        std::memcmp(indexedTriangles.data(),iso->getIndicesHost(),12*nt)) return false;
            }
#endif
#endif
            if(!surface.compare(trace,mode)) return false;
        }
        // Dense CUDA counts at (nx-1)*(ny-1)*(nz-1)-1, despite using
        // nx*ny strides. Probe a sphere in the omitted high-z region.
        data.position[0].z=1.75f;
        if(!transfer(ctx,*buffer,data,true)) return false;
        params.numMeshSmoothingPasses=params.numMeshNormalSmoothingPasses=0;
        iso->setIsosurfaceParams(params);
#ifdef TEST_CUDA
        iso->extractIsosurface(buffer->getPositionInvMasses(),1,nullptr);
        if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
        std::printf("%s high-z diagnostic CUDA %u vertices %u triangles\n",label,iso->getNumVertices(),iso->getNumTriangles());
#else
        PxVulkanIsosurfaceInput input;
        input.positions=views.positionInvMass;
        RegressionAllocation mirror;
        if(!mirror.init(commands.gpu,16,true)) return false;
        auto sphere=[&]() {
            if(!commands.begin() || !iso->extractIsosurface(input,1,commands.cmd) ||
               info!=iso->getResultInfoDevice()) return false;
            // Reuse the original handle in a downstream command, including
            // across work arena growth, overflow and output rebinding.
            const VkBufferCopy region={0,0,16};
            vkCmdCopyBuffer(commands.cmd,info,mirror.buffer,1,&region);
            if(!commands.finish(ctx)) return false;
            const PxU32 expected[]={iso->getStatus(),iso->getNumVertices(),
                                    iso->getNumTriangles(),iso->getNumSubgridsInUse()};
            return !std::memcmp(expected,mirror.mapped,sizeof(expected));
        };
        if(!sphere() || iso->getStatus() || iso->getNumVertices()!=54 || iso->getNumTriangles()!=104) return false;
        std::printf("%s high-z diagnostic Vulkan %u vertices %u triangles\n",label,iso->getNumVertices(),iso->getNumTriangles());
        if(!iso->setMaxVerticesAndTriangles(2*maxVerts,2*maxTris) || !sphere() || iso->getStatus() ||
           !iso->setMaxVerticesAndTriangles(maxVerts,maxTris)) return false;
        PxVulkanIsosurfaceInput invalid=input;
        invalid.positions=info;
        if(!commands.begin() || iso->extractIsosurface(invalid,1,commands.cmd) ||
           !commands.finish(ctx) || !sphere() || iso->getStatus()) return false;
        std::printf("%s stable device metadata after growth and input alias rejection\n",label);
#ifdef TEST_SPARSE
        PxSparseGridParams original;
        if(!iso->getSparseGridParams(original) || iso->getNumSubgridsInUse()!=8) return false;
        PxSparseGridParams grid=original;
        grid.maxNumSubgrids=1;
        if(!iso->setSparseGridParams(grid) || !sphere() || iso->getStatus()!=iso->eGRID_OVERFLOW) return false;
        grid.subgridSizeX=7;
        if(iso->setSparseGridParams(grid) || !iso->setSparseGridParams(original) ||
           !sphere() || iso->getStatus() || iso->getNumVertices()!=54 || iso->getNumTriangles()!=104) return false;
#endif
        std::vector<PxVec4> expected(iso->getVerticesHost(),iso->getVerticesHost()+54);
        if(!iso->setMaxVerticesAndTriangles(53,103) || !sphere() ||
           iso->getStatus()!=(iso->eVERTEX_OVERFLOW|iso->eTRIANGLE_OVERFLOW) ||
           iso->getNumVertices()!=54 || iso->getNumTriangles()!=104) return false;
        RegressionAllocation v,t,n;
        if(!v.init(commands.gpu,16*54,true) || !n.init(commands.gpu,16*54,true) ||
           !t.init(commands.gpu,12*104,true) || iso->setResultBufferDevice(v.buffer,t.buffer,v.buffer,54,104) ||
           iso->setResultBufferDevice(v.buffer,t.buffer,info,54,104) ||
           !iso->setResultBufferDevice(v.buffer,t.buffer,n.buffer,54,104) ||
           !iso->setMaxVerticesAndTriangles(54,104) || iso->setMaxVerticesAndTriangles(55,104) ||
           !sphere() || iso->getStatus() || std::memcmp(v.mapped,expected.data(),16*54)) return false;
        auto* faces=static_cast<const PxU32*>(t.mapped);
        for(PxU32 i=0;i<104;++i)
        {
            const PxU32 a=faces[3*i],b=faces[3*i+1],c=faces[3*i+2];
            if(a>=54 || b>=54 || c>=54) return false;
            const PxVec3 normal=(expected[b]-expected[a]).getXYZ().cross((expected[c]-expected[a]).getXYZ());
            if(normal.dot((expected[a]-data.position[0]).getXYZ())<=0.f) return false;
        }
        if(!iso->setResultBufferHost() || !iso->setMaxVerticesAndTriangles(maxVerts,maxTris)) return false;
        static_cast<PxU32*>(active.mapped)[0]=count+1;
        input.activeIndices=active.buffer;
        if(!sphere() || iso->getStatus()!=iso->eINVALID_INPUT) return false;
        input.activeIndices=VK_NULL_HANDLE;
        if(!sphere() || iso->getStatus() || iso->getNumVertices()!=54 || iso->getNumTriangles()!=104) return false;
        if(!commands.begin() || !iso->extractIsosurface({},0,commands.cmd) || !commands.finish(ctx) ||
           iso->getStatus() || iso->getNumVertices() || iso->getNumTriangles()) return false;
#ifdef TEST_SPARSE
        if(iso->getNumSubgridsInUse()) return false;
        grid=original;
        grid.maxNumSubgrids=57;
        grid.subgridSizeX=2;
        grid.subgridSizeY=6;
        grid.haloSize=0;
        data.position[0].x=1.5f*spacing;
        if(!iso->setSparseGridParams(grid) || !transfer(ctx,*buffer,data,true) || !sphere() || iso->getStatus())
            return false;
        // Count lattice edge crossings independently. For a triangulated
        // closed sphere, Euler's formula also gives F = 2V - 4.
        PxU32 crossings=0;
        const float r=params.particleCenterToIsosurfaceDistance;
        for(int x=-4;x<=4;++x) for(int y=-4;y<=4;++y) for(int z=-4;z<=4;++z)
        {
            const PxVec3 start=spacing*PxVec3(float(x)-1.5f,float(y),float(z));
            for(PxU32 j=0;j<3;++j)
            {
                PxVec3 end=start;
                end[j]+=spacing;
                if((start.magnitudeSquared()<r*r)!=(end.magnitudeSquared()<r*r)) ++crossings;
            }
        }
        if(iso->getNumVertices()!=crossings || iso->getNumTriangles()!=2*crossings-4) return false;
        std::printf("Sparse non-cubic subgrids %u sphere vertices %u triangles %u\n",
                    iso->getNumSubgridsInUse(),crossings,2*crossings-4);
        data.position[0].x=512.f*spacing*grid.subgridSizeX;
        if(!transfer(ctx,*buffer,data,true) || !sphere() || iso->getStatus()!=iso->eGRID_OVERFLOW) return false;
        if(!iso->setSparseGridParams(original)) return false;
#endif
#endif
#if !defined(TEST_SPARSE) && (!defined(TEST_CUDA) || defined(TEST_CLIPPED_SPHERES))
        PxU32 failures=0;
        for(int z=-1;z<=1;++z) for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x)
        {
            if(!x && !y && !z) continue;
            const PxVec3 center=(2.f-spacing)*PxVec3(float(x),float(y),float(z));
            data.position[0]=PxVec4(center,1);
            if(!transfer(ctx,*buffer,data,true)) return false;
#ifdef TEST_CUDA
            iso->extractIsosurface(buffer->getPositionInvMasses(),1,nullptr);
            if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
            const auto* vertices=surface.v;
            const auto* indicesOut=surface.ids;
#else
            if(!sphere() || iso->getStatus()) return false;
            const auto* vertices=iso->getVerticesHost();
            const auto* indicesOut=iso->getIndicesHost();
#endif
            const PxU32 nv=iso->getNumVertices(),nt=iso->getNumTriangles();
            if(!clippedSphere(center,params.particleCenterToIsosurfaceDistance,vertices,indicesOut,nv,nt))
            {
                ++failures;
                std::printf("Clipping mismatch %d %d %d vertices %u triangles %u\n",x,y,z,nv,nt);
            }
        }
        std::printf("Dense clipped spheres %u/26 valid\n",26-failures);
#ifndef TEST_CUDA
        if(failures) return false;
#endif
#endif
#ifndef TEST_CUDA
        // An isolated half-cell sphere crosses just the six axial edges.
        // Vertex smoothing changes the radius of the resulting octahedron.
        // Each vertex stays on its own axis and its normal remains axial,
        // including when the center is far from the coordinate origin.
        params=PxIsosurfaceParams();
        params.particleCenterToIsosurfaceDistance=.5f*spacing;
        const float offsets[]={0.f,.5f,.75f,1.25f,1.375f,-1.375f,-1.125f
#ifdef TEST_SPARSE
            ,12.5f,80.5f,-240.5f,300.5f
#endif
        };
        float peak=0;
        for(float offset:offsets)
        {
            const PxVec3 center(offset,-offset,offset);
            data.position[0]=PxVec4(center,1);
            if(!transfer(ctx,*buffer,data,true)) return false;
            float previous[6]={};
            for(PxU32 pass=0;pass<=4;++pass)
            {
                params.numMeshSmoothingPasses=pass;
                params.numMeshNormalSmoothingPasses=1;
                if(!iso->setIsosurfaceParams(params) || !sphere() || iso->getStatus() ||
                   iso->getNumVertices()!=6 || iso->getNumTriangles()!=8) return false;
                PxU32 seen=0;
                for(PxU32 i=0;i<6;++i)
                {
                    const auto point=iso->getVerticesHost()[i];
                    const auto normal=iso->getNormalsHost()[i];
                    if(!point.isFinite() || !normal.isFinite() || point.w!=0.f || normal.w!=0.f) return false;
                    const auto d=point.getXYZ()-center;
                    PxU32 axis=PxAbs(d.x)>PxAbs(d.y)?0:1;
                    if(PxAbs(d.z)>PxAbs(d[axis])) axis=2;
                    const PxU32 key=2*axis+PxU32(d[axis]>0);
                    if(seen&(1u<<key)) return false;
                    seen|=1u<<key;
                    const float radius=PxAbs(d[axis]);
                    if(radius<=0.f || (pass && ((pass&1)?radius>=previous[key]:radius<=previous[key]))) return false;
                    previous[key]=radius;
                    for(PxU32 j=0;j<3;++j)
                    {
                        if(j!=axis && d[j]!=0.f) return false;
                        const float target=j==axis?(d[axis]>0?1.f:-1.f):0.f;
                        peak=PxMax(peak,PxAbs(normal[j]-target));
                    }
                }
            }
        }
        std::printf("%s translated octahedra normal peak %.9g\n",label,peak);
        if(peak>1e-6f) return false;
#endif
        return true;
    };
    const bool ok=run();
    if(buffer) buffer->release();
#ifdef TEST_CUDA
    if(active) C::freeDeviceBuffer(ctx,active);
    if(vectors) C::freeDeviceBuffer(ctx,vectors);
#endif
    return ok;
}

bool sceneTest(PxPhysics& physics,Context& ctx,PxCpuDispatcher& cpu,Trace& trace,bool tgs)
{
    PxIsosurfaceParams params;
    params.numMeshSmoothingPasses=params.numMeshNormalSmoothingPasses=0;
    Surface surface(ctx);
    if(!surface.init(params)) return false;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-8,0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=physics.createScene(desc);
    auto* system=physics.createPBDParticleSystem(ctx);
    auto* buffer=physics.createParticleBuffer(count,&ctx);
    PxIsosurfaceCallback callback;
#else
    auto* scene=PxCreateVulkanScene(physics,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(physics,ctx);
    auto* buffer=PxCreateVulkanParticleBuffer(physics,count+1,ctx);
#endif
    auto* material=physics.createPBDMaterial(.2f,.05f,0,.1f,.25f,.1f,.05f,0,0);
    auto run=[&]() {
        if(!scene || !system || !buffer || !material || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        const PxParticlePhaseFlags self=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        const PxU32 fluid=system->createPhase(material,self|PxParticlePhaseFlag::eParticlePhaseFluid);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(.11f*(int(i%16)-8),.11f*(int((i/16)%8)-4),.11f*(int(i/128)-4),1);
            data.velocity[i]=PxVec4(.5f,0,0,0);
            data.phase[i]=fluid;
        }
        if(!transfer(ctx,*buffer,data,true)) return false;
        buffer->setNbActiveParticles(count);
        buffer->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(buffer);
#ifdef TEST_CUDA
        callback.initialize(surface.iso);
        system->setParticleSystemCallback(&callback);
#else
        if(!PxSetVulkanParticleSystemCallback(*system,surface.iso)) return false;
#endif
        for(PxU32 frame=0;frame<3;++frame)
        {
            PxU32 error=0;
            if(!scene->simulate(1.f/60.f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!surface.compare(trace,8+3*PxU32(tgs)+frame)) return false;
        }
#ifndef TEST_CUDA
        if(!PxSetVulkanParticleSystemCallback(*system,nullptr)) return false;
#endif
        return true;
    };
    const bool ok=run();
    if(system) system->release();
    if(buffer) buffer->release();
    if(material) material->release();
    if(scene) scene->release();
    return ok;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_SPARSE_CAPACITY
    const int result=utilityMain(argc,argv,"Sparse capacity",true,capacity,sceneTest);
#else
    const int result=utilityMain(argc,argv,label,true,cloud,sceneTest);
#endif
    std::printf("%s topology errors %u\n",label,topologyErrors);
    return result?result:(topologyErrors?2:0);
}
