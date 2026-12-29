// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanIsosurface.h"
#include "ComputePass.h"
#include <cmath>

namespace physx { namespace vk {
namespace
{
// The original table contains only integer data. Pack it at compile time
// to share case winding, ambiguous cases and edge numbering without nvcc.
#define __constant__ constexpr
#include "../gpusimulationcontroller/src/CUDA/marchingCubesTables.cuh"
#undef __constant__
struct Tables
{
    PxU32 words[528]={};
    constexpr Tables(PxU32 grids=1)
    {
        words[3]=grids;
        for(PxU32 i=0;i<256;++i)
        {
            const int start=firstMarchingCubesId[i],end=firstMarchingCubesId[i+1];
            for(int j=0;j<end-start;++j)
                words[4+2*i+j/8]|=PxU32(marchingCubesIds[start+j])<<(4*(j&7));
            words[5+2*i]|=PxU32((end-start)/3)<<28;
        }
        for(PxU32 i=0;i<12;++i)
        {
            const int* edge=marchingCubesEdgeLocations[i];
            words[516+i]=PxU32(edge[0]|(edge[1]<<1)|(edge[2]<<2)|(edge[3]<<3));
        }
    }
};
constexpr Tables tables,sparseTables(0);
struct ParticlePush
{
    PxU32 stage,width,first,count,capacity,flags,mask,phaseStart,nx,ny,nz;
    float dx,ox,oy,oz,kernel,factor;
    PxU32 slots,padding,hashBase,neighborBase,run,inputBase,outputBase;
};
struct GridPush
{
    PxU32 stage,width,nx,ny,nz,n,tiles,maxVerts,maxTris,filterMode;
    float dx,ox,oy,oz,threshold,neighbor;
    PxU32 slots,keyBase,neighborBase,indirectBase;
};
struct MeshPush { PxU32 stage,width,capacity; float blend; };

void barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
}

Buffer view(VkBuffer handle,PxU64 size)
{
    Buffer b;
    b.handle=handle;
    b.size=size;
    return b;
}

template<class Params,PxU32 N>
struct Pipeline
{
    ComputePass pass;
    VkDescriptorSet sets[N]={};
    explicit Pipeline(Context& ctx):pass(ctx) {}
    template<size_t L>
    bool init(const PxU32 (&code)[L])
    {
        if(!pass.create(code,sizeof(code),sizeof(Params),4,sets+1,N-1)) return false;
        sets[0]=pass.set;
        return true;
    }
    void bind(PxU32 i,const Buffer& a,const Buffer& b,const Buffer& c,const Buffer& d)
    {
        const Buffer* buffers[]={&a,&b,&c,&d};
        pass.updateBindings(buffers,4,sets[i]);
    }
    void run(VkCommandBuffer cmd,PxU32 descriptor,Params& p,PxU32 stage,PxU32 count,bool byTile=false,
             VkBuffer indirect=VK_NULL_HANDLE,PxU32 offset=0)
    {
        const PxU32 tiles=(count+127)/128,rows=(tiles+65534)/65535;
        const PxU32 width=indirect?65535:(tiles+rows-1)/rows;
        p.stage=stage;
        p.width=byTile?width:width*128;
        pass.bind(cmd,sets[descriptor]);
        vkCmdPushConstants(cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        if(indirect) vkCmdDispatchIndirect(cmd,indirect,4ull*offset);
        else vkCmdDispatch(cmd,width,rows,1);
        barrier(cmd);
    }
};

bool positive(float x) { return x>0.f && std::isfinite(x) && std::isfinite(1.f/x); }
}

class Isosurface final : public PxVulkanIsosurfaceExtractor,public PxUserAllocated
{
    Context& ctx;
    Pipeline<ParticlePush,3> particles;
    Pipeline<GridPush,5> grid;
    Pipeline<MeshPush,4> mesh;
    Buffer work,points,density[2],edges,temporary,report,outputs[3];
    PxU32 externalVerts=0,externalTris=0;
    PxU32 maximum=0,callbackMask=PxParticlePhaseFlag::eParticlePhaseFluid;
    bool enabled=true,recorded=false;
    PxIsosurfaceParams params;
    PxSparseGridParams sparse;
    GridPush g={};

    bool ensure(Buffer& buffer,PxU64 bytes)
    {
        if(buffer.size>=bytes) return true;
        Buffer next;
        if(!next.create(ctx,bytes,false,&buffer==&work)) return false;
        buffer.destroy(ctx.device);
        buffer=next;
        return true;
    }
    bool allocateHost(PxU32 verts,PxU32 tris)
    {
        if(outputs[0].mapped && outputs[0].size>=16ull*verts && outputs[1].size>=12ull*tris) return true;
        Buffer next[3];
        if(!next[0].create(ctx,16ull*verts,true,false,true) || !next[1].create(ctx,12ull*tris,true,false,true) ||
           !next[2].create(ctx,16ull*verts,true,false,true))
        {
            for(auto& b:next) b.destroy(ctx.device);
            return false;
        }
        for(PxU32 j=0;j<3;++j)
        {
            if(outputs[j].ownsStorage()) outputs[j].destroy(ctx.device);
            outputs[j]=next[j];
        }
        externalVerts=externalTris=0;
        recorded=false;
        return true;
    }
    void transfer(VkCommandBuffer cmd,const PxVulkanIsosurfaceInput& in,PxU32 n,PxU32 phaseStart,
                  VkBuffer sceneStatus,PxU32 tile)
    {
        if(!n) return;
        const float radius=params.particleCenterToIsosurfaceDistance;
        // Include the source's 1.01-cell margin when the SDF support just
        // exceeds an integer radius. The stencil reaches at most +3 sites.
        const float support=PxMin(3.f,PxCeil((radius-g.threshold)/g.dx));
        const float paddingLimit=float(PxMax(3u,PxMin(g.nx,PxMin(g.ny,g.nz))));
        const PxU32 padding=PxU32(PxMin(paddingLimit,PxMax(support,PxFloor((radius+g.dx)/g.dx)+1.f)));
        const PxU32 hashBase=528+g.tiles;
        ParticlePush p={0,0,0,0,in.activeIndices?maximum:n,0,in.validPhaseMask,phaseStart,g.nx,g.ny,g.nz,
                        g.dx,g.ox,g.oy,g.oz,radius-g.threshold,1.f/in.anisotropyFactor,
                        g.slots,padding,hashBase,g.neighborBase,0,hashBase+2*g.slots,hashBase+3*g.slots};
        const Buffer pos=view(in.positions,16ull*p.capacity);
        Buffer phase=pos,active=pos,axes[]={pos,pos,pos};
        if(in.phases) { phase=view(in.phases,4ull*(phaseStart+p.capacity)); p.flags|=1; }
        if(in.activeIndices) { active=view(in.activeIndices,4ull*n); p.flags|=2; }
        for(PxU32 j=0;j<3;++j)
            if(in.anisotropy[j]) { axes[j]=view(in.anisotropy[j],pos.size); p.flags|=4u<<j; }
        if(sceneStatus) p.flags|=32;
        particles.bind(0,pos,phase,active,points);
        particles.bind(1,axes[0],axes[1],axes[2],points);
        particles.bind(2,points,sceneStatus?view(sceneStatus,4):pos,density[0],work);
        if(g.slots)
        {
            // Register the same active, phase-filtered particles as the SDF
            // pass, then give the unique subgrids stable IDs by merging keys.
            for(p.first=0;p.first<n;p.first+=p.count)
            {
                p.count=PxMin(tile,n-p.first);
                particles.run(cmd,0,p,0,p.count);
                particles.run(cmd,2,p,3,p.count);
            }
            p.count=g.slots;
            for(p.run=1;p.run<g.slots;p.run*=2)
            {
                particles.run(cmd,2,p,4,g.slots);
                PxSwap(p.inputBase,p.outputBase);
            }
            g.keyBase=p.inputBase;
            particles.run(cmd,2,p,5,g.slots);
            p.outputBase=g.indirectBase;
            particles.run(cmd,2,p,6,1);
            particles.run(cmd,2,p,7,g.n,false,work.handle,g.indirectBase);
        }
        for(p.first=0;p.first<n;p.first+=p.count)
        {
            p.count=PxMin(tile,n-p.first);
            particles.run(cmd,0,p,0,p.count);
            if((p.flags&28)!=0) particles.run(cmd,1,p,1,p.count);
            particles.run(cmd,2,p,2,p.count);
        }
    }
    void marchingCubes(VkCommandBuffer cmd)
    {
        grid.bind(0,work,density[0],edges,density[1]);
        grid.bind(1,work,density[1],edges,density[0]);
        const VkBuffer indirect=g.slots?work.handle:VK_NULL_HANDLE;
        PxU32 current=0;
        PxIsosurfaceGridFilteringType::Enum operation;
        for(PxU32 i=0;i<32 && params.getGridFilteringPass(i,operation);++i)
        {
            g.filterMode=PxU32(operation);
            grid.run(cmd,current,g,0,g.n,true,indirect,g.indirectBase);
            current^=1;
        }
        Buffer& field=density[current];
        Buffer& offsets=density[1-current];
        grid.bind(2,work,field,edges,offsets);
        grid.bind(3,work,field,edges,outputs[0]);
        grid.bind(4,work,offsets,edges,outputs[1]);
        // Each cell stores its local prefix. The second dispatch scans
        // just the tile sums. Count every lattice site, including those
        // beyond (nx-1)*(ny-1)*(nz-1) in a padded dense lattice.
        grid.run(cmd,2,g,1,g.n,true,indirect,g.indirectBase);
        grid.run(cmd,2,g,2,1,true);
        grid.run(cmd,3,g,3,g.n,true,indirect,g.indirectBase);
        grid.run(cmd,2,g,4,g.n,true,indirect,g.indirectBase);
        grid.run(cmd,2,g,5,1,true);
        grid.run(cmd,4,g,6,g.n,true,indirect,g.indirectBase);
    }
    void postprocess(VkCommandBuffer cmd)
    {
        const Buffer& vertices=outputs[0];
        const Buffer& tris=outputs[1];
        const Buffer& normals=outputs[2];
        mesh.bind(0,work,tris,vertices,normals);
        mesh.bind(1,work,tris,normals,vertices);
        mesh.bind(2,work,tris,normals,temporary);
        mesh.bind(3,work,tris,temporary,normals);
        MeshPush p={0,0,g.maxVerts,0.f};
        auto verticesPass=[&](PxU32 descriptor,PxU32 stage) {
            mesh.run(cmd,descriptor,p,stage,g.maxVerts,false,work.handle,g.indirectBase+3);
        };
        verticesPass(0,6);
        mesh.run(cmd,0,p,0,3*g.maxTris,false,work.handle,g.indirectBase+6);
        verticesPass(0,1);
        const float d=PxSqrt(.01f*.01f+8.f);
        const float blend[]={(.01f+d)*.25f,(.01f-d)*.25f};
        for(PxU32 i=0;i<params.numMeshSmoothingPasses;++i)
        {
            p.blend=blend[i&1];
            verticesPass(i&1,2);
        }
        if(params.numMeshSmoothingPasses&1) verticesPass(1,5);
        verticesPass(0,3);
        for(PxU32 i=0;i<params.numMeshNormalSmoothingPasses;++i)
            verticesPass(2+(i&1),4);
        if(params.numMeshNormalSmoothingPasses&1) verticesPass(3,5);
    }
    bool record(const PxVulkanIsosurfaceInput& in,PxU32 n,VkCommandBuffer cmd,PxU32 phaseStart,VkBuffer sceneStatus)
    {
        if(!enabled) return true;
        if(!cmd || !outputs[0].handle || n>maximum || (n && !in.positions) || !positive(in.anisotropyFactor))
            return false;
        const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
        if(in.phases && 4ull*(PxU64(phaseStart)+(in.activeIndices?maximum:n))>limit) return false;
        const VkBuffer inputs[]={in.positions,in.phases,in.activeIndices,in.anisotropy[0],in.anisotropy[1],
                                 in.anisotropy[2],sceneStatus};
        for(auto& o:outputs) for(auto input:inputs) if(o.handle==input) return false;
        for(auto input:inputs) if(input && (input==report.handle || input==work.handle)) return false;
        const PxU32 tile=PxMin(n,PxU32(limit/64));
        // Per sparse slot reserve two hash words, two ping-pong keys,
        // then 27 neighbor IDs. The mesh pass recycles all this space.
        const PxU64 words=PxMax<PxU64>(528ull+g.tiles+31ull*g.slots,4ull+g.maxVerts+3ull*g.maxTris);
        // Three VkDispatchIndirectCommands follow all temporary arrays,
        // first for active sparse sites, then vertices and triangle corners.
        if(!ensure(work,4*(words+9)) || (n && !ensure(points,64ull*tile)) ||
           !ensure(temporary,16ull*g.maxVerts)) return false;
        g.indirectBase=PxU32(words);
        barrier(cmd);
        vkCmdUpdateBuffer(cmd,work.handle,0,sizeof(tables),g.slots?&sparseTables:&tables);
        if(g.slots) vkCmdFillBuffer(cmd,work.handle,4ull*(528+g.tiles),8ull*g.slots,PX_MAX_U32);
        else vkCmdFillBuffer(cmd,density[0].handle,0,density[0].size,0);
        barrier(cmd);
        if(n)
        {
            transfer(cmd,in,n,phaseStart,sceneStatus,tile);
            marchingCubes(cmd);
            postprocess(cmd);
        }
        const VkBufferCopy region={0,0,16};
        vkCmdCopyBuffer(cmd,work.handle,report.handle,1,&region);
        barrier(cmd);
        recorded=true;
        return true;
    }
public:
    explicit Isosurface(Context& context):ctx(context),particles(ctx),grid(ctx),mesh(ctx) {}
    ~Isosurface() override
    {
        Buffer* buffers[]={&work,&points,&density[0],&density[1],&edges,&temporary,&report};
        for(auto* b:buffers) b->destroy(ctx.device);
        for(auto& b:outputs) if(b.ownsStorage()) b.destroy(ctx.device);
    }
    void release() override { PX_DELETE_THIS; }
    bool initDense(const PxBounds3& bounds,float dx)
    {
        if(!bounds.isValid() || bounds.isEmpty() || !positive(dx)) return false;
        const PxVec3 extent=bounds.getDimensions();
        auto dimension=[dx](float v) {
            const float n=PxFloor(v/dx);
            return n>=1 && n<float(PX_MAX_U32)?PxU32(n)+1:0u;
        };
        g.nx=dimension(extent.x); g.ny=dimension(extent.y); g.nz=dimension(extent.z);
        const PxU64 cells=PxU64(g.nx)*g.ny;
        if(!cells || !g.nz || cells>PX_MAX_U32/g.nz) return false;
        g.n=PxU32(cells*g.nz);
        if(g.n>ctx.properties.limits.maxStorageBufferRange/4 || g.n>PX_MAX_U32/5) return false;
        g.tiles=(g.n+127)/128;
        g.dx=dx; g.ox=bounds.minimum.x; g.oy=bounds.minimum.y; g.oz=bounds.minimum.z;
        g.threshold=-1.01f*dx;
        return true;
    }
    bool initSparse(const PxSparseGridParams& settings)
    {
        g.slots=1;
        return setSparseGridParams(settings);
    }
    bool init(const PxIsosurfaceParams& settings,PxU32 maxParticles,PxU32 verts,PxU32 tris)
    {
        static const PxU32 a[]={
#include "IsosurfaceParticles.inl"
        };
        static const PxU32 b[]={
#include "IsosurfaceGrid.inl"
        };
        static const PxU32 c[]={
#include "IsosurfaceMesh.inl"
        };
        // A consumer may bind result metadata once, before the first
        // recording. Keep it independent of the resizable scratch arena.
        if(!report.create(ctx,16,true,true)) return false;
        auto* info=static_cast<PxU32*>(report.mapped);
        info[0]=PX_MAX_U32;
        info[1]=info[2]=info[3]=0;
        return setIsosurfaceParams(settings) && setMaxParticles(maxParticles) &&
               setMaxVerticesAndTriangles(verts,tris) &&
               ensure(density[0],4ull*g.n) && ensure(density[1],4ull*g.n) && ensure(edges,4ull*g.n) &&
               particles.init(a) && grid.init(b) && mesh.init(c);
    }
    bool onBegin(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return true; }
    bool onAdvance(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return true; }
    bool onPostSolve(const PxVulkanParticleSystemViews& v,VkCommandBuffer cmd) override
    {
        if(!enabled) return true;
        if(v.context!=&ctx || !v.status || !v.hasState || (v.nbParticles &&
           (!v.phase.buffer || v.phase.offset%4 || v.phase.offset>ctx.properties.limits.maxStorageBufferRange ||
           v.positionInvMass.offset || v.positionInvMass.bytes<16ull*v.nbParticles || v.phase.bytes<4ull*v.nbParticles)))
            return false;
        PxVulkanIsosurfaceInput input;
        input.positions=v.positionInvMass.buffer;
        input.phases=v.phase.buffer;
        input.validPhaseMask=callbackMask;
        return record(input,v.nbParticles,cmd,PxU32(v.phase.offset/4),v.status);
    }
    bool extractIsosurface(const PxVulkanIsosurfaceInput& in,PxU32 n,VkCommandBuffer cmd) override
    {
        return record(in,n,cmd,0,VK_NULL_HANDLE);
    }
    void setCallbackPhaseMask(PxU32 mask) override { callbackMask=mask; }
    void setEnabled(bool value) override { enabled=value; }
    bool isEnabled() const override { return enabled; }
    PxIsosurfaceParams getIsosurfaceParams() const override { return params; }
    bool getSparseGridParams(PxSparseGridParams& value) const override
    {
        if(!g.slots) return false;
        value=sparse;
        return true;
    }
    bool setSparseGridParams(const PxSparseGridParams& value) override
    {
        const PxU32 x=value.subgridSizeX,y=value.subgridSizeY,z=value.subgridSizeZ,m=value.maxNumSubgrids;
        const float dx=value.gridSpacing;
        const PxU64 cells=PxU64(x)*y*z;
        if(!g.slots || !positive(dx) || value.haloSize>1 || !cells || ((x|y|z)&1) || !m ||
           cells>PX_MAX_U32/5/m || !positive(params.particleCenterToIsosurfaceDistance+1.01f*dx) ||
           !std::isfinite(dx*PxMax(x,PxMax(y,z))*512.f)) return false;
        const PxU32 n=PxU32(cells*m),tiles=(n+127)/128,limit=ctx.properties.limits.maxStorageBufferRange/4;
        if(n>limit || 537ull+tiles+31ull*m>limit || !ensure(density[0],4ull*n) ||
           !ensure(density[1],4ull*n) || !ensure(edges,4ull*n)) return false;
        sparse=value;
        g.nx=x; g.ny=y; g.nz=z; g.n=n; g.tiles=tiles;
        g.slots=m; g.neighborBase=528+tiles+4*m;
        g.dx=dx; g.threshold=-1.01f*dx;
        recorded=false;
        return setIsosurfaceParams(params);
    }
    bool setIsosurfaceParams(const PxIsosurfaceParams& value) override
    {
        const float distance=value.particleCenterToIsosurfaceDistance,r=value.gridSmoothingRadius;
        if(distance<0 || !positive(distance-g.threshold) || !std::isfinite(r) || r<0) return false;
        params=value;
        g.neighbor=r>0.f?PxExp(-g.dx*g.dx/(2.f*r*r)):0.f;
        return true;
    }
    PxU32 getMaxParticles() const override { return maximum; }
    bool setMaxParticles(PxU32 count) override
    {
        if(!count || count>ctx.properties.limits.maxStorageBufferRange/16) return false;
        maximum=count;
        return true;
    }
    PxU32 getMaxVertices() const override { return g.maxVerts; }
    PxU32 getMaxTriangles() const override { return g.maxTris; }
    bool setMaxVerticesAndTriangles(PxU32 verts,PxU32 tris) override
    {
        const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
        if(!verts || !tris || 16ull*verts>limit || (13ull+verts+3ull*tris)*4>limit ||
           (externalVerts && (verts>externalVerts || tris>externalTris)) ||
           (outputs[0].mapped && !allocateHost(verts,tris))) return false;
        g.maxVerts=verts; g.maxTris=tris;
        if(externalVerts)
        {
            outputs[0].size=outputs[2].size=16ull*verts;
            outputs[1].size=12ull*tris;
        }
        recorded=false;
        return true;
    }
    bool setResultBufferDevice(VkBuffer vertices,VkBuffer indices,VkBuffer normals,
                               PxU32 verts,PxU32 tris) override
    {
        if(!vertices || !indices || !normals || vertices==indices || vertices==normals || indices==normals ||
           vertices==report.handle || indices==report.handle || normals==report.handle ||
           vertices==work.handle || indices==work.handle || normals==work.handle ||
           verts<g.maxVerts || tris<g.maxTris) return false;
        for(auto& b:outputs) if(b.ownsStorage()) b.destroy(ctx.device);
        outputs[0]=view(vertices,16ull*g.maxVerts);
        outputs[1]=view(indices,12ull*g.maxTris);
        outputs[2]=view(normals,16ull*g.maxVerts);
        externalVerts=verts; externalTris=tris;
        recorded=false;
        return true;
    }
    bool setResultBufferHost() override { return allocateHost(g.maxVerts,g.maxTris); }
    const PxVec4* getVerticesHost() const override { return static_cast<const PxVec4*>(outputs[0].mapped); }
    const PxVec4* getNormalsHost() const override { return static_cast<const PxVec4*>(outputs[2].mapped); }
    const PxU32* getIndicesHost() const override { return static_cast<const PxU32*>(outputs[1].mapped); }
    VkBuffer getResultInfoDevice() const override { return report.handle; }
    PxU32 getStatus() const override { return recorded?static_cast<const PxU32*>(report.mapped)[0]:PX_MAX_U32; }
    PxU32 getNumVertices() const override { return recorded?static_cast<const PxU32*>(report.mapped)[1]:0; }
    PxU32 getNumTriangles() const override { return recorded?static_cast<const PxU32*>(report.mapped)[2]:0; }
    PxU32 getNumSubgridsInUse() const override { return recorded?static_cast<const PxU32*>(report.mapped)[3]:0; }
};
} }

physx::PxVulkanIsosurfaceExtractor* physx::PxCreateVulkanDenseGridIsosurfaceExtractor(
    PxVulkanContext& context,const PxBounds3& bounds,PxReal cellSize,const PxIsosurfaceParams& params,
    PxU32 maxParticles,PxU32 maxVertices,PxU32 maxTriangles)
{
    auto* iso=PX_NEW(vk::Isosurface)(static_cast<vk::Context&>(context));
    if(iso && (!iso->initDense(bounds,cellSize) || !iso->init(params,maxParticles,maxVertices,maxTriangles)))
    {
        iso->release();
        return nullptr;
    }
    return iso;
}

physx::PxVulkanIsosurfaceExtractor* physx::PxCreateVulkanSparseGridIsosurfaceExtractor(
    PxVulkanContext& context,const PxSparseGridParams& grid,const PxIsosurfaceParams& params,
    PxU32 maxParticles,PxU32 maxVertices,PxU32 maxTriangles)
{
    auto* iso=PX_NEW(vk::Isosurface)(static_cast<vk::Context&>(context));
    if(iso && (!iso->initSparse(grid) || !iso->init(params,maxParticles,maxVertices,maxTriangles)))
    {
        iso->release();
        return nullptr;
    }
    return iso;
}
