// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "SDFTextureSamples.h"
#include <cstdio>
#include <vector>
using namespace volumeTexture;

__global__ void sampleTexture(cudaTextureObject_t texture,const Sample* samples,float* result)
{
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const Sample& s=samples[i];
    result[i]=tex3D<float>(texture,(i%128)*2+.5f+s.x/256.f,
                           ((i/128)%128)*2+.5f+s.y/256.f,(i/16384)*2+.5f+s.z/256.f);
}

#define CHECK(call) do { auto rc=(call); if(rc!=cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(rc)); return 2; } } while(0)
int main(int argc,char** argv)
{
    if(argc!=2) return 1;
    std::vector<Sample> samples(count);
    std::vector<float> pixels(count*8),results(count*batches);
    cudaArray* array=nullptr;
    const auto format=cudaCreateChannelDesc<float>();
    const auto size=make_cudaExtent(256,256,8);
    CHECK(cudaMalloc3DArray(&array,&format,size));
    cudaResourceDesc r{};
    r.resType=cudaResourceTypeArray;
    r.res.array.array=array;
    cudaTextureDesc d{};
    d.filterMode=cudaFilterModeLinear;
    for(int i=0;i<3;i++) d.addressMode[i]=cudaAddressModeClamp;
    cudaTextureObject_t texture;
    CHECK(cudaCreateTextureObject(&texture,&r,&d,nullptr));
    cudaMemcpy3DParms transfer{};
    transfer.srcPtr=make_cudaPitchedPtr(pixels.data(),256*sizeof(float),256,256);
    transfer.dstArray=array;
    transfer.extent=size;
    transfer.kind=cudaMemcpyHostToDevice;
    Sample* src;
    float* dst;
    CHECK(cudaMalloc(&src,count*sizeof(Sample)));
    CHECK(cudaMalloc(&dst,count*sizeof(float)));
    for(unsigned batch=0;batch<batches;batch++)
    {
        generate(samples.data(),batch);
        for(unsigned i=0;i<count;i++)
        for(unsigned k=0;k<8;k++)
        {
            const unsigned x=2*(i%128)+(k&1);
            const unsigned y=2*((i/128)%128)+((k>>1)&1);
            const unsigned z=2*(i/16384)+(k>>2);
            pixels[x+256*y+65536*z]=samples[i].value[k];
        }
        CHECK(cudaMemcpy3D(&transfer));
        CHECK(cudaMemcpy(src,samples.data(),count*sizeof(Sample),cudaMemcpyHostToDevice));
        sampleTexture<<<count/256,256>>>(texture,src,dst);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(results.data()+batch*count,dst,count*sizeof(float),cudaMemcpyDeviceToHost));
    }
    CHECK(cudaFree(src));
    CHECK(cudaFree(dst));
    CHECK(cudaDestroyTextureObject(texture));
    CHECK(cudaFreeArray(array));
    FILE* file=nullptr;
    if(fopen_s(&file,argv[1],"wb")) return 3;
    const bool ok=std::fwrite(results.data(),sizeof(float),results.size(),file)==results.size();
    return std::fclose(file)==0 && ok?0:4;
}
