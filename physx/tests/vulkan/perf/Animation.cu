// SPDX-License-Identifier: Apache-2.0
// Same packed PxTransform and affine matrix layout as Animation.slang.
extern "C" __global__ void animate(const float* poses,float* matrices,unsigned count)
{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    // CUDA returns request acceptance on the host and completion via an event.
    if(i==0) matrices[12*count]=0.f;
    unsigned s=7*i,d=12*i;
    float x=poses[s],y=poses[s+1],z=poses[s+2],w=poses[s+3];
    matrices[d]=1-2*(y*y+z*z);
    matrices[d+1]=2*(x*y-z*w);
    matrices[d+2]=2*(x*z+y*w);
    matrices[d+3]=poses[s+4];
    matrices[d+4]=2*(x*y+z*w);
    matrices[d+5]=1-2*(x*x+z*z);
    matrices[d+6]=2*(y*z-x*w);
    matrices[d+7]=poses[s+5];
    matrices[d+8]=2*(x*z-y*w);
    matrices[d+9]=2*(y*z+x*w);
    matrices[d+10]=1-2*(x*x+y*y);
    matrices[d+11]=poses[s+6];
}
