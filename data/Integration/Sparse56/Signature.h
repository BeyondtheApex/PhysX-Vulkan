// SPDX-License-Identifier: Apache-2.0
// Comparison diagnostic only. Never used to accept a mismatch.
struct Signature47
{
    PxU64 value=14695981039346656037ull;
    void add(const void* data,size_t bytes)
    {
        const auto* ptr=static_cast<const unsigned char*>(data);
        for(size_t i=0;i<bytes;++i) value=(value^ptr[i])*1099511628211ull;
    }
    void report(PxU32 frame) const
    {
        std::printf("FRAME47 %u %016llx\n",frame,static_cast<unsigned long long>(value));
    }
};
