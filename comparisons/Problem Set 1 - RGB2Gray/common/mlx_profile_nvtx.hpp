#pragma once

#ifdef MLX_PROFILE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

// No-op in ordinary builds. Nsight builds label stages without changing the graph.
class MlxProfileRange
{
public:
    explicit MlxProfileRange(const char *name)
    {
#ifdef MLX_PROFILE_NVTX
        nvtxEventAttributes_t attributes = {};
        attributes.version = NVTX_VERSION;
        attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        attributes.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
        attributes.message.registered = nvtxDomainRegisterStringA(nullptr, name);
        nvtxRangePushEx(&attributes);
#else
        (void)name;
#endif
    }
    ~MlxProfileRange()
    {
#ifdef MLX_PROFILE_NVTX
        nvtxRangePop();
#endif
    }
    MlxProfileRange(const MlxProfileRange &) = delete;
    MlxProfileRange &operator=(const MlxProfileRange &) = delete;
};
