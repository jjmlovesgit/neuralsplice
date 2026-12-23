#undef NDEBUG
#include "verify_limit.h"

#include <cassert>
#include <cstdio>

int main() {
    assert(ls_start_verify_limit(true, false, false) == 3);
    assert(ls_start_verify_limit(true, true, true) == 3);   // no layers offloaded: the devices do not matter
    assert(ls_start_verify_limit(false, true, false) == 1);
    assert(ls_start_verify_limit(false, true, true) == 1);  // CUDA beside Vulkan decodes on CUDA0
    assert(ls_start_verify_limit(false, false, true) == 0);
    assert(ls_start_verify_limit(false, false, false) == 1);  // Metal (MTL0), and any GPU without a calibration
    puts("PASS verify limit");
}
